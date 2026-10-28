"""Audit checkpoint identities and saved native mapping differences."""

from itertools import combinations
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from oneshotscan.geometry.resample import bilinear_samples


METADATA_FIELDS = (
    "architecture",
    "training_sources",
    "manifest_sha256",
    "initial_checkpoint_sha256",
    "coarse_checkpoint_sha256",
    "coarse_config",
    "trainable_parameters",
    "steps",
    "best_step",
    "seed",
    "learning_rate",
    "content_weight",
    "shape_weight",
    "normal_weight",
    "mapping_formulation",
)


def file_hash(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def checked_file(path, expected_hash, root):
    path = Path(path)

    if not path.is_absolute():
        path = Path(root) / path

    if not expected_hash or file_hash(path) != expected_hash:
        raise ValueError(f"Recorded file hash does not match: {path}")

    return path


def tensor_records(state):
    records = {}

    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        raw = value.reshape(-1).view(torch.uint8).numpy().tobytes()
        records[name] = {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "elements": value.numel(),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    return records


def records_hash(records):
    encoded = json.dumps(records, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def state_overlap(left, right):
    """Keep unmatched tensors in the denominator when comparing shared weights."""
    common_names = sorted(left.keys() & right.keys())
    equal_names = [name for name in common_names if left[name] == right[name]]
    compatible = [
        name
        for name in common_names
        if left[name]["shape"] == right[name]["shape"]
        and left[name]["dtype"] == right[name]["dtype"]
    ]
    left_elements = sum(record["elements"] for record in left.values())
    right_elements = sum(record["elements"] for record in right.values())
    equal_elements = sum(left[name]["elements"] for name in equal_names)

    return {
        "left_elements": left_elements,
        "right_elements": right_elements,
        "common_tensor_names": len(common_names),
        "shape_compatible_tensors": len(compatible),
        "identical_tensors": len(equal_names),
        "identical_elements": equal_elements,
        "identical_fraction_of_left": equal_elements / max(left_elements, 1),
        "identical_fraction_of_right": equal_elements / max(right_elements, 1),
        "complete_state_identical": left == right,
    }


def inspect_checkpoint(row, root):
    """Inspect the registered scanner model without running inference."""
    from oneshotscan.pipeline.scanner import GeometryScanner, ModelAssets

    protocol = row["protocol"]
    assets = {
        name: checked_file(path, protocol["model_sha256"][name], root)
        for name, path in protocol["installation_assets"].items()
    }
    payload = torch.load(assets["grid"], map_location="cpu", weights_only=True)
    scanner = GeometryScanner(
        ModelAssets(**assets), device="cpu", grid_backend=protocol["grid_backend"]
    )
    model = scanner.grid.model
    parameters = dict(model.named_parameters())
    state = tensor_records(model.state_dict())
    parameter_state = tensor_records(parameters)
    modules = {
        name: type(module).__module__ + "." + type(module).__qualname__
        for name, module in model.named_modules()
    }
    structure = {
        "modules": modules,
        "parameter_shapes": {
            name: {key: record[key] for key in ("shape", "dtype")}
            for name, record in parameter_state.items()
        },
    }
    metadata = payload.get("metadata", {})
    coarse_state = {
        name.removeprefix("coarse."): record
        for name, record in state.items()
        if name.startswith("coarse.")
    }
    return {
        "checkpoint": str(assets["grid"]),
        "checkpoint_sha256": protocol["model_sha256"]["grid"],
        "checkpoint_format": payload.get("format", payload.get("schema")),
        "model_class": modules[""],
        "config": payload["config"],
        "metadata": {
            name: metadata[name] for name in METADATA_FIELDS if name in metadata
        },
        "parameters": sum(value.numel() for value in parameters.values()),
        "loader_requires_grad_parameters": sum(
            value.numel() for value in parameters.values() if value.requires_grad
        ),
        "trainability_scope": "loader flags; training metadata recorded separately",
        "module_parameter_structure_sha256": records_hash(structure),
        "state_sha256": records_hash(state),
        "parameter_sha256": records_hash(parameter_state),
        "embedded_coarse_state_sha256": (
            records_hash(coarse_state) if coarse_state else None
        ),
        "state_tensors": state,
    }


def unit_lattice(grid_hw):
    rows, cols = grid_hw

    if rows < 2 or cols < 2:
        raise ValueError("An audit lattice needs at least two samples per axis")

    x, y = np.meshgrid(np.linspace(0, 1, cols), np.linspace(0, 1, rows))
    return np.stack((x, y), axis=-1).reshape(-1, 2)


def sample_mapping(field, uv, valid=None):
    field = np.asarray(field)

    if field.ndim != 3 or field.shape[-1] != 2 or min(field.shape[:2]) < 2:
        raise ValueError("Saved mappings must have shape H x W x 2")

    if not np.isfinite(field).all():
        raise ValueError("Saved mappings contain nonfinite coordinates")

    pixels = uv * np.array([field.shape[1] - 1, field.shape[0] - 1])
    sampled, support = bilinear_samples(field, pixels)
    supported = support > 0.999

    if valid is not None:
        valid = np.asarray(valid)

        if valid.shape != field.shape[:2]:
            raise ValueError("Saved validity mask does not match the mapping")

        validity, mask_support = bilinear_samples(valid.astype(float), pixels)
        supported &= (validity > 0.999) & (mask_support > 0.999)

    return sampled, supported


def difference_summary(left, right, left_valid, right_valid):
    valid = np.asarray(left_valid, dtype=bool) & np.asarray(right_valid, dtype=bool)
    distances = np.linalg.norm(np.asarray(left) - np.asarray(right), axis=-1)

    if not np.isfinite(distances).all():
        raise ValueError("Map differences must be finite")

    selected = distances[valid]
    quantiles = None

    if selected.size:
        quantiles = {
            "median": float(np.median(selected)),
            "p95": float(np.quantile(selected, 0.95)),
            "maximum": float(selected.max()),
            "rms": float(np.sqrt(np.mean(selected**2))),
        }

    return {
        "points": int(distances.size),
        "joint_supported_points": int(selected.size),
        "joint_support_fraction": float(valid.mean()),
        "source_px_conditional_on_joint_support": quantiles,
    }


def load_case(case, root, uv):
    if case["status"] != "ok":
        return {"status": case["status"], "reason": case.get("reason")}, None

    files = case["files"]
    input_path = checked_file(files["input"]["source"], files["input"]["sha256"], root)
    checked_file(files["scan"]["source"], files["scan"]["sha256"], root)

    with Image.open(input_path) as image:
        rgb = image.convert("RGB")
        pixel_hash = hashlib.sha256(rgb.tobytes()).hexdigest()
        photo_hw = [rgb.height, rgb.width]

    if pixel_hash != files["input"]["rgb_pixel_sha256"]:
        raise ValueError("Input pixels differ from the gallery record")

    if photo_hw != files["input"]["hw"]:
        raise ValueError("Input dimensions differ from the gallery record")

    example = input_path.parent
    prediction_path = example / "predictions.npz"
    mapping_path = example / "scan/backward-map.npz"

    with np.load(prediction_path, allow_pickle=False) as prediction:
        raw, raw_valid = sample_mapping(prediction["grid_xy"], uv)

    with np.load(mapping_path, allow_pickle=False) as mapping:
        final, final_valid = sample_mapping(mapping["xy"], uv, mapping["valid"])

    receipt = {
        "status": "ok",
        "photo_hw": photo_hw,
        "input_rgb_sha256": pixel_hash,
        "scan_rgb_sha256": files["scan"]["rgb_pixel_sha256"],
        "predictions_sha256": file_hash(prediction_path),
        "backward_map_sha256": file_hash(mapping_path),
        "raw_to_final_change": difference_summary(raw, final, raw_valid, final_valid),
    }
    arrays = {
        "raw": raw,
        "raw_valid": raw_valid,
        "final": final,
        "final_valid": final_valid,
    }
    return receipt, arrays


def compare_saved_cases(left, right):
    if left is None or right is None:
        return {"status": "unavailable; a capture was rejected or missing"}

    return {
        "status": "ok",
        "raw": difference_summary(
            left["raw"], right["raw"], left["raw_valid"], right["raw_valid"]
        ),
        "final": difference_summary(
            left["final"], right["final"], left["final_valid"], right["final_valid"]
        ),
    }


def audit_architectures(gallery, output, *, root, grid_hw=(177, 121)):
    gallery = Path(gallery)
    payload = json.loads(gallery.read_text())
    uv = unit_lattice(grid_hw)
    rows = payload["architectures"]
    completed = [row for row in rows if row["state"] == "completed"]
    identifiers = [
        case["id"] if isinstance(case, dict) else case for case in payload["cases"]
    ]
    descriptions = []
    sampled = {}
    input_hashes = {}

    for row in completed:
        checked_file(row["report"], row["report_sha256"], root)
        description = inspect_checkpoint(row, root)
        description.update(key=row["key"], label=row["label"], cases={})
        sampled[row["key"]] = {}

        for identifier in identifiers:
            receipt, arrays = load_case(row["cases"][identifier], root, uv)
            description["cases"][identifier] = receipt
            sampled[row["key"]][identifier] = arrays

            if arrays is not None:
                previous = input_hashes.setdefault(
                    identifier, receipt["input_rgb_sha256"]
                )

                if previous != receipt["input_rgb_sha256"]:
                    raise ValueError("Architecture rows use different input pixels")

        descriptions.append(description)

    pairs = []

    for left, right in combinations(descriptions, 2):
        pairs.append(
            {
                "left": left["key"],
                "right": right["key"],
                "same_module_parameter_structure": (
                    left["module_parameter_structure_sha256"]
                    == right["module_parameter_structure_sha256"]
                ),
                "state_overlap": state_overlap(
                    left["state_tensors"], right["state_tensors"]
                ),
                "cases": {
                    identifier: compare_saved_cases(
                        sampled[left["key"]][identifier],
                        sampled[right["key"]][identifier],
                    )
                    for identifier in identifiers
                },
            }
        )

    coarse_matches = []

    for description in descriptions:
        coarse = {
            name.removeprefix("coarse."): record
            for name, record in description["state_tensors"].items()
            if name.startswith("coarse.")
        }

        if coarse:
            for candidate in descriptions:
                if description is candidate:
                    continue

                if coarse == candidate["state_tensors"]:
                    coarse_matches.append(
                        {"model": description["key"], "coarse": candidate["key"]}
                    )

    report = {
        "schema": "oneshotscan-architecture-identity-audit-v1",
        "gallery": str(gallery),
        "gallery_sha256": file_hash(gallery),
        "scope": "saved results on shared gallery cases; no inference rerun",
        "qualifies_end_to_end_target": False,
        "structure_scope": "classes and tensor shapes from current registered loaders",
        "metric_frame": "original native source-photo pixels",
        "comparison": "prediction differences, not errors against ground truth",
        "scoring_grid_hw": list(grid_hw),
        "unsupported_point_policy": (
            "excluded from pairwise distances; support fractions reported"
        ),
        "pending": [row["key"] for row in rows if row["state"] != "completed"],
        "input_rgb_sha256": input_hashes,
        "models": descriptions,
        "embedded_coarse_matches": coarse_matches,
        "pairs": pairs,
    }
    output = Path(output)

    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")

    return report
