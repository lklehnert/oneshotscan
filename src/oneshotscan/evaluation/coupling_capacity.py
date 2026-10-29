"""Fit coordinate-flow parameters directly to a fixed, training-only label subset."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from oneshotscan.data.rgb_data import file_hash, safe_path
from oneshotscan.geometry.coupling_flow import AffineCouplingFlow, CouplingFlowConfig
from oneshotscan.geometry.grid import resize_points
from oneshotscan.geometry.map_training import cell_jacobians


GRID_HW = (177, 121)


def indexed_native_images(index_paths):
    """Find declared original images; verify selected image bytes when used."""
    images = {}

    for index_path in index_paths:
        index_path = Path(index_path)
        index = json.loads(index_path.read_text())
        if index.get("source_dataset") != "doc3d":
            raise ValueError("Native image indexes must identify Doc3D")

        index_hash = file_hash(index_path)

        for record in index["samples"]:
            images[record["source_sha256"]["img"]] = {
                "image_path": safe_path(index_path.parent, record["image"]),
                "index_path": str(index_path),
                "index_sha256": index_hash,
            }

    return images


def native_dimensions(entry, indexed_images):
    """Use recorded dimensions or a hash-matched original image header."""
    if "native_rgb_hw" in entry:
        dimensions = tuple(entry["native_rgb_hw"])
        provenance = {"kind": "prepared_manifest"}
    else:
        expected = entry.get("source_sha256", {}).get("image")
        record = indexed_images.get(expected)
        if record is None:
            raise ValueError("Missing native dimensions require a matching image index")

        path = record["image_path"]
        if file_hash(path) != expected:
            raise ValueError("Original image differs from its prepared-label identity")

        with Image.open(path) as image:
            dimensions = image.height, image.width

        provenance = {
            "kind": "hash_matched_original_image",
            **{key: str(value) for key, value in record.items()},
            "image_sha256": expected,
        }

    if len(dimensions) != 2 or any(
        type(value) is not int or value < 2 for value in dimensions
    ):
        raise ValueError("Native image dimensions must be two positive integer extents")

    return dimensions, provenance


def load_capacity_labels(manifest_path, *, per_source=4, seed=1741, native_indexes=()):
    """Select unique training captures and retain every target lattice point."""
    if type(per_source) is not int or not 1 <= per_source <= 16:
        raise ValueError("Capacity probes require 1–16 captures per training source")

    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    generator = np.random.default_rng(seed)
    native_images = indexed_native_images(native_indexes)
    selected = []

    for source in ("doc3d", "uvdoc-raw"):
        candidates = sorted(
            (
                entry
                for entry in manifest["samples"]
                if entry["split"] == "train" and entry["source_dataset"] == source
            ),
            key=lambda entry: entry["id"],
        )
        if len({entry["id"] for entry in candidates}) != len(candidates):
            raise ValueError("Training capture IDs must be unique")

        if len(candidates) < per_source:
            raise ValueError("Insufficient distinct training captures")

        indices = generator.choice(len(candidates), size=per_source, replace=False)
        selected.extend(candidates[int(index)] for index in indices)

    labels = []
    records = []
    boxes = []
    coordinate_hashes = set()

    for entry in selected:
        path = safe_path(manifest_path.parent, entry["path"])
        if file_hash(path) != entry["sha256"]:
            raise ValueError("Prepared training labels have changed")

        with np.load(path, allow_pickle=False) as arrays:
            xy = np.asarray(arrays["xy"], dtype=np.float64)
            cache_hw = arrays["visible"].shape

        coordinate_hash = hashlib.sha256(
            repr(xy.shape).encode() + np.asarray(xy, dtype="<f8").tobytes()
        ).hexdigest()
        identity = entry["source_dataset"], coordinate_hash
        if identity in coordinate_hashes:
            raise ValueError("Selected captures repeat coordinate labels")

        coordinate_hashes.add(identity)
        native_hw, native_provenance = native_dimensions(entry, native_images)
        native_xy = resize_points(xy, cache_hw, native_hw)
        corners = native_xy[[0, 0, -1, -1], [0, -1, -1, 0]]
        rotation = int(np.argmin(corners.sum(axis=-1)))
        canonical = np.rot90(native_xy, rotation).copy()
        coordinates = torch.from_numpy(canonical).permute(2, 0, 1)[None]
        coordinates = F.interpolate(
            coordinates, size=GRID_HW, mode="bilinear", align_corners=True
        )[0].permute(1, 2, 0)
        lower = coordinates.flatten(0, 1).amin(0)
        span = coordinates.flatten(0, 1).amax(0) - lower

        if not torch.isfinite(coordinates).all() or not (span > 0).all():
            raise ValueError("Capacity labels must contain a finite nondegenerate page")

        labels.append(((coordinates - lower) / span).float())
        boxes.append(torch.cat((lower, span)).float())
        records.append(
            {
                "id": entry["id"],
                "source": entry["source_dataset"],
                "split": entry["split"],
                "geometry_id": entry["geometry_id"],
                "sample_sha256": entry["sha256"],
                "coordinate_label_sha256": coordinate_hash,
                "native_hw": list(native_hw),
                "native_dimensions_provenance": native_provenance,
                "cache_hw": list(cache_hw),
                "canonical_quarter_turns": rotation,
            }
        )

    return torch.stack(labels), torch.stack(boxes), records


def material_queries():
    row, column = torch.meshgrid(
        torch.linspace(0, 1, GRID_HW[0]),
        torch.linspace(0, 1, GRID_HW[1]),
        indexing="ij",
    )
    return torch.stack((column, row), dim=-1).reshape(1, -1, 2)


def error_statistics(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "maximum": float(values.max()),
    }


@torch.no_grad()
def evaluate_capacity(flow, coefficients, queries, labels, boxes, records):
    predicted = flow(coefficients, queries).reshape(-1, *GRID_HW, 2)
    reference = labels.reshape_as(predicted)
    native_predicted = predicted * boxes[:, None, None, 2:] + boxes[:, None, None, :2]
    native_reference = reference * boxes[:, None, None, 2:] + boxes[:, None, None, :2]
    errors = torch.linalg.vector_norm(native_predicted - native_reference, dim=-1)
    predicted_jacobians = cell_jacobians(predicted.permute(0, 3, 1, 2))
    reference_jacobians = cell_jacobians(reference.permute(0, 3, 1, 2))
    guarded = errors.clone()
    captures = []

    for index, record in enumerate(records):
        height, width = record["native_hw"]
        points = native_predicted[index]
        supported = (
            (points[..., 0] >= 0)
            & (points[..., 0] <= width - 1)
            & (points[..., 1] >= 0)
            & (points[..., 1] <= height - 1)
        )
        invalid = predicted_jacobians[index] <= 0
        rejected = bool(invalid.any())
        penalty = float(np.hypot(height, width))
        guarded[index][~supported] = penalty

        if rejected:
            guarded[index].fill_(penalty)

        captures.append(
            {
                **record,
                "raw_label_fit_native_px": error_statistics(
                    errors[index].cpu().numpy()
                ),
                "guarded_native_px": error_statistics(guarded[index].cpu().numpy()),
                "raw_grid_rejected": rejected,
                "unsupported_points": int((~supported).sum()),
                "predicted_nonpositive_corner_jacobian_fraction": float(
                    invalid.float().mean()
                ),
                "reference_nonpositive_corner_jacobian_fraction": float(
                    (reference_jacobians[index] <= 0).float().mean()
                ),
            }
        )

    summary = {
        "captures": len(records),
        "raw_grid_rejected": sum(record["raw_grid_rejected"] for record in captures),
        "raw_label_fit_native_px": error_statistics(errors.cpu().numpy()),
        "guarded_native_px": error_statistics(guarded.cpu().numpy()),
        "per_capture": captures,
    }
    return summary, native_predicted.cpu().numpy(), native_reference.cpu().numpy()


def run_capacity_probe(
    manifest_path,
    output,
    *,
    config=CouplingFlowConfig(),
    steps=4000,
    learning_rate=0.03,
    per_source=4,
    seed=1741,
    device="cuda",
    native_indexes=(),
):
    if type(steps) is not int or not 1 <= steps <= 20000:
        raise ValueError("Capacity probes require 1–20000 optimization steps")

    if (
        type(learning_rate) not in (int, float)
        or not np.isfinite(learning_rate)
        or not 0 < learning_rate <= 0.1
    ):
        raise ValueError("Capacity learning rate must be finite and in (0, 0.1]")

    output = Path(output)
    if output.exists():
        raise FileExistsError(
            "Inspect the existing capacity experiment before rerunning"
        )

    labels, boxes, records = load_capacity_labels(
        manifest_path, per_source=per_source, seed=seed, native_indexes=native_indexes
    )
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()
    flow = AffineCouplingFlow(config).to(device)
    labels = labels.to(device).reshape(len(records), -1, 2)
    boxes = boxes.to(device)
    queries = material_queries().to(device)
    coefficients = torch.nn.Parameter(
        torch.zeros(len(records), *config.parameter_shape, device=device)
    )
    optimizer = torch.optim.Adam([coefficients], lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=learning_rate * 0.01
    )
    index_grid = torch.arange(queries.shape[1], device=device).reshape(GRID_HW)
    perimeter = torch.unique(
        torch.cat((index_grid[0], index_grid[-1], index_grid[:, 0], index_grid[:, -1]))
    )
    output.mkdir(parents=True)
    trajectory = []

    for step in range(steps):
        indices = torch.cat(
            (torch.randint(queries.shape[1], (2048,), device=device), perimeter)
        )
        prediction = flow(coefficients, queries[:, indices])
        delta = (prediction - labels[:, indices]) * boxes[:, None, 2:]
        distance = (delta.square().sum(-1) + 1e-8).sqrt()
        tail_count = max(1, int(distance.shape[-1] * 0.05))
        loss = (
            distance.mean() + 0.25 * distance.topk(tail_count, dim=1).values.mean()
        ) / 1000
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([coefficients], 10)
        optimizer.step()
        scheduler.step()

        if (step + 1) % 500 == 0 or step + 1 == steps:
            snapshot, _, _ = evaluate_capacity(
                flow, coefficients, queries, labels, boxes, records
            )
            snapshot["step"] = step + 1
            trajectory.append(snapshot)
            print(
                "CAPACITY",
                step + 1,
                snapshot["raw_label_fit_native_px"],
                "raw_grid_rejected",
                snapshot["raw_grid_rejected"],
                flush=True,
            )

    summary, native_predicted, native_reference = evaluate_capacity(
        flow, coefficients, queries, labels, boxes, records
    )
    report = {
        "schema": "oneshotscan-coupling-capacity-v1",
        "scope": "direct annotation fitting on training captures; no RGB predictor",
        "selection_policy": "unique capture IDs and distinct coordinate labels per source",
        "physical_mesh_independence_verified": False,
        "geometry_group_policy": "retain conservative manifest groups; Doc3D mesh grouping is unresolved",
        "qualifies_end_to_end_target": False,
        "frame": "native coordinates from resize_points; annotation-box normalization",
        "support_policy": "all lattice points; guarded scores penalize support and topology",
        "grid_hw": list(GRID_HW),
        "manifest_sha256": file_hash(manifest_path),
        "implementation_sha256": file_hash(__file__),
        "flow_implementation_sha256": hashlib.sha256(
            (Path(__file__).parents[1] / "geometry/coupling_flow.py").read_bytes()
        ).hexdigest(),
        "config": asdict(config),
        "steps": steps,
        "optimizer": {
            "name": "Adam",
            "initial_learning_rate": learning_rate,
            "minimum_learning_rate": learning_rate * 0.01,
            "sampled_interior_nodes": 2048,
            "all_perimeter_nodes_each_step": True,
        },
        "seed": seed,
        "summary": summary,
        "trajectory": trajectory,
        "duration_seconds": time.monotonic() - started,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        output / "native-label-fit.npz",
        predicted=native_predicted,
        reference=native_reference,
    )
    torch.save(
        {
            "config": asdict(config),
            "coefficients": coefficients.detach().cpu(),
            "manifest_sha256": report["manifest_sha256"],
            "ids": [record["id"] for record in records],
        },
        output / "coefficients.pt",
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--layers", type=int, default=24)
    parser.add_argument("--knots", type=int, default=129)
    parser.add_argument("--per-source", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1741)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--native-index", type=Path, action="append", default=[])
    arguments = parser.parse_args()
    report = run_capacity_probe(
        arguments.manifest,
        arguments.output,
        config=CouplingFlowConfig(layers=arguments.layers, knots=arguments.knots),
        steps=arguments.steps,
        learning_rate=arguments.learning_rate,
        per_source=arguments.per_source,
        seed=arguments.seed,
        device=arguments.device,
        native_indexes=arguments.native_index,
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in report["summary"].items()
                if key != "per_capture"
            }
        )
    )


if __name__ == "__main__":
    main()
