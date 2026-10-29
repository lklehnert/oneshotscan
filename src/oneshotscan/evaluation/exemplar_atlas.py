"""Test an observed-deformation atlas with annotation-assisted alignment/selection."""

import argparse
from collections import Counter
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from oneshotscan.aspect.shape import material_dimensions
from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import file_hash, load_rgb_manifest, safe_path
from oneshotscan.evaluation.photo_geometry import METRIC_HW, distribution
from oneshotscan.geometry.exemplar_atlas import (
    UNIT_CORNERS,
    canonical_exemplar,
    corner_homography,
    match_atlas_oracle,
    page_corners,
    project_points,
    resample_material_grid,
)
from oneshotscan.geometry.grid import resize_points


FIXED_MANIFEST_SHA256 = (
    "358b232406a60e994ae7599886152eb9a54a2e46d822d716e25223d3bdace294"
)
FIXED_FRAME_REPORT_SHA256 = (
    "1e09f0fb0d6d652f9674d8b1f302a03e9451e26edcff0c26c0629cc16ddfae80"
)
COMMON_CASES = {"08_00010_1", "08_00018_1", "10_00041_1"}


def load_annotation(root, entry):
    path = safe_path(root, entry["path"])

    if file_hash(path) != entry["sha256"]:
        raise ValueError("Atlas annotation differs from its recorded file hash")

    with np.load(path, allow_pickle=False) as arrays:
        xy = arrays["xy"].astype(np.float64)
        xyz = arrays["xyz"].astype(np.float64)

    page_corners(xy)

    if (
        xyz.ndim != 3
        or xyz.shape[-1] != 3
        or min(xyz.shape[:2]) < 2
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Atlas aspect labels require a finite complete XYZ field")

    return xy, xyz


def reference_from_composition(xy, prepared_hw, entry, frame_record):
    """Reconstruct only scoring coordinates from a frozen native frame receipt."""
    composition = frame_record["composition"]
    source_hw = tuple(composition["source_rgb_hw"])
    turns = composition["quarter_turns_ccw"]
    affine = np.asarray(composition["affine"], dtype=np.float64)

    if (
        frame_record["id"] != entry["id"]
        or composition["source_rgb_sha256"] != entry["source_rgb_sha256"]
        or len(source_hw) != 2
        or any(type(size) is not int or size < 2 for size in source_hw)
        or type(turns) is not int
        or turns not in range(4)
        or affine.shape != (2, 3)
        or not np.isfinite(affine).all()
        or composition["isotropic_augmentation"] is not True
        or not np.allclose(affine[:, :2], np.eye(2) * affine[0, 0])
        or affine[0, 0] <= 0
    ):
        raise ValueError(
            "The fixed native composition frame does not match its capture"
        )

    transformed = resize_points(xy, prepared_hw, source_hw)
    height, width = source_hw

    for _ in range(turns):
        transformed = np.stack(
            (transformed[..., 1], width - 1 - transformed[..., 0]), axis=-1
        )
        height, width = width, height

    if (
        list((height, width)) != frame_record["input_hw"]
        or frame_record["input_hw"] != composition["composition_hw"]
    ):
        raise ValueError(
            "Native composition dimensions do not match the recorded rotation"
        )

    transformed = transformed @ affine[:, :2].T + affine[:, 2]
    origin = int(np.argmin(page_corners(transformed).sum(axis=-1)))
    canonical = np.rot90(transformed, origin).copy()
    return resample_material_grid(canonical, METRIC_HW), origin


def selected_candidate_errors(canonical, reference, image_hw):
    """Independently check selected GPU hypotheses and both coordinate-unit scores."""
    transform = corner_homography(UNIT_CORNERS, page_corners(reference))
    mapped, supported = project_points(canonical, transform)
    upper = np.asarray(image_hw[::-1]) - 1
    supported &= (mapped >= -1e-7).all(axis=-1)
    supported &= (mapped <= upper + 1e-7).all(axis=-1)
    delta = mapped - reference
    source = np.linalg.norm(delta, axis=-1).reshape(-1)
    normalized = np.linalg.norm(delta * (320 / np.asarray(image_hw[::-1])), axis=-1)
    normalized = normalized.reshape(-1)
    missing = ~supported.reshape(-1)
    source[missing] = np.hypot(*image_hw)
    normalized[missing] = np.hypot(320, 320)
    return {"source_px": source, "320eq_px": normalized}, mapped


def core_source_hashes():
    package = Path(__file__).resolve().parents[1]
    relatives = (
        "evaluation/exemplar_atlas.py",
        "geometry/exemplar_atlas.py",
        "data/rgb_data.py",
        "geometry/grid.py",
        "aspect/shape.py",
        "evaluation/photo_geometry.py",
    )
    return {relative: file_hash(package / relative) for relative in relatives}


def build_atlas(root, training, output):
    if not training or any(
        entry["split"] != "train"
        or entry["source_dataset"] not in {"doc3d", "uvdoc-raw"}
        for entry in training
    ):
        raise ValueError("Atlas fitting accepts permitted training entries only")

    path = output / "atlas-fields.npy"

    if path.exists() or path.is_symlink():
        raise FileExistsError("Atlas construction must not overwrite an existing bank")

    bank = np.lib.format.open_memmap(
        path,
        mode="w+",
        dtype=np.float32,
        shape=(len(training) * 4, *METRIC_HW, 2),
    )
    records = []

    for index, entry in enumerate(training):
        xy, xyz = load_annotation(root, entry)

        for turns in range(4):
            bank[index * 4 + turns] = canonical_exemplar(
                xy, METRIC_HW, quarter_turns=turns
            )
            width, height = material_dimensions(np.rot90(xyz, turns))

            if not np.isfinite(width + height) or min(width, height) <= 0:
                raise ValueError(
                    "Atlas exemplars require a positive finite material aspect"
                )

            records.append(
                {
                    "id": entry["id"],
                    "source_dataset": entry["source_dataset"],
                    "quarter_turns": turns,
                    "width_over_height": float(width / height),
                    "annotation_sha256": entry["sha256"],
                }
            )

        if (index + 1) % 200 == 0:
            print(f"ATLAS_TRAINING_SHAPES {index + 1}/{len(training)}", flush=True)

    bank.flush()
    del bank
    index = {
        "bank_sha256": file_hash(path),
        "bank_shape": [len(records), *METRIC_HW, 2],
        "bank_dtype": "float32; projection and scoring use float64",
        "records": records,
    }
    write_json(output / "atlas-index.json", index)
    return np.load(path, mmap_mode="r", allow_pickle=False), index


def run_atlas_diagnostic(manifest, frame_report, output, *, device="cpu", chunk=32):
    manifest, frame_report, output = map(Path, (manifest, frame_report, output))

    if device not in {"cpu", "cuda"} or type(chunk) is not int or chunk < 1:
        raise ValueError(
            "A supported device and positive atlas chunk size are required"
        )

    if output.exists() or output.is_symlink():
        raise FileExistsError("The atlas diagnostic requires a new output directory")

    if file_hash(manifest) != FIXED_MANIFEST_SHA256:
        raise ValueError(
            "This experiment requires the fixed expanded Doc3D/UVDoc manifest"
        )

    if file_hash(frame_report) != FIXED_FRAME_REPORT_SHA256:
        raise ValueError("The fixed native composition frame report has changed")

    payload = load_rgb_manifest(manifest)
    training = [entry for entry in payload["samples"] if entry["split"] == "train"]
    validation = [
        entry for entry in payload["samples"] if entry["split"] == "validation"
    ]
    sources = Counter(entry["source_dataset"] for entry in training)
    source_report = json.loads(frame_report.read_text())
    frame_records = {record["id"]: record for record in source_report["per_sample"]}
    validation_ids = [entry["id"] for entry in validation]
    protocol = source_report["protocol"]

    if (
        len(training) != 2111
        or sources != {"doc3d": 1337, "uvdoc-raw": 774}
        or len(validation) != 126
        or len(frame_records) != 126
        or set(frame_records) != set(validation_ids)
        or protocol["complete_validation_split"] is not True
        or protocol["composition_frame"] != "native-capture"
        or protocol["isotropic_augmentation"] is not True
        or protocol["metric_grid_hw"] != list(METRIC_HW)
        or protocol["manifest_sha256"] != FIXED_MANIFEST_SHA256
        or any(entry["source_dataset"] != "uvdoc-raw" for entry in validation)
    ):
        raise ValueError(
            "Atlas fitting and scoring must preserve the fixed corpus and split"
        )

    output.mkdir(parents=True)
    (output / "cases").mkdir()
    started = time.perf_counter()
    source_hashes = core_source_hashes()
    configuration = {
        "schema": "oneshotscan-complete-exemplar-oracle-v1",
        "manifest_sha256": FIXED_MANIFEST_SHA256,
        "native_frame_report_sha256": FIXED_FRAME_REPORT_SHA256,
        "source_sha256": source_hashes,
        "training_ids": [entry["id"] for entry in training],
        "training_sources": dict(sources),
        "validation_ids": validation_ids,
        "metric_grid_hw": list(METRIC_HW),
        "material_orientations_per_training_shape": 4,
        "pose_alignment": "annotation corners determine a per-capture homography",
        "selection": "one whole exemplar per capture; separate p95 and median oracles",
        "inference_inputs": None,
        "annotation_inputs": [
            "training shapes",
            "development corners",
            "selection errors",
        ],
        "source_support": "projective poles and source-outside points receive diagonal penalties",
        "topology_checked": False,
        "boundary_tap_support_checked": False,
        "qualifying_scanner_result": False,
        "scanner_target_achieved": False,
        "is_formal_lower_bound_for_other_atlas_models": False,
        "device": str(device),
        "chunk_size": chunk,
        "torch_version": torch.__version__,
    }
    write_json(output / "configuration.json", configuration)

    if str(device).startswith("cuda"):
        if not torch.cuda.is_available():
            raise ValueError(
                "The atlas GPU diagnostic requires an available CUDA runtime"
            )

        torch.cuda.reset_peak_memory_stats()

    bank, atlas = build_atlas(manifest.parent, training, output)
    records = []
    pooled = {
        name: {"source_px": [], "320eq_px": []}
        for name in (
            "p95_selected_exemplar",
            "median_selected_exemplar",
            "corner_homography",
        )
    }
    flat_v, flat_u = np.meshgrid(
        np.linspace(0, 1, METRIC_HW[0]),
        np.linspace(0, 1, METRIC_HW[1]),
        indexing="ij",
    )
    flat = np.stack((flat_u, flat_v), axis=-1)

    for number, entry in enumerate(validation, start=1):
        xy, xyz = load_annotation(manifest.parent, entry)
        frame_record = frame_records[entry["id"]]
        reference, origin = reference_from_composition(
            xy, tuple(payload["input_hw"]), entry, frame_record
        )
        image_hw = tuple(frame_record["input_hw"])
        match = match_atlas_oracle(
            bank, reference, image_hw, device=device, chunk=chunk
        )
        reference_width, reference_height = material_dimensions(np.rot90(xyz, origin))
        reference_aspect = reference_width / reference_height
        record = {
            "id": entry["id"],
            "input_hw": list(image_hw),
            "composition": frame_record["composition"],
            "reference_material_origin": origin,
            "reference_width_over_height": float(reference_aspect),
            "methods": {},
        }
        arrays = {}
        selected = {
            "p95_selected_exemplar": (
                match.p95_selected_index,
                match.p95_selected_errors,
            ),
            "median_selected_exemplar": (
                match.median_selected_index,
                match.median_selected_errors,
            ),
            "corner_homography": (None, None),
        }

        for name, (index, gpu_errors) in selected.items():
            field = flat if index is None else bank[index]
            values, prediction = selected_candidate_errors(field, reference, image_hw)

            if gpu_errors is not None:
                np.testing.assert_allclose(
                    values["source_px"], gpu_errors, atol=1e-7, rtol=1e-10
                )

            details = {
                "source_px": distribution(values["source_px"]),
                "320eq_px": distribution(values["320eq_px"]),
            }

            if index is not None:
                exemplar = atlas["records"][index]
                details["exemplar"] = exemplar
                details["relative_aspect_error"] = float(
                    abs(exemplar["width_over_height"] / reference_aspect - 1)
                )

            for units, errors in values.items():
                pooled[name][units].append(errors)
                arrays[name + "_" + units] = errors

            if entry["id"] in COMMON_CASES:
                arrays[name + "_xy"] = prediction

            record["methods"][name] = details

        if entry["id"] in COMMON_CASES:
            arrays["reference_xy"] = reference

        case_path = output / "cases" / (entry["id"] + ".npz")
        np.savez_compressed(case_path, **arrays)
        record["errors_sha256"] = file_hash(case_path)
        records.append(record)
        write_json(output / "records.json", records)
        print(
            f"ATLAS_CAPTURE {number}/126 {entry['id']} "
            + json.dumps(record["methods"]["p95_selected_exemplar"]["source_px"]),
            flush=True,
        )

    summaries = {
        name: {
            units: distribution(np.concatenate(arrays))
            for units, arrays in values.items()
        }
        for name, values in pooled.items()
    }
    report = {
        "protocol": configuration,
        "captures": len(records),
        "training_captures": len(training),
        "atlas_exemplars_including_rotations": len(bank),
        "atlas_index_sha256": file_hash(output / "atlas-index.json"),
        "summary": summaries,
        "per_sample": records,
        "resources": {
            "wall_seconds": time.perf_counter() - started,
            "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            "cuda_peak_allocated_bytes": (
                torch.cuda.max_memory_allocated()
                if str(device).startswith("cuda")
                else 0
            ),
            "cuda_device": (
                torch.cuda.get_device_name() if str(device).startswith("cuda") else None
            ),
        },
        "qualifying_scanner_result": False,
        "interpretation": (
            "Oracle corner alignment and error-based whole-exemplar selection are unavailable "
            "to an RGB scanner. Results diagnose this fixed corner-aligned atlas only; "
            "they are not a mathematical lower bound for other alignments or interpolated atlases. "
            "Topology and boundary-tap support remain untested. Repeated development use "
            "does not establish unseen-data generalization."
        ),
    }

    if core_source_hashes() != source_hashes:
        raise ValueError("Atlas implementation changed during the diagnostic")

    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--frame-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--chunk-size", type=int, default=32)
    arguments = parser.parse_args()
    result = run_atlas_diagnostic(
        arguments.manifest,
        arguments.frame_report,
        arguments.output,
        device=arguments.device,
        chunk=arguments.chunk_size,
    )
    print("REPORT", arguments.output / "report.json")
    print("SUMMARY", json.dumps(result["summary"]))


if __name__ == "__main__":
    main()
