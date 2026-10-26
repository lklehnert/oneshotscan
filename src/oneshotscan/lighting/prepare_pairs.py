"""Prepare lighting supervision after RGB-only geometry inference."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from oneshotscan.data.capture_rgb import CaptureRGBPages
from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import file_hash, safe_path
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.geometry.resample import bilinear_samples, resample
from oneshotscan.lighting.illumination import srgb_to_linear
from oneshotscan.lighting.paired_data import SCHEMA, validate_pair_arrays
from oneshotscan.lighting.spherical_lighting import geometry_context
from oneshotscan.pipeline.scanner import GeometryScanner, ModelAssets


def lighting_work_map(backward, output_hw):
    uv = GridSpec(*output_hw).uv().reshape(*output_hw, 2)
    coordinates = uv * (np.asarray(backward.valid.shape[::-1]) - 1)
    xy, inside = bilinear_samples(backward.xy, coordinates)
    valid, _ = bilinear_samples(backward.valid.astype(np.float32), coordinates)
    support, _ = bilinear_samples(backward.support, coordinates)
    return replace(
        backward,
        xy=xy.astype(np.float32),
        valid=inside & (valid >= 1 - 1e-6),
        support=support,
        diagnostics={**backward.diagnostics, "lighting_work_hw": list(output_hw)},
    )


def prepare_pair_arrays(original_rgb, prediction, reference):
    """Reference fields define losses; every conditioning field was predicted first."""
    restored = prediction["restoration"]
    height, width = restored.result.image.shape[:2]
    work_hw = (320, 224) if height >= width else (224, 320)
    backward = lighting_work_map(restored.backward, work_hw)
    observed = resample(original_rgb, backward)
    target, inside = bilinear_samples(reference["target_rgb"], backward.xy)
    blank, _ = bilinear_samples(reference["illumination_rgb"], backward.xy)
    support, _ = bilinear_samples(reference["support"].astype(float), backward.xy)
    selected = observed.valid & backward.valid & inside & (support >= 1 - 1e-6)

    if backward.source_mask is not None:
        supported_taps, _ = bilinear_samples(
            backward.source_mask.astype(float), backward.xy
        )
        selected &= supported_taps >= 1 - 1e-6

    roi, _ = bilinear_samples(prediction["roi"]["heatmap"], backward.xy)
    roi = np.maximum(roi, prediction["roi"]["positive_floor"]) * observed.valid
    context, context_receipt = geometry_context(prediction["grid"], work_hw)
    blank = np.clip(blank, 0, 1).astype(np.float32)
    arrays = {
        "original_rgb": original_rgb.astype(np.float32),
        "image": observed.image.astype(np.float32),
        "target": target.astype(np.float32),
        "scan_valid": observed.valid.astype(bool),
        "supervision_valid": selected.astype(bool),
        "geometry": context,
        "roi": np.clip(roi, 0, 1).astype(np.float32),
        "illumination_linear": srgb_to_linear(blank),
        "blank": blank,
    }
    validate_pair_arrays(arrays, work_hw)
    return arrays, {
        "work_hw": list(work_hw),
        "supervised_pixels": int(selected.sum()),
        "predicted_scan_pixels": int(observed.valid.sum()),
        "geometry": context_receipt,
        "reference_scope": reference["scope"],
    }


def save_pair(path, arrays, remaining_bytes):
    if path.exists() or path.is_symlink():
        raise FileExistsError(
            "Prepared lighting pairs must not overwrite existing files"
        )

    stored = {}

    for name, value in arrays.items():
        if np.issubdtype(value.dtype, np.floating):
            compact = value.astype(np.float16)
            error = np.max(np.abs(compact.astype(np.float32) - value))
            stored[name] = compact if error <= 1e-3 else value
        else:
            stored[name] = value

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")

    with temporary.open("wb") as destination:
        np.savez_compressed(destination, **stored)

    size = temporary.stat().st_size

    if size > remaining_bytes:
        temporary.unlink()
        raise ValueError("Lighting cache exceeded its approved storage budget")

    temporary.replace(path)
    return size


def source_configuration(manifest, scanner, pages, train_variants, seed, max_bytes):
    source_root = Path(__file__).resolve().parents[1]
    return {
        "schema": "oneshotscan-photo-lighting-preparation-v1",
        "manifest_sha256": file_hash(manifest),
        "capture_inputs": ["unmarked RGB photograph"],
        "training_sources": ["uvdoc-raw"],
        "upstream_geometry_training_sources": ["doc3d", "uvdoc-raw"],
        "ground_truth_in_conditioning_inputs": False,
        "camera_intrinsics_used": False,
        "geometry_model_sha256": scanner.hashes,
        "composition": "source-proportion letterboxing and isotropic augmentation",
        "reference": "known encoded-RGB composition; physical albedo unavailable",
        "illumination_target": "linearized observed blank, clipped at encoded white",
        "training_variants_per_capture": train_variants,
        "validation_variants_per_capture": 1,
        "seed": seed,
        "maximum_cache_bytes": max_bytes,
        "storage_float_policy": "float16 when absolute error is at most 0.001, otherwise float32",
        "training_tensor_dtype": "float32",
        "native_frame_receipts": {
            split: dataset.frame_receipts for split, dataset in pages.items()
        },
        "source_sha256": {
            str(path.relative_to(source_root)): file_hash(path)
            for path in sorted(source_root.rglob("*.py"))
        },
    }


def prepare_lighting_pairs(
    manifest,
    native_rgb_root,
    output,
    *,
    model_directory=None,
    grid_checkpoint=None,
    device="cuda",
    train_variants=2,
    seed=173,
    maximum_bytes=2 * 1024**3,
    resume=False,
):
    manifest, output = map(Path, (manifest, output))

    if not 1 <= train_variants <= 4 or not 1 <= maximum_bytes <= 4 * 1024**3:
        raise ValueError("Lighting preparation needs bounded variants and storage")

    if not resume and (output.exists() or output.is_symlink()):
        raise FileExistsError("Lighting preparation needs a fresh output directory")

    if resume and not (output / "manifest.json").is_file():
        raise FileNotFoundError("Lighting preparation has no recovery manifest")

    torch.set_num_threads(2)
    cv2.setNumThreads(2)

    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA preparation requested but unavailable")

        torch.cuda.set_per_process_memory_fraction(0.6)

    assets = (
        ModelAssets()
        if model_directory is None
        else ModelAssets.from_directory(model_directory)
    )

    if grid_checkpoint is not None:
        assets = replace(assets, grid=Path(grid_checkpoint))

    scanner = GeometryScanner(assets, device=device)
    pages = {
        split: CaptureRGBPages(manifest, split, native_rgb_root)
        for split in ("train", "validation")
    }
    configuration = source_configuration(
        manifest, scanner, pages, train_variants, seed, maximum_bytes
    )
    payload = {
        "schema": SCHEMA,
        "configuration": configuration,
        "complete": False,
        "samples": [],
    }

    if resume:
        payload = json.loads((output / "manifest.json").read_text())

        if (
            payload.get("configuration") != configuration
            or payload.get("schema") != SCHEMA
        ):
            raise ValueError(
                "Lighting cache recovery requires identical sources and settings"
            )

        for entry in payload["samples"]:
            if entry["status"] == "ok":
                path = safe_path(output, entry["path"])

                if file_hash(path) != entry["sha256"]:
                    raise ValueError("Lighting cache recovery found a changed pair")

    else:
        output.mkdir(parents=True)
        write_json(output / "manifest.json", payload)

    completed = {entry["id"] for entry in payload["samples"]}
    used_bytes = sum(entry.get("bytes", 0) for entry in payload["samples"])
    started = time.perf_counter()

    for split, dataset in pages.items():
        variants = train_variants if split == "train" else 1

        for index, capture in enumerate(dataset.entries):
            for variant in range(variants):
                identifier = f"{split}-{capture['id']}-v{variant}"

                if identifier in completed:
                    continue

                dataset.rng = np.random.default_rng(seed + 10000 * variant + index)
                image, _, _, reference = dataset.composition(
                    index, return_reference=True
                )
                entry = {
                    "id": identifier,
                    "capture_id": capture["id"],
                    "geometry_id": capture["geometry_id"],
                    "split": split,
                    "variant": variant,
                }

                if reference is None:
                    entry.update(
                        status="unavailable_reference",
                        reason="No paired photometric target for this native Doc3D RGB",
                    )
                else:
                    try:
                        prediction = scanner.scan(image)
                        arrays, receipt = prepare_pair_arrays(
                            image, prediction, reference
                        )
                    except ValueError as error:
                        entry.update(status="rejected_upstream", reason=str(error))
                    else:
                        relative = f"pairs/{identifier}.npz"
                        path = output / relative
                        size = save_pair(path, arrays, maximum_bytes - used_bytes)
                        used_bytes += size
                        entry.update(
                            status="ok",
                            path=relative,
                            sha256=file_hash(path),
                            bytes=size,
                            **receipt,
                        )

                payload["samples"].append(entry)
                write_json(output / "manifest.json", payload)

                if len(payload["samples"]) % 50 == 0:
                    print(
                        json.dumps(
                            {"prepared": len(payload["samples"]), "bytes": used_bytes}
                        ),
                        flush=True,
                    )

    payload["complete"] = True
    payload["cache_bytes"] = used_bytes
    payload["duration_seconds_this_invocation"] = time.perf_counter() - started
    write_json(output / "manifest.json", payload)
    return {
        "samples": len(payload["samples"]),
        "accepted": sum(entry["status"] == "ok" for entry in payload["samples"]),
        "rejected_or_unavailable": sum(
            entry["status"] != "ok" for entry in payload["samples"]
        ),
        "cache_bytes": used_bytes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--native-rgb-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-directory", type=Path)
    parser.add_argument("--grid-checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--train-variants", type=int, default=2)
    parser.add_argument("--seed", type=int, default=173)
    parser.add_argument("--maximum-bytes", type=int, default=2 * 1024**3)
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    print(json.dumps(prepare_lighting_pairs(**vars(arguments)), indent=2))


if __name__ == "__main__":
    main()
