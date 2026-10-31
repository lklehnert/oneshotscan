"""Train a non-neural RGB kernel geometry operator on allowed training captures."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import resource
import time

import numpy as np

from oneshotscan.aspect.shape import material_dimensions
from oneshotscan.geometry.kernel_operator import (
    KernelConfig,
    RGBKernelOperator,
    file_hash,
    rgb_kernel_features,
)
from oneshotscan.geometry.resample import bilinear_samples


def source_hashes():
    package = Path(__file__).resolve().parents[1]
    paths = (
        Path(__file__),
        package / "geometry/kernel_operator.py",
        package / "data/rgb_data.py",
        package / "aspect/shape.py",
        package / "geometry/resample.py",
    )
    return {str(path.relative_to(package)): file_hash(path) for path in paths}


def geometry_target(xy, xyz, photo_hw, grid_hw):
    corners = xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    origin = int(np.argmin(corners.sum(axis=-1)))
    canonical = np.rot90(xy, origin)
    width, height = material_dimensions(np.rot90(xyz, origin))
    v, u = np.meshgrid(
        np.linspace(0, canonical.shape[0] - 1, grid_hw[0]),
        np.linspace(0, canonical.shape[1] - 1, grid_hw[1]),
        indexing="ij",
    )
    grid, valid = bilinear_samples(canonical, np.stack((u, v), axis=-1))

    if not valid.all() or not np.isfinite(grid).all():
        raise ValueError("A complete finite training geometry target is required")

    unit = (grid + 0.5) / np.asarray(photo_hw[::-1])
    return np.concatenate((unit.ravel(), [np.log(width / height)])).astype(np.float32)


def prepare_cache(manifest, output, *, seed=7171, fixed_eight=False):
    from oneshotscan.data.rgb_data import RGBPages

    output = Path(output)

    if output.exists():
        raise ValueError("Inspect and preserve the existing kernel training cache")

    output.mkdir(parents=True)
    pages = RGBPages(manifest, "train", seed=seed)
    indices = list(range(len(pages)))

    if fixed_eight:
        indices = []

        for source in ("doc3d", "uvdoc-raw"):
            selected = sorted(
                (
                    index
                    for index, entry in enumerate(pages.entries)
                    if entry["source_dataset"] == source
                ),
                key=lambda index: pages.entries[index]["id"],
            )[:4]

            if len(selected) != 4:
                raise ValueError(
                    "Kernel capacity testing requires four captures per source"
                )

            indices.extend(selected)

    features, targets, ids, sources = [], [], [], []
    config = KernelConfig()
    rotations = 1 if fixed_eight else 4

    for position, index in enumerate(indices):
        photo, _, xy = pages.composition(index)
        xyz = pages.samples[index]["xyz"]
        entry = pages.entries[index]

        for _ in range(rotations):
            features.append(rgb_kernel_features(photo, config))
            targets.append(geometry_target(xy, xyz, photo.shape[:2], config.grid_hw))
            ids.append(entry["id"])
            sources.append(entry["source_dataset"])
            old_width = photo.shape[1]
            photo = np.rot90(photo).copy()
            xy = np.stack((xy[..., 1], old_width - 1 - xy[..., 0]), axis=-1)

        if (position + 1) % 200 == 0:
            print(
                json.dumps({"prepared_captures": position + 1, "rows": len(ids)}),
                flush=True,
            )

    data = output / "training.npz"
    np.savez_compressed(
        data,
        features=np.stack(features),
        targets=np.stack(targets),
        ids=np.asarray(ids),
        sources=np.asarray(sources),
    )
    metadata = {
        "schema": "oneshotscan-rgb-kernel-cache-v1",
        "configuration": asdict(config),
        "manifest_sha256": file_hash(manifest),
        "arrays_sha256": file_hash(data),
        "source_sha256": source_hashes(),
        "seed": seed,
        "rows": len(ids),
        "unique_training_captures": len(set(ids)),
        "rotations_per_composition": rotations,
        "fixed_eight": fixed_eight,
        "prepared_frame_hw": list(pages.input_hw),
    }
    (output / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def training_holdout(ids, seed):
    ids = np.asarray(ids)
    unique = np.unique(ids)

    if len(unique) < 10:
        return np.ones(len(ids), dtype=bool), np.zeros(len(ids), dtype=bool)

    generator = np.random.default_rng(seed)
    held_ids = generator.permutation(unique)[: max(1, round(len(unique) * 0.2))]
    validation = np.isin(ids, held_ids)
    return ~validation, validation


def fit_arrays(features, targets, ids, config, *, seed=7171, device="cuda"):
    import torch

    if (
        features.ndim != 2
        or targets.ndim != 2
        or len(features) != len(targets)
        or len(ids) != len(features)
        or len(features) < 2
        or not np.isfinite(features).all()
        or not np.isfinite(targets).all()
    ):
        raise ValueError("The kernel fit requires aligned finite training rows")

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()
    train, validation = training_holdout(ids, seed)
    features = torch.as_tensor(features, dtype=torch.float32, device=device)
    targets = torch.as_tensor(targets, dtype=torch.float32, device=device)

    def standardize(reference, query):
        mean = reference.mean(0)
        scale = reference.std(0, unbiased=False).clamp_min(0.03)
        return (reference - mean) / scale, (query - mean) / scale, mean, scale

    def distances(first, second):
        values = (
            (first * first).sum(1)[:, None]
            + (second * second).sum(1)[None]
            - 2 * first @ second.T
        ) / first.shape[1]
        return values.clamp_min(0)

    def solve(centers, values, bandwidth_squared):
        squared = distances(centers, centers)
        kernel = torch.exp(-squared / (2 * bandwidth_squared))
        kernel.diagonal().add_(config.ridge)
        cholesky, info = torch.linalg.cholesky_ex(kernel)

        if int(info) != 0:
            raise ValueError(
                "The declared kernel ridge does not yield a positive definite fit"
            )

        mean = values.mean(0)
        coefficients = torch.cholesky_solve(values - mean, cholesky)
        return coefficients, mean

    def reference_distance(centers):
        generator = torch.Generator(device=device).manual_seed(seed)
        first = torch.randint(len(centers), (4096,), generator=generator, device=device)
        second = torch.randint(
            len(centers), (4096,), generator=generator, device=device
        )
        pairs = ((centers[first] - centers[second]) ** 2).mean(1)
        positive = pairs[pairs > 1e-8]

        if not len(positive):
            raise ValueError("All kernel training appearances are indistinguishable")

        return float(positive.median())

    selection = []
    selected_factor = 1.0

    with torch.inference_mode():
        if validation.any():
            reference, query, _, _ = standardize(features[train], features[validation])
            bandwidth_base = reference_distance(reference)

            for factor in (0.5, 1.0, 2.0):
                bandwidth_squared = bandwidth_base * factor**2
                coefficients, mean = solve(reference, targets[train], bandwidth_squared)
                kernel = torch.exp(
                    -distances(query, reference) / (2 * bandwidth_squared)
                )
                prediction = kernel @ coefficients + mean
                delta = (prediction[:, :-1] - targets[validation, :-1]).reshape(-1, 2)
                errors = torch.linalg.vector_norm(delta, dim=1) * 640
                measured = {
                    "bandwidth_factor": factor,
                    "prepared640_px": {
                        "median": float(errors.median()),
                        "p95": float(errors.quantile(0.95)),
                        "maximum": float(errors.max()),
                    },
                    "absolute_log_aspect_mean": float(
                        (prediction[:, -1] - targets[validation, -1]).abs().mean()
                    ),
                    "criterion": float(errors.mean() + errors.quantile(0.95) * 0.5),
                }
                selection.append(measured)
                print(
                    json.dumps({"internal_training_capture_holdout": measured}),
                    flush=True,
                )

            selected_factor = min(selection, key=lambda record: record["criterion"])[
                "bandwidth_factor"
            ]

        centers, _, mean_features, scale_features = standardize(features, features)
        bandwidth_squared = reference_distance(centers) * selected_factor**2
        coefficients, output_mean = solve(centers, targets, bandwidth_squared)
        model = RGBKernelOperator(
            config,
            mean_features.cpu().numpy(),
            scale_features.cpu().numpy(),
            centers.cpu().numpy(),
            coefficients.cpu().numpy(),
            output_mean.cpu().numpy(),
            bandwidth_squared,
        )

    report = {
        "internal_selection_scope": "capture-disjoint holdout drawn only from training",
        "training_rows_for_selection": int(train.sum()),
        "holdout_rows_for_selection": int(validation.sum()),
        "training_ids_for_selection": sorted(set(np.asarray(ids)[train].tolist())),
        "holdout_ids_for_selection": sorted(set(np.asarray(ids)[validation].tolist())),
        "selection": selection,
        "selected_bandwidth_factor": selected_factor,
        "bandwidth_squared": bandwidth_squared,
        "final_fit_rows": len(ids),
        "final_unique_training_ids": len(set(ids)),
        "resources": {
            "device": torch.cuda.get_device_name(device) if device != "cpu" else "cpu",
            "peak_cuda_allocated_bytes": (
                torch.cuda.max_memory_allocated(device) if device != "cpu" else 0
            ),
            "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            "fitting_wall_seconds": time.monotonic() - started,
        },
    }
    return model, report


def train_cache(cache, output, *, device="cuda", seed=7171):
    cache, output = Path(cache), Path(output)

    if output.exists():
        raise ValueError("Preserve the existing trained RGB kernel operator")

    metadata = json.loads((cache / "provenance.json").read_text())
    data = cache / "training.npz"

    if (
        metadata.get("schema") != "oneshotscan-rgb-kernel-cache-v1"
        or file_hash(data) != metadata["arrays_sha256"]
        or metadata["source_sha256"] != source_hashes()
    ):
        raise ValueError("The kernel training cache or its source has changed")

    config_values = dict(metadata["configuration"])
    config_values["grid_hw"] = tuple(config_values["grid_hw"])
    config = KernelConfig(**config_values)
    output.mkdir(parents=True)

    with np.load(data, allow_pickle=False) as arrays:
        model, report = fit_arrays(
            arrays["features"],
            arrays["targets"],
            arrays["ids"],
            config,
            seed=seed,
            device=device,
        )

    report["cache_provenance"] = metadata
    report["seed"] = seed
    report["uses_development_capture_labels_for_selection"] = False
    model_path = output / "model.npz"
    model.save(model_path, provenance=report)
    report["model_sha256"] = file_hash(model_path)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="operation", required=True)
    prepare = operations.add_parser("prepare")
    prepare.add_argument("--manifest", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--seed", type=int, default=7171)
    prepare.add_argument("--fixed-eight", action="store_true")
    fit = operations.add_parser("train")
    fit.add_argument("--cache", required=True)
    fit.add_argument("--output", required=True)
    fit.add_argument("--device", default="cuda")
    fit.add_argument("--seed", type=int, default=7171)
    arguments = vars(parser.parse_args())
    operation = arguments.pop("operation")
    report = (
        prepare_cache(**arguments)
        if operation == "prepare"
        else train_cache(**arguments)
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
