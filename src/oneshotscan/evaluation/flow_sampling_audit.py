"""RGB-only solver and seed sensitivity of the fresh geometry probability flow."""

import argparse
import json
from pathlib import Path

import numpy as np

from oneshotscan.data.io import write_json
from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.evaluation.geometry_recovery import array_fingerprint
from oneshotscan.evaluation.heuristic_geometry import EXAMPLE_IDS, file_sha256
from oneshotscan.evaluation.photo_geometry import (
    METRIC_HW,
    distribution,
    sample_grid,
    unit_lattice,
)
from oneshotscan.pipeline.flow_scanner import FlowGeometryScanner


def compare_predictions(reference, candidate):
    """Compare hypotheses in native units, without treating either as truth."""
    first_grid, first_ratio = reference
    second_grid, second_ratio = candidate
    material = unit_lattice(METRIC_HW)
    delta = sample_grid(second_grid, material) - sample_grid(first_grid, material)
    return {
        "map_displacement_source_px": distribution(
            np.linalg.norm(delta, axis=-1).ravel()
        ),
        "relative_page_ratio_change": abs(second_ratio / first_ratio - 1),
    }


def audit_photo(
    scanner, photo, *, solver_steps=(32, 64, 128), seeds=(1741, 1742, 1743)
):
    if (
        len(solver_steps) < 2
        or len(set(solver_steps)) != len(solver_steps)
        or any(type(steps) is not int or steps < 1 for steps in solver_steps)
        or len(seeds) < 2
        or len(set(seeds)) != len(seeds)
        or any(type(seed) is not int for seed in seeds)
    ):
        raise ValueError("Sampling audit requires distinct solver sizes and seeds")

    canonical_steps = 64
    reference_steps = max(solver_steps)
    requests = {(steps, seeds[0]) for steps in solver_steps}
    requests.update((canonical_steps, seed) for seed in seeds)
    predictions = {}
    arrays = {}
    failures = {}

    for steps, seed in sorted(requests):
        key = f"steps-{steps}_seed-{seed}"

        try:
            grid, ratio, diagnostics = scanner.predict(photo, steps=steps, seed=seed)
        except ValueError as error:
            failures[key] = str(error)
            continue

        predictions[(steps, seed)] = (grid, ratio)
        arrays[key] = np.asarray(grid)
        arrays[key + "_ratio"] = np.array(ratio)

    reference = predictions.get((reference_steps, seeds[0]))
    canonical = predictions.get((canonical_steps, seeds[0]))
    solver = {}
    spread = {}

    for steps in solver_steps:
        candidate = predictions.get((steps, seeds[0]))

        if reference is not None and candidate is not None:
            solver[str(steps)] = compare_predictions(reference, candidate)

    for seed in seeds:
        candidate = predictions.get((canonical_steps, seed))

        if canonical is not None and candidate is not None:
            spread[str(seed)] = compare_predictions(canonical, candidate)

    report = {
        "input_sha256": array_fingerprint(photo),
        "input_hw": list(photo.shape[:2]),
        "solver_reference_steps": reference_steps,
        "solver_seed": seeds[0],
        "solver_steps": list(solver_steps),
        "solver_comparison": solver,
        "seed_comparison_steps": canonical_steps,
        "seed_reference": seeds[0],
        "seed_comparison": spread,
        "failed_predictions": failures,
        "uses_geometry_labels": False,
        "complete_scanner_accuracy_evaluation": False,
        "interpretation": (
            "Differences measure numerical and seed sensitivity of raw coordinate "
            "hypotheses. The higher-step sample is not a known exact solution. "
            "Low displacement does not demonstrate correct geometry or calibrated "
            "uncertainty. Topology, coverage and source support are not scored here."
        ),
    }
    return report, arrays


def run_audit(manifest, native_rgb_root, checkpoint, output, *, device="cpu"):
    output = Path(output)

    if output.exists():
        raise FileExistsError("Sampling diagnostics require a fresh output directory")

    scanner = FlowGeometryScanner(checkpoint, device=device, steps=64, seed=1741)
    pages = RGBPages(manifest, "validation")
    entries = {entry["id"]: index for index, entry in enumerate(pages.entries)}

    if len(pages) != 126 or set(EXAMPLE_IDS) - set(entries):
        raise ValueError("Sampling diagnostics require the fixed development split")

    output.mkdir(parents=True)
    reports = []

    for identifier in EXAMPLE_IDS:
        index = entries[identifier]
        photo, _, _, composition = native_validation_composition(
            pages, index, native_rgb_root, isotropic_augmentation=True
        )
        report, arrays = audit_photo(scanner, photo)
        report.update(id=identifier, composition=composition)
        np.savez_compressed(output / f"{identifier}.npz", **arrays)
        write_json(output / f"{identifier}.json", report)
        reports.append(report)

    report = {
        "schema": "oneshotscan-probability-flow-sampling-diagnostic-v1",
        "checkpoint": scanner.receipt,
        "manifest_sha256": file_sha256(manifest),
        "source_sha256": file_sha256(__file__),
        "inference_inputs": ["ordinary unmarked RGB photograph"],
        "role": "three-case numerical diagnostic; never native scanner qualification",
        "full_native_evaluation_required": True,
        "per_sample": reports,
    }
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--native-rgb-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    report = run_audit(
        args.manifest,
        args.native_rgb_root,
        args.checkpoint,
        args.output,
        device=args.device,
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
