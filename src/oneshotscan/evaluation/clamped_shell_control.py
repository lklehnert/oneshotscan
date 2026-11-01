"""Annotation-assisted test of a boundary-actuated, flat-rest elastic sheet."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from oneshotscan.data.rgb_data import file_hash, load_rgb_manifest, safe_path
from oneshotscan.evaluation.chart_gauge_audit import (
    native_protocol_xy,
    origin,
    restore_native_xy,
)
from oneshotscan.evaluation.photo_geometry import (
    distribution,
    sample_grid,
    unit_lattice,
)
from oneshotscan.geometry.camera_sheet import fit_camera_annotations, project_sheet
from oneshotscan.geometry.clamped_shell import ClampedShell, ShellSettings


SHARED_CASES = ("08_00010_1", "08_00018_1", "10_00041_1")


def selected_entries(payload, mode, seed):
    if mode == "training-eight":
        rng = np.random.default_rng(seed)
        selected = []

        for source in ("doc3d", "uvdoc-raw"):
            candidates = [
                entry
                for entry in payload["samples"]
                if entry["source_dataset"] == source and entry["split"] == "train"
            ]

            if len(candidates) < 4:
                raise ValueError(
                    "The training control requires four captures per source"
                )

            chosen = rng.choice(len(candidates), size=4, replace=False)
            selected.extend(candidates[index] for index in chosen)

        validation_ids = {
            entry["id"]
            for entry in payload["samples"]
            if entry["split"] == "validation"
        }

        if {entry["id"] for entry in selected} & validation_ids:
            raise ValueError("Training and development capture IDs overlap")

        return selected

    validation = [
        entry for entry in payload["samples"] if entry["split"] == "validation"
    ]

    if len(validation) != 126 or len({entry["id"] for entry in validation}) != 126:
        raise ValueError("The diagnostic requires the fixed full126 development split")

    if mode == "native-three":
        selected = [entry for entry in validation if entry["id"] in SHARED_CASES]

        if {entry["id"] for entry in selected} != set(SHARED_CASES):
            raise ValueError("The common three cases are missing")

        return selected

    if mode != "native126":
        raise ValueError("Unknown shell-control mode")

    return validation


def scoring_errors(sheet, camera, source_hw, expected):
    sites = sample_grid(sheet, unit_lattice((177, 121)))
    xy, supported, _ = project_sheet(sites, camera, source_hw)
    height, width = source_hw
    in_photo = (
        (xy[..., 0] >= 0)
        & (xy[..., 0] <= width - 1)
        & (xy[..., 1] >= 0)
        & (xy[..., 1] <= height - 1)
    )
    supported = supported & in_photo
    delta = xy - expected
    native = np.linalg.norm(delta, axis=-1)
    analysis = np.linalg.norm(delta * (640 / np.array([width, height])), axis=-1)
    native[~supported] = np.hypot(height, width)
    analysis[~supported] = np.hypot(640, 640)
    return native.ravel(), analysis.ravel(), xy, supported


def material_height(sheet):
    width = np.linalg.norm(np.diff(sheet, axis=1), axis=-1).sum(axis=1).mean()
    height = np.linalg.norm(np.diff(sheet, axis=0), axis=-1).sum(axis=0).mean()

    if min(width, height) <= 0:
        raise ValueError("The annotated material axes are degenerate")

    return float(height / width)


def arm_settings(settings):
    arms = {}

    for rings in (1, 2):
        for bending in (1e-8, 1e-6, 1e-4):
            for body in ("zero", "initial-force-fit"):
                name = f"rings{rings}-bend{bending:g}-{body}"
                arms[name] = replace(
                    settings,
                    clamped_rings=rings,
                    bending_ratio=bending,
                    body_mode=body,
                )

    return arms


def annotation_state(manifest, payload, entry, mode):
    path = safe_path(manifest.parent, entry["path"])

    if file_hash(path) != entry["sha256"]:
        raise ValueError("The selected prepared annotation archive changed")

    with np.load(path, allow_pickle=False) as arrays:
        xy = arrays["xy"].copy()
        xyz = arrays["xyz"].copy()

    source_hw = tuple(entry["native_rgb_hw"])
    xy = restore_native_xy(xy, tuple(payload["input_hw"]), source_hw)

    if mode != "training-eight":
        validation = [row for row in payload["samples"] if row["split"] == "validation"]
        index = next(i for i, row in enumerate(validation) if row["id"] == entry["id"])
        xy, source_hw = native_protocol_xy(xy, source_hw, index)

    turn = origin(xy)
    return np.rot90(xy, turn).copy(), np.rot90(xyz, turn).copy(), source_hw


def run_control(
    manifest,
    output,
    *,
    mode="training-eight",
    seed=25711,
    device="cuda",
    rows=33,
    cols=25,
    iterations=150,
):
    manifest, output = Path(manifest).resolve(), Path(output)

    if output.exists():
        raise FileExistsError("Inspect existing shell-control output before a new run")

    payload = load_rgb_manifest(manifest)
    selected = selected_entries(payload, mode, seed)
    settings = ShellSettings(rows=rows, cols=cols, iterations=iterations)
    arms = arm_settings(settings)
    root = Path(__file__).resolve().parents[1]
    source_names = (
        "geometry/clamped_shell.py",
        "geometry/camera_sheet.py",
        "geometry/grid.py",
        "geometry/resample.py",
        "evaluation/clamped_shell_control.py",
        "evaluation/chart_gauge_audit.py",
        "evaluation/photo_geometry.py",
        "data/rgb_data.py",
    )
    sources = {name: file_hash(root / name) for name in source_names}
    identity = {
        "schema": "oneshotscan-clamped-shell-control-v1",
        "mode": mode,
        "seed": seed,
        "configuration": asdict(settings),
        "arms": {name: asdict(value) for name, value in arms.items()},
        "manifest": str(manifest),
        "manifest_sha256": file_hash(manifest),
        "source_sha256": sources,
        "selected_ids": [entry["id"] for entry in selected],
        "selection_unit": "distinct capture IDs; no geometry-group claim",
        "device_type": str(device).split(":")[0],
        "torch_version": str(torch.__version__),
        "inference_input_contract": "no scanner inference in this diagnostic",
        "annotation_role": "initial 3D state, all boundary clamps, camera fit and scores",
    }
    output.mkdir(parents=True)
    (output / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    pooled_native = {name: [] for name in ("unrelaxed", *arms)}
    pooled_analysis = {name: [] for name in pooled_native}
    records = []
    started = time.monotonic()

    with (output / "records.jsonl").open("x") as journal:
        for entry in selected:
            xy, xyz, source_hw = annotation_state(manifest, payload, entry, mode)
            fitted = fit_camera_annotations(xyz, xy, source_hw)
            camera = fitted["camera"]
            initial = sample_grid(fitted["sheet"], unit_lattice((rows, cols)))
            height = material_height(fitted["sheet"])
            expected = sample_grid(xy, unit_lattice((177, 121)))
            native, analysis, sites, supported = scoring_errors(
                initial, camera, source_hw, expected
            )
            pooled_native["unrelaxed"].append(native)
            pooled_analysis["unrelaxed"].append(analysis)
            record = {
                "id": entry["id"],
                "source_dataset": entry["source_dataset"],
                "split": entry["split"],
                "source_hw": list(source_hw),
                "prepared_sample_sha256": entry["sha256"],
                "camera_fit_annotation_node_source_px": distribution(
                    fitted["errors"].ravel()
                ),
                "unrelaxed_interpolation_source_px": distribution(native),
                "unrelaxed_interpolation_analysis640_px": distribution(analysis),
                "arms": {},
            }
            arrays = {
                "expected_xy": expected,
                "initial_xyz": initial,
                "initial_xy": sites,
                "initial_supported": supported,
                "camera": camera,
                "source_hw": np.array(source_hw),
            }

            for name, configuration in arms.items():
                shell = ClampedShell(height, configuration, device=device)
                relaxed, diagnostics = shell.relax(initial.reshape(-1, 3))
                relaxed = relaxed.reshape(rows, cols, 3)
                native, analysis, sites, supported = scoring_errors(
                    relaxed, camera, source_hw, expected
                )
                pooled_native[name].append(native)
                pooled_analysis[name].append(analysis)
                record["arms"][name] = {
                    "source_px_all_sites": distribution(native),
                    "analysis640_px_all_sites": distribution(analysis),
                    "supported_fraction": float(supported.mean()),
                    "mechanics": diagnostics,
                }
                arrays[f"{name}/xyz"] = relaxed
                arrays[f"{name}/xy"] = sites
                arrays[f"{name}/supported"] = supported
                print(
                    json.dumps(
                        {
                            "id": entry["id"],
                            "arm": name,
                            "source_px": distribution(native),
                            "stationary": diagnostics["stationarity_tolerance_met"],
                            "force_ratio": diagnostics["relative_free_force_l2"],
                        }
                    ),
                    flush=True,
                )

            array_path = output / f"{entry['id']}.npz"
            np.savez_compressed(array_path, **arrays)
            record["arrays"] = {
                "path": array_path.name,
                "sha256": file_hash(array_path),
            }
            journal.write(json.dumps(record, allow_nan=False) + "\n")
            journal.flush()
            records.append(record)

    if sources != {name: file_hash(root / name) for name in source_names}:
        raise AssertionError("Source changed during the shell control")

    summaries = {
        name: {
            "source_px_all_captures_and_sites": distribution(np.concatenate(values)),
            "analysis640_px_all_captures_and_sites": distribution(
                np.concatenate(pooled_analysis[name])
            ),
            "stationary_captures": (
                sum(
                    record["arms"][name]["mechanics"]["stationarity_tolerance_met"]
                    for record in records
                )
                if name != "unrelaxed"
                else None
            ),
        }
        for name, values in pooled_native.items()
    }
    report = {
        "identity": identity,
        "captures": len(records),
        "scope": "annotation-assisted local equilibrium test; no RGB prediction",
        "qualifies_scanner_accuracy": False,
        "global_representation_error_lower_bound_established": False,
        "excluded_mechanisms": [
            "permanent creases",
            "interior contacts",
            "spatial body loads",
        ],
        "target": {
            "frame": "native source-photo pixels, including failures and unsupported points",
            "median_below_px": 1.0,
            "p95_below_px": 2.0,
            "achieved_by_scanner": False,
        },
        "summary": summaries,
        "per_sample": records,
        "resources": {
            "device": (
                torch.cuda.get_device_name()
                if str(device).startswith("cuda")
                else "cpu"
            ),
            "peak_cuda_allocated_bytes": (
                torch.cuda.max_memory_allocated()
                if str(device).startswith("cuda")
                else 0
            ),
            "wall_seconds": time.monotonic() - started,
        },
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("SUMMARY", json.dumps(summaries), flush=True)
    print(
        "REPORT", output / "report.json", file_hash(output / "report.json"), flush=True
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--mode",
        choices=("training-eight", "native-three", "native126"),
        default="training-eight",
    )
    parser.add_argument("--seed", type=int, default=25711)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rows", type=int, default=33)
    parser.add_argument("--cols", type=int, default=25)
    parser.add_argument("--iterations", type=int, default=150)
    run_control(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
