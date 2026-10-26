"""Post-inference full-page regression on cached UVDoc marker predictions."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from oneshotscan.data.io import read_manifest, read_rgb, write_json
from oneshotscan.geometry.interpolation import dense_backward_map
from oneshotscan.geometry.grid import GridSpec, resize_points
from oneshotscan.pipeline.restoration import save_restoration
from oneshotscan.geometry.resample import resample
from oneshotscan.markers.uv_evaluation import _cached_graph
from oneshotscan.markers.uv_pipeline import restore_uv_material


PROJECT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def footprint(xy: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    loop = np.concatenate((xy[0], xy[1:, -1], xy[-1, -2::-1], xy[-2:0:-1, 0]))
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(loop).astype(np.int32)], 1)
    return mask.astype(bool)


def distribution(values: list[np.ndarray]) -> dict:
    nonempty = [value.ravel() for value in values if value.size]
    data = np.concatenate(nonempty) if nonempty else np.empty(0)
    return {
        "count": int(len(data)),
        "median": float(np.median(data)) if len(data) else None,
        "p95": float(np.quantile(data, 0.95)) if len(data) else None,
        "max": float(np.max(data)) if len(data) else None,
    }


def evaluate(
    manifest: Path,
    prediction_paths: dict[str, Path],
    output: Path,
    *,
    split: str = "validation",
    allow_regression: bool = False,
    save_ids: tuple[str, ...] = (),
) -> dict:
    if split not in {"validation", "test"} or (
        split == "test" and not allow_regression
    ):
        raise ValueError(
            "Consumed benchmark evaluation requires explicit regression opt-in"
        )

    if output.exists():
        raise FileExistsError("Full-page reports need a fresh directory")

    entries = [entry for entry in read_manifest(manifest) if entry["split"] == split]

    if not entries or set(prediction_paths) - {"float", "int8"}:
        raise ValueError("Expected UVDoc predictions labeled float and/or int8")

    if any(
        entry["source_dataset"] not in {"uvdoc-raw", "uvdoc-benchmark"}
        for entry in entries
    ):
        raise ValueError("This full-page regression is restricted to UVDoc")

    root = manifest.parent
    output.mkdir(parents=True)
    records = []
    errors = {runtime: [] for runtime in prediction_paths}
    edge_errors = {runtime: [] for runtime in prediction_paths}
    drifts = []
    valid_changes = []
    all_reference = {runtime: 0 for runtime in prediction_paths}
    correct_reference = {runtime: 0 for runtime in prediction_paths}
    output_hw = (881, 601)
    source_paths = [
        PROJECT / "src/oneshotscan/markers/page_extent.py",
        PROJECT / "src/oneshotscan/markers/uv_pipeline.py",
        PROJECT / "src/oneshotscan/geometry/resample.py",
        PROJECT / "src/oneshotscan/geometry/interpolation.py",
        PROJECT / "src/oneshotscan/pipeline/restoration.py",
        Path(__file__).resolve(),
    ]
    provenance = {
        "schema": "flatscan-full-page-regression-v1",
        "scope": "complete observed page; cached unchanged CNN and graph predictions",
        "evaluation_role": (
            "development validation"
            if split == "validation"
            else "post-fix regression on an already consumed benchmark; not an unseen test"
        ),
        "manifest_sha256": sha256(manifest),
        "prediction_directories": {
            key: str(path) for key, path in prediction_paths.items()
        },
        "source_sha256": {
            path.relative_to(PROJECT).as_posix(): sha256(path) for path in source_paths
        },
        "output_hw": list(output_hw),
        "annotation_use": "scoring only, loaded after all runtime restorations",
        "training_or_model_changes": False,
        "boundary_input": "native marker RGB pixels; no ground-truth contour or corners",
    }
    write_json(output / "protocol.json", provenance)

    for number, entry in enumerate(entries):
        identifier = entry["id"]
        marker_path = root / "native/samples/uv" / (identifier + ".png")
        source_path = root / "native/samples/rgb" / (identifier + ".png")
        marker = read_rgb(marker_path)
        source = read_rgb(source_path)
        rows, columns = np.arange(4, 85, 10), np.arange(3, 58, 9)
        restorations = {}
        current = {}

        for runtime, predictions in prediction_paths.items():
            prediction_file = predictions / (identifier + ".npz")

            with np.load(prediction_file, allow_pickle=False) as arrays:
                graph = _cached_graph(arrays, source.shape[:2])

            record = {
                "id": identifier,
                "runtime": runtime,
                "source_rgb_sha256": sha256(source_path),
                "marker_rgb_sha256": sha256(marker_path),
                "prediction_sha256": sha256(prediction_file),
            }

            try:
                restored = restore_uv_material(
                    source,
                    graph,
                    rows,
                    columns,
                    output_hw,
                    marker_hw=source.shape[:2],
                    marker_image=marker,
                )
                restorations[runtime] = restored
                grid = restored.fitted_xy.reshape(89, 61, 2)
                legacy = restore_uv_material(
                    source,
                    graph,
                    rows,
                    columns,
                    (801, 541),
                    marker_hw=source.shape[:2],
                    extent="interior",
                )
                fixed = grid[4:85, 3:58].reshape(-1, 2)
                node_equal = np.array_equal(fixed, legacy.fitted_xy)
                interior_map = restored.backward.xy[40:841, 30:571]
                map_equal = np.array_equal(interior_map, legacy.backward.xy)
                direct = resample(source, restored.backward)
                pixel_equal = np.array_equal(direct.image, restored.result.image)
                # Changing camera background must not change any accepted scan pixel.
                changed_background = source.copy()
                changed_background[~restored.backward.source_mask] = [1, 0, 1]
                alternate = resample(changed_background, restored.backward)
                background_invariant = np.array_equal(direct.image, alternate.image)
                interior_mask_equal = np.array_equal(
                    restored.result.valid[40:841, 30:571], legacy.result.valid
                )
                interior_image_equal = np.array_equal(
                    restored.result.image[40:841, 30:571], legacy.result.image
                )

                if not all(
                    (
                        node_equal,
                        map_equal,
                        pixel_equal,
                        background_invariant,
                        interior_mask_equal,
                        interior_image_equal,
                    )
                ):
                    raise AssertionError(
                        "Interior geometry or original-pixel provenance changed"
                    )

                record.update(
                    status="ok",
                    valid_fraction=float(restored.result.valid.mean()),
                    diagnostics=restored.diagnostics,
                    interior_fitted_nodes_byte_exact=node_equal,
                    interior_map_byte_exact=map_equal,
                    interior_valid_mask_byte_exact=interior_mask_equal,
                    interior_image_byte_exact=interior_image_equal,
                    independent_resampling_byte_exact=pixel_equal,
                    background_substitution_byte_exact=background_invariant,
                )

                if identifier in save_ids:
                    directory = output / "examples" / identifier / runtime
                    save_restoration(directory, restored)
                    write_json(directory / "input-provenance.json", record)

            except ValueError as error:
                record.update(status="rejected", reason=str(error))

            current[runtime] = record

        # These labels enter only the scoring stage, never page estimation.
        annotation_file = root / "dense_annotations" / (identifier + ".npz")

        with np.load(annotation_file, allow_pickle=False) as annotation:
            truth = resize_points(annotation["xy"], (512, 512), source.shape[:2])

        reference = dense_backward_map(
            GridSpec(89, 61), truth.reshape(-1, 2), output_hw
        )
        row, column = np.meshgrid(
            np.linspace(0, 88, output_hw[0]),
            np.linspace(0, 60, output_hw[1]),
            indexing="ij",
        )
        margin = (row < 4) | (row > 84) | (column < 3) | (column > 57)
        truth_footprint = footprint(reference.xy, source.shape[:2])

        for runtime, record in current.items():
            all_reference[runtime] += int(reference.valid.sum())

            if record["status"] == "ok":
                restored = restorations[runtime]
                valid = reference.valid & restored.result.valid
                error = np.linalg.norm(restored.backward.xy - reference.xy, axis=-1)
                errors[runtime].append(error[valid].astype(np.float32))
                edge_errors[runtime].append(error[valid & margin].astype(np.float32))
                correct_reference[runtime] += int((valid & (error <= 1)).sum())
                observed = footprint(restored.backward.xy, source.shape[:2])
                missed = truth_footprint & ~observed
                record.update(
                    map_error_native_px=distribution([error[valid]]),
                    margin_map_error_native_px=distribution([error[valid & margin]]),
                    annotation_footprint_coverage=float(
                        1 - missed.sum() / truth_footprint.sum()
                    ),
                )

            records.append(record)

        if {"float", "int8"} <= restorations.keys():
            first, second = restorations["float"], restorations["int8"]
            common = first.result.valid & second.result.valid
            drift = np.linalg.norm(first.backward.xy - second.backward.xy, axis=-1)
            drifts.append(drift[common].astype(np.float32))
            valid_changes.append(
                float(np.mean(first.result.valid != second.result.valid))
            )

        write_json(output / "records.json", records)
        print(
            json.dumps(
                {
                    "completed": number + 1,
                    "id": identifier,
                    "status": {key: value["status"] for key, value in current.items()},
                }
            ),
            flush=True,
        )

    summary = {}

    for runtime in prediction_paths:
        selected = [record for record in records if record["runtime"] == runtime]
        successful = [record for record in selected if record["status"] == "ok"]
        summary[runtime] = {
            "captures": len(selected),
            "accepted": len(successful),
            "rejected": len(selected) - len(successful),
            "pooled_map_error_native_px": distribution(errors[runtime]),
            "pooled_margin_map_error_native_px": distribution(edge_errors[runtime]),
            "all_reference_map_recall_1_native_px": (
                correct_reference[runtime] / all_reference[runtime]
                if all_reference[runtime]
                else None
            ),
            "minimum_annotation_footprint_coverage": min(
                (record["annotation_footprint_coverage"] for record in successful),
                default=None,
            ),
            "minimum_observed_paper_footprint_coverage": min(
                (
                    record["diagnostics"]["observed_paper_footprint_coverage"]
                    for record in successful
                ),
                default=None,
            ),
            "all_successful_interiors_and_source_pixels_byte_exact": all(
                record["interior_map_byte_exact"]
                and record["independent_resampling_byte_exact"]
                and record["background_substitution_byte_exact"]
                for record in successful
            ),
        }

    report = {
        **provenance,
        "summary": summary,
        "paired_map_drift_native_px": distribution(drifts),
        "paired_valid_mask_change_mean": (
            float(np.mean(valid_changes)) if valid_changes else None
        ),
        "per_capture": records,
    }
    write_json(output / "report.json", report)
    print(
        json.dumps(
            {
                "summary": summary,
                "paired_map_drift_native_px": report["paired_map_drift_native_px"],
            },
            indent=2,
        )
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions-int8", type=Path, required=True)
    parser.add_argument("--predictions-float", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--allow-regression", action="store_true")
    parser.add_argument("--save-id", action="append", default=[])
    arguments = parser.parse_args()
    predictions = {"int8": arguments.predictions_int8}

    if arguments.predictions_float:
        predictions["float"] = arguments.predictions_float

    evaluate(
        arguments.manifest,
        predictions,
        arguments.output,
        split=arguments.split,
        allow_regression=arguments.allow_regression,
        save_ids=tuple(arguments.save_id),
    )


if __name__ == "__main__":
    main()
