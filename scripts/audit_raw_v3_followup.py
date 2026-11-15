"""Recompute saved scores and replay every rendered scan from original RGB."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.pipeline.raw_scan import check_grid, render_raw, source_digest
from research.raw_v3_learning.predictor import sha256
from scripts.compare_raw_v3_learning import (
    dense_errors,
    distribution,
    load_map,
    reference_grid,
    verify_freeze,
)


def verify_distribution(values, recorded):
    expected = distribution(values)
    if expected["count"] != recorded["count"]:
        raise ValueError("Score observation count changed")

    for key in ("median", "p95", "maximum"):
        actual, saved = expected[key], recorded[key]
        if actual is None:
            if saved is not None:
                raise ValueError("Empty observations must remain undefined")
        elif saved is None or not np.isclose(actual, saved, rtol=0, atol=1e-10):
            raise ValueError(f"Saved score disagrees with arrays: {key}")


def replay_scan(directory, photo, grid, alignment):
    with np.load(directory / "backward-map.npz", allow_pickle=False) as saved:
        output_hw = tuple(int(value) for value in saved["output_hw"])

    diagnostic = json.loads((directory / "diagnostics.json").read_text())
    if (
        diagnostic["source_sha256"] != source_digest(photo)
        or diagnostic["source_hw"] != list(photo.shape[:2])
        or diagnostic["generated_texture"]
        or diagnostic["illumination_correction"]
    ):
        raise ValueError("Rendered scan has inconsistent original-texture provenance")

    image, valid = render_raw(photo, grid, output_hw, alignment=alignment)
    encoded = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
    with Image.open(directory / "scan.png") as saved_image:
        np.testing.assert_array_equal(encoded, np.asarray(saved_image))

    with Image.open(directory / "valid.png") as saved_mask:
        np.testing.assert_array_equal(
            valid.astype(np.uint8) * 255, np.asarray(saved_mask)
        )

    if not np.isclose(
        valid.mean(), diagnostic["photo_bounds_valid_fraction"], rtol=0, atol=1e-12
    ):
        raise ValueError("Recorded support fraction changed")

    return float(valid.mean())


def audit(output, destination):
    receipt = verify_freeze(output)
    report_path = output / "scores" / "report.json"
    report = json.loads(report_path.read_text())
    if report["freeze_sha256"] != sha256(output / "freeze.json"):
        raise ValueError("Score report refers to another inference freeze")

    scores = {(row["dataset"], row["id"]): row for row in report["per_sample"]}
    if set(scores) != {(row["dataset"], row["id"]) for row in receipt["per_sample"]}:
        raise ValueError("Scored and frozen capture identities differ")

    compositions = json.loads(
        Path("docs/data/content-and-cyclic-v1/cyclic-native-report.json").read_text()
    )
    pooled, replays, method_counts = {}, [], {}
    for row in receipt["per_sample"]:
        key = row["dataset"], row["id"]
        saved_scores = scores[key]["methods"]
        if set(saved_scores) != set(row["methods"]):
            raise ValueError("A declared method disappeared during scoring")

        error_path = output / "scores" / f"{row['dataset']}-{row['id']}.npz"
        photo = read_rgb(row["image"])
        target = (
            reference_grid(row, compositions) if row["dataset"] != "warpdoc" else None
        )
        with np.load(error_path, allow_pickle=False) as arrays:
            for name, method in row["methods"].items():
                counts = method_counts.setdefault(
                    name, {"captures": 0, "rejected": 0, "maps": 0}
                )
                counts["captures"] += 1
                counts["rejected"] += int(method["failure"] is not None)
                if method["failure"] is None:
                    grid, alignment = load_map(output, method)
                    check_grid(grid)
                    counts["maps"] += 1
                    directory = (output / method["map_file"]).parent
                    if (directory / "scan.png").exists():
                        support = replay_scan(directory, photo, grid, alignment)
                        replays.append(
                            {
                                "dataset": key[0],
                                "id": key[1],
                                "method": name,
                                "support": support,
                            }
                        )
                else:
                    grid, alignment = None, None

                if target is not None:
                    expected = dense_errors(
                        grid, alignment, target, row["source_hw"], method["failure"]
                    )
                    np.testing.assert_array_equal(expected, arrays[name])
                    values = arrays[name]
                    pooled.setdefault(key[0], {}).setdefault(name, []).append(
                        values.ravel()
                    )
                else:
                    values = arrays[name + "_errors_diagonal"]
                    evaluation = arrays["evaluation_indices"]
                    if len(evaluation) != values.size:
                        raise ValueError("WarpDoc held-out observation count changed")

                    if "framed_baseline_tiles" in arrays:
                        tiles = arrays["framed_baseline_tiles"][evaluation]
                        for tile in range(9):
                            verify_distribution(
                                values[tiles == tile],
                                saved_scores[name]["fixed_spatial_tiles"][str(tile)],
                            )

                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite stored errors")

                verify_distribution(values, saved_scores[name])

    for dataset, methods in pooled.items():
        for name, chunks in methods.items():
            verify_distribution(
                np.concatenate(chunks), report["pooled_dense"][dataset][name]
            )

    result = {
        "complete": True,
        "freeze_sha256": sha256(output / "freeze.json"),
        "scores_sha256": sha256(report_path),
        "auditor_sha256": sha256(__file__),
        "captures": len(receipt["per_sample"]),
        "method_counts": method_counts,
        "exact_original_rgb_and_mask_replays": len(replays),
        "replays": replays,
        "dense_errors_recomputed_without_chart_search": True,
        "per_capture_pooled_and_fold_tile_statistics_reproduced": True,
        "visual_inspection_certified": False,
        "scope": "Consumed regression/development evidence, not independent generalization or visual certification",
    }
    write_json(destination, result)
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "replays"}, indent=2
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    arguments = parser.parse_args()
    audit(arguments.output, arguments.report)
