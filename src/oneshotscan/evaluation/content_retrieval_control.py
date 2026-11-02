"""Training-page positive controls for fixed-feature content retrieval.

These controls query the library with original cached training photographs.
Annotations are used only after retrieval to score a predicted map. Every chosen
capture remains in the report, including failures. This is a diagnostic.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from oneshotscan.data.io import write_json
from oneshotscan.data.joint_potential_data import load_cache, stream_hash
from oneshotscan.data.rgb_data import load_rgb_manifest
from oneshotscan.evaluation.content_library import (
    MANIFEST_SHA256,
    validate_training_rows,
)
from oneshotscan.evaluation.photo_geometry import sample_grid, unit_lattice
from oneshotscan.geometry.content_retrieval import TrainingContentLibrary


def summarize(errors):
    return {
        "median": float(np.median(errors)),
        "p95": float(np.quantile(errors, 0.95)),
        "maximum": float(np.max(errors)),
    }


def choose_templates(templates, *, per_source=3, minimum_features=150):
    """Fix selection from training metadata before any RGB query is evaluated."""
    if (
        type(per_source) is not int
        or not 1 <= per_source <= 8
        or type(minimum_features) is not int
        or not 24 <= minimum_features <= 256
    ):
        raise ValueError("Positive controls require bounded counts and feature gates")

    selected = []

    for source in ("doc3d", "uvdoc-raw"):
        candidates = [
            row
            for row in templates
            if row["source_dataset"] == source
            and row["descriptors"] >= minimum_features
        ]

        if len(candidates) < per_source:
            raise ValueError(
                "A source has too few feature-supported training templates"
            )

        selected.extend(candidates[:per_source])

    return selected


def evaluate(library, cache, manifest, output, *, per_source=3, minimum_features=150):
    output = Path(output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Positive controls require a fresh output directory")

    if stream_hash(manifest) != MANIFEST_SHA256:
        raise ValueError("The provenance-checked native-frame manifest changed")

    payload = load_rgb_manifest(manifest)
    cache_report, arrays = load_cache(cache)
    validate_training_rows(cache_report, payload, stream_hash(manifest))
    retrieval = TrainingContentLibrary(library)

    if (
        retrieval.report["cache_report_sha256"]
        != stream_hash(Path(cache) / "report.json")
        or retrieval.report["manifest_sha256"] != stream_hash(manifest)
        or {row["id"] for row in retrieval.templates}
        != set(cache_report["identity"]["training_ids"])
    ):
        raise ValueError("The library and query training cache differ")

    selected = choose_templates(
        retrieval.templates,
        per_source=per_source,
        minimum_features=minimum_features,
    )
    configuration = cache_report["identity"]["configuration"]

    for template in selected:
        row = template["cache_row"]
        record = cache_report["records"][row]

        if record["id"] != template["id"] or record["view"] != 0:
            raise ValueError(
                "A positive-control query is not its declared training view"
            )

    output.mkdir()
    identity = {
        "library_sha256": stream_hash(Path(library) / "library.json"),
        "cache_report_sha256": stream_hash(Path(cache) / "report.json"),
        "manifest_sha256": stream_hash(manifest),
        "selection": "first training templates per source with the fixed feature threshold",
        "per_source": per_source,
        "minimum_features": minimum_features,
        "selected_ids": [row["id"] for row in selected],
        "queries": "original first-view cached training RGB; no supplied query template or ID",
        "geometry_annotations": "post-inference scoring only",
    }
    write_json(output / "identity.json", identity)
    queries = unit_lattice((177, 121))
    pooled, records = [], []
    started = time.monotonic()

    with (output / "records.jsonl").open("x") as journal:
        for template in selected:
            row = template["cache_row"]
            photo = np.asarray(arrays["images"][row]).transpose(1, 2, 0)
            source_extent = np.asarray(photo.shape[1::-1]) - 1
            penalty = float(np.linalg.norm(np.asarray(photo.shape[1::-1])))
            record = {
                "id": template["id"],
                "source_dataset": template["source_dataset"],
            }

            try:
                registration = retrieval.register(photo)
            except ValueError as error:
                errors = np.full(queries.shape[:2], penalty)
                record.update({"status": "rejected", "reason": str(error)})
            else:
                # Ground truth is first accessed after the RGB-only prediction.
                field = arrays["targets"][row].reshape(*configuration["grid_hw"], 2)
                analysis_edge = configuration["analysis_edge"]
                native_scale = np.asarray(photo.shape[1::-1]) / analysis_edge
                target = (
                    sample_grid(field, queries) * (analysis_edge - 1) + 0.5
                ) * native_scale - 0.5
                alternatives = [
                    sample_grid(np.rot90(registration.mapping, turns), queries)
                    for turns in range(4)
                ]
                turns = int(
                    np.argmin(
                        [
                            np.linalg.norm(value - target, axis=-1).mean()
                            for value in alternatives
                        ]
                    )
                )
                prediction = alternatives[turns]
                supported = (
                    np.isfinite(prediction).all(axis=-1)
                    & (prediction >= 0).all(axis=-1)
                    & (prediction <= source_extent).all(axis=-1)
                )
                errors = np.where(
                    supported, np.linalg.norm(prediction - target, axis=-1), penalty
                )
                record.update(
                    {
                        "status": "accepted",
                        "retrieved_training_id": registration.template_id,
                        "same_capture_id": registration.template_id == template["id"],
                        "inliers": len(registration.inlier_source_xy),
                        "material_hull_area": registration.material_hull_area,
                        "post_prediction_annotation_gauge_turns": turns,
                        "supported_scoring_sites": int(supported.sum()),
                    }
                )

            record["cached_photo_mapping_px"] = summarize(errors)
            pooled.extend(errors.ravel())
            records.append(record)
            journal.write(json.dumps(record) + "\n")
            journal.flush()

    counts = Counter(row["status"] for row in records)
    report = {
        "schema": "oneshotscan-content-retrieval-training-control-v1",
        "complete": True,
        "qualifies_scanner_accuracy": False,
        "identity": identity,
        "captures": len(records),
        "accepted": counts["accepted"],
        "rejected": counts["rejected"],
        "cached_photo_mapping_px_including_failures": summarize(pooled),
        "score_frame": "cached training photograph pixels; not native development photographs",
        "per_sample": records,
        "wall_seconds": time.monotonic() - started,
        "source_sha256": stream_hash(Path(__file__)),
    }
    write_json(output / "report.json", report)
    print(
        "REPORT",
        output / "report.json",
        stream_hash(output / "report.json"),
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--per-source", type=int, default=3)
    parser.add_argument("--minimum-features", type=int, default=150)
    evaluate(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
