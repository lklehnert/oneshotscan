"""Calibrated projected-grid diagnostics, with explicit reconstruction rejections."""

from pathlib import Path

import numpy as np

from oneshotscan.geometry.camera import Camera, triangulate
from oneshotscan.data.io import load_sample, read_manifest, write_json
from oneshotscan.geometry.grid import Observation, verify_anchors
from oneshotscan.pipeline.restoration import restore_projected, save_restoration


def projected_benchmark(
    manifest_path: str | Path,
    output_directory: str | Path,
    *,
    checkpoint_path: str | Path | None = None,
    split: str = "test",
    output_width: int = 256,
) -> dict:
    if split not in {"validation", "test"} or output_width < 2:
        raise ValueError("Invalid projected benchmark split or resolution")

    entries = [
        entry for entry in read_manifest(manifest_path) if entry["split"] == split
    ]

    if not entries:
        raise ValueError("Projected benchmark split is empty")

    model = None

    if checkpoint_path is not None:
        from oneshotscan.markers.model import load_checkpoint
        from oneshotscan.markers.train import validate_checkpoint_split

        model, metadata = load_checkpoint(checkpoint_path)
        validate_checkpoint_split(metadata, entries, split)

        if metadata.get("mode") != "projected":
            raise ValueError(
                "Projected benchmark needs projector-index detector weights"
            )

    root = Path(manifest_path).parent
    output_directory = Path(output_directory)
    records = []

    for entry in entries:
        sample = load_sample(root / entry["path"])

        if (
            sample.metadata.get("source_dataset") != "synthetic-strip"
            or sample.metadata.get("mode") != "projected"
            or sample.metadata["geometry_id"] != entry["geometry_id"]
        ):
            raise ValueError(
                "Projected diagnostics require matching synthetic provenance"
            )

        if model is not None and sample.spec != model.config.spec:
            raise ValueError("Projected detector and sample grid shapes differ")

        camera = Camera.from_dict(sample.metadata["camera"])
        projector = Camera.from_dict(sample.metadata["projector"])
        projector_xy = np.asarray(sample.metadata["projector_xy"])
        candidates = [
            ("oracle_marker_coordinates", sample.xy, sample.visible.astype(float))
        ]

        if model is not None:
            from oneshotscan.markers.model import predict

            prediction = predict(model, sample.image)
            candidates.append(
                (
                    "learned_with_oracle_corner_anchors",
                    prediction["xy"],
                    prediction["confidence"],
                )
            )

        for track, xy, confidence in candidates:
            record = {
                "id": entry["id"],
                "track": track,
                "accepted_occluded_coordinate_guesses": int(
                    ((confidence >= 0.5) & ~sample.visible).sum()
                ),
            }
            diagnostic_xyz = triangulate(camera, projector, xy, projector_xy)
            comparable = diagnostic_xyz.valid & sample.visible

            if comparable.any():
                errors_mm = (
                    np.linalg.norm(
                        diagnostic_xyz.xyz[comparable] - sample.node_xyz[comparable],
                        axis=-1,
                    )
                    * 1000.0
                )
                record["diagnostic_visible_3d_rmse_mm"] = float(
                    np.sqrt(np.mean(errors_mm**2))
                )
                record["diagnostic_visible_3d_p95_mm"] = float(
                    np.quantile(errors_mm, 0.95)
                )
                record["diagnostic_visible_3d_nodes"] = int(comparable.sum())

            try:
                accepted_confidence = confidence.copy()
                accepted_confidence[accepted_confidence < 0.5] = 0.0
                observation = Observation(
                    sample.spec,
                    xy,
                    accepted_confidence,
                    index_verified=track == "oracle_marker_coordinates",
                )

                if not observation.index_verified:
                    corners = np.array(
                        [
                            0,
                            sample.spec.cols - 1,
                            sample.spec.count - 1,
                            sample.spec.count - sample.spec.cols,
                        ]
                    )
                    anchors = corners[sample.visible[corners]]
                    observation = verify_anchors(
                        observation, anchors, sample.xy[anchors]
                    )

                restored = restore_projected(
                    sample.source_rgb,
                    observation,
                    camera,
                    projector,
                    projector_xy,
                    output_width,
                )
                record["status"] = "ok"
                record["reconstruction"] = restored.diagnostics
                successful_so_far = sum(
                    previous["track"] == track and previous["status"] == "ok"
                    for previous in records
                )

                if successful_so_far < 2:
                    save_restoration(
                        output_directory / "examples" / track / entry["id"], restored
                    )
            except ValueError as error:
                record["status"] = "rejected"
                record["reason"] = str(error)

            records.append(record)

    summary = {}

    for track in sorted({record["track"] for record in records}):
        selected = [record for record in records if record["track"] == track]
        successful = [record for record in selected if record["status"] == "ok"]
        errors = [
            record["diagnostic_visible_3d_p95_mm"]
            for record in selected
            if "diagnostic_visible_3d_p95_mm" in record
        ]
        summary[track] = {
            "samples": len(selected),
            "successful": len(successful),
            "rejected": len(selected) - len(successful),
            "mean_sample_diagnostic_visible_3d_p95_mm": (
                float(np.mean(errors)) if errors else None
            ),
            "accepted_occluded_coordinate_guesses": sum(
                record["accepted_occluded_coordinate_guesses"] for record in selected
            ),
        }

    report = {
        "split": split,
        "calibration_units": "meters in synthetic-strip data",
        "coverage": "illuminated patch only",
        "diagnostic_3d_scope": (
            "raw index correspondences before anchor/flattening gates; "
            "not accepted reconstruction accuracy"
        ),
        "learned_anchor_evidence": "privileged ground-truth corner identification",
        "summary": summary,
        "per_sample": records,
    }
    write_json(output_directory / "projected-report.json", report)
    return report
