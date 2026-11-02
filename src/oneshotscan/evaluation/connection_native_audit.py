"""Post-inference decomposition of RGB mapping-connection errors.

Annotation-supplied arms are diagnostics. None qualifies scanner accuracy.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from oneshotscan.data.io import write_json
from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages, file_hash
from oneshotscan.evaluation.mapping_connection_control import (
    MANIFEST_SHA256,
    SCORE_HW,
    errors_with_support,
)
from oneshotscan.evaluation.photo_geometry import (
    distribution,
    sample_grid,
    unit_lattice,
)
from oneshotscan.geometry.connection_rgb import load_connection_rgb
from oneshotscan.geometry.mapping_connection import (
    connection_targets,
    gauge_indices,
    reconstruct_connection,
)


VARIANTS = (
    "predicted_connection_predicted_anchors",
    "annotation_connection_predicted_anchors",
    "predicted_connection_annotation_anchors",
    "annotation_connection_annotation_anchors",
)


def compare_predictions(coefficients, anchors, reference_xy, source_hw):
    """Replace one predicted component at a time, retaining failed-site penalties."""
    coefficients = np.asarray(coefficients, dtype=float)
    anchors = np.asarray(anchors, dtype=float)
    grid_hw = coefficients.shape[:2]
    extent = np.asarray(source_hw[::-1], dtype=float) - 1
    reference_nodes = sample_grid(reference_xy, unit_lattice(grid_hw)) / extent
    true_coefficients = connection_targets(reference_nodes)
    true_anchors = reference_nodes.reshape(-1, 2)[gauge_indices(grid_hw)]
    expected = sample_grid(reference_xy, unit_lattice(SCORE_HW))
    supplied_variants = (
        (coefficients, anchors),
        (true_coefficients, anchors),
        (coefficients, true_anchors),
        (true_coefficients, true_anchors),
    )
    measured, errors = {}, {}

    for name, supplied in zip(VARIANTS, supplied_variants):
        failure = None
        residual = None

        try:
            reconstruction = reconstruct_connection(*supplied)
            predicted = sample_grid(reconstruction.mapping, unit_lattice(SCORE_HW))
            source, equivalent, supported = errors_with_support(
                predicted * extent, expected, source_hw
            )
            residual = reconstruction.residual_rms
        except ValueError as error:
            source = np.full(SCORE_HW, float(np.hypot(*source_hw)))
            equivalent = np.full(SCORE_HW, float(np.hypot(320, 320)))
            supported = np.zeros(SCORE_HW, dtype=bool)
            failure = str(error)

        measured[name] = {
            "source_px": distribution(source.ravel()),
            "320eq_px": distribution(equivalent.ravel()),
            "supported_fraction": float(supported.mean()),
            "failure": failure,
            "integration_equation_residual_rms": residual,
        }
        errors[name] = {"source_px": source.ravel(), "320eq_px": equivalent.ravel()}

    anchor_errors = np.linalg.norm((anchors - true_anchors) * extent, axis=-1)
    measured["predicted_anchor_source_px"] = distribution(anchor_errors)
    return measured, errors


def audit(manifest, rgb_root, checkpoint, output, *, device="cpu"):
    manifest, checkpoint, output = map(Path, (manifest, checkpoint, output))

    if file_hash(manifest) != MANIFEST_SHA256:
        raise ValueError("The fixed native-frame manifest changed")

    if output.exists() or output.is_symlink():
        raise FileExistsError("The native audit requires a fresh output directory")

    model = load_connection_rgb(checkpoint).to(device).eval()

    if model.config.mode != "connection":
        raise ValueError("The decomposition requires a connection checkpoint")

    pages = RGBPages(manifest, "validation")

    if len(pages.entries) != 126 or len({row["id"] for row in pages.entries}) != 126:
        raise ValueError("The diagnostic must include all 126 fixed captures")

    checkpoint_hash = file_hash(checkpoint)
    torch.set_num_threads(4)
    output.mkdir()
    records, pooled = [], {}
    started = time.monotonic()

    with (output / "records.jsonl").open("x") as journal:
        for index, entry in enumerate(pages.entries):
            photo, _, xy, _ = native_validation_composition(
                pages, index, rgb_root, isotropic_augmentation=True
            )
            overview = cv2.resize(
                photo,
                (model.config.input_edge, model.config.input_edge),
                interpolation=cv2.INTER_AREA,
            )
            image = torch.from_numpy(overview).permute(2, 0, 1)[None].to(device)

            # RGB predictions are complete before annotations enter any arm.
            with torch.inference_mode():
                encoded, anchors, _ = [value[0].cpu().numpy() for value in model(image)]

            with np.errstate(over="ignore", invalid="ignore"):
                coefficients = model.config.coefficient_scale * np.sinh(
                    encoded.astype(float)
                )

            corners = xy[[0, 0, -1, -1], [0, -1, -1, 0]]
            origin = int(np.argmin(corners.sum(axis=-1)))
            reference = np.rot90(xy, origin)
            measured, errors = compare_predictions(
                coefficients, anchors, reference, photo.shape[:2]
            )
            record = {
                "id": entry["id"],
                "source_hw": list(photo.shape[:2]),
                "input_rgb_float_sha256": hashlib.sha256(photo.tobytes()).hexdigest(),
                "variants": measured,
            }
            records.append(record)

            for name, frames in errors.items():
                destination = pooled.setdefault(name, {frame: [] for frame in frames})

                for frame, values in frames.items():
                    destination[frame].append(values)

            journal.write(json.dumps(record) + "\n")
            journal.flush()

            if (index + 1) % 21 == 0:
                print(json.dumps({"audited_captures": index + 1}), flush=True)

    if file_hash(checkpoint) != checkpoint_hash:
        raise ValueError("The checkpoint changed during the diagnostic")

    result = {
        "schema": "oneshotscan-mapping-connection-native-decomposition-v1",
        "scope": "post-inference annotation-assisted component replacements",
        "qualifies_scanner_accuracy": False,
        "raw_map_only": True,
        "final_scanner_orientation_and_resampling_applied": False,
        "scoring_grid_hw": list(SCORE_HW),
        "captures": len(records),
        "manifest_sha256": file_hash(manifest),
        "checkpoint_sha256": checkpoint_hash,
        "configuration": model.describe(),
        "summary": {
            name: {
                frame: distribution(np.concatenate(values))
                for frame, values in frames.items()
            }
            for name, frames in pooled.items()
        },
        "per_sample": records,
        "wall_seconds": time.monotonic() - started,
    }
    write_json(output / "report.json", result)
    print("REPORT", output / "report.json", file_hash(output / "report.json"))
    print("ANNOTATION_ASSISTED_SUMMARY", json.dumps(result["summary"]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--rgb-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    audit(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
