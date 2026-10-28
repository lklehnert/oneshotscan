"""Annotation-assisted diagnosis of straight-content fitting limits.

Ideal direction labels are available only in this audit. Its outputs cannot
qualify the ordinary-photo scanner, regardless of the resulting errors.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from oneshotscan.data.foreground import foreground_supervision
from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.evaluation.photo_geometry import distribution
from oneshotscan.geometry.camera import Camera
from oneshotscan.geometry.dense_map import load_dense_checkpoint
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.geometry.line_field import LineFieldConfig, LineFieldMap
from oneshotscan.geometry.map_training import coordinate_targets
from oneshotscan.geometry.render import Mesh, rasterize
from oneshotscan.geometry.straight_field import (
    StraightFieldConfig,
    StraightFieldMap,
)
from oneshotscan.boundary.model import (
    load_boundary_checkpoint,
    predict_boundary,
)


METHODS = ("learned_coarse", "ideal_horizontal_cues", "ideal_unoriented_cues")


def native_field_errors(field, target_xy, unit_to_photo):
    """Measure mapping error using the actual crop-to-native-photo transform."""
    if field.ndim != 4 or target_xy.ndim != 4:
        raise ValueError("Mapping fields must have batch/channel/height/width axes")

    if field.shape[0] != 1 or target_xy.shape[:2] != (1, 2):
        raise ValueError("Native diagnostic scoring requires one XY target field")

    if field.shape[1] < 2 or unit_to_photo.shape != (1, 3, 3):
        raise ValueError("Mapping fields need XY channels and a 3x3 photo transform")

    if not torch.allclose(unit_to_photo[0, 2], unit_to_photo.new_tensor([0, 0, 1])):
        raise ValueError("Source error conversion requires an affine crop transform")

    xy = F.interpolate(
        field[:, :2],
        size=target_xy.shape[-2:],
        mode="bilinear",
        align_corners=True,
    )
    delta = xy[0] - target_xy[0]
    source_delta = torch.einsum("ij,jhw->ihw", unit_to_photo[0, :2, :2], delta)
    errors = source_delta.norm(dim=0)

    if not torch.isfinite(errors).all():
        raise ValueError("Native diagnostic mapping contains nonfinite errors")

    return errors.detach().cpu().double().numpy().reshape(-1)


@torch.no_grad()
def ideal_cue_fields(horizontal_model, unoriented_model, batch):
    """Substitute annotation-derived cues only after RGB coarse prediction."""
    condition, coarse_field = horizontal_model.coarse_condition(
        batch["image"], batch["mask"]
    )
    fields = {"learned_coarse": coarse_field}
    diagnostics = {}

    for method, model in (
        ("ideal_horizontal_cues", horizontal_model),
        ("ideal_unoriented_cues", unoriented_model),
    ):
        try:
            direction, confidence, valid = model.line_supervision(batch, condition)
            confidence = confidence * valid
            diagnostics[method] = {
                "valid_fraction": float(valid.mean()),
                "mean_confidence": float(confidence.mean()),
            }

            if method == "ideal_horizontal_cues":
                fields[method] = model.field_from_lines(
                    direction * valid, confidence, coarse_field
                )
            else:
                fields[method] = model.field_from_structure(
                    direction, confidence, condition, coarse_field
                )

        except (ValueError, RuntimeError) as error:
            diagnostics[method] = {"rejected": True, "reason": str(error)}

    return fields, diagnostics


def native_diagnostic_batch(image, mask, annotation_xy, xyz, boundary, input_size):
    """Build training-only labels after ordinary RGB foreground isolation."""
    predicted_boundary = predict_boundary(boundary, image)
    spec = GridSpec(*annotation_xy.shape[:2])
    vertices = np.column_stack((annotation_xy.reshape(-1, 2), np.ones(spec.count)))
    mesh = Mesh(vertices, spec.uv(), spec.triangles())
    camera = Camera(np.eye(3), np.eye(3), np.zeros(3), image.shape[:2])
    labels = rasterize(mesh, camera)
    support = labels.valid & (mask >= 1 - 1e-6)
    item = foreground_supervision(
        image,
        predicted_boundary,
        labels.uv,
        support,
        annotation_xy,
        xyz,
        input_size=input_size,
    )
    return {key: value[None] for key, value in item.items()}


def file_sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def load_diagnostic_models(coarse, boundary, device="cpu"):
    """Load real scanner assets using their maintained checkpoint interfaces."""
    coarse_model, _ = load_dense_checkpoint(coarse)
    coarse_model = coarse_model.to(device).eval()
    boundary_model, _ = load_boundary_checkpoint(boundary)
    horizontal = (
        LineFieldMap(
            coarse_model,
            LineFieldConfig(input_size=512, base_channels=24),
        )
        .to(device)
        .eval()
    )
    unoriented = (
        StraightFieldMap(
            coarse_model,
            StraightFieldConfig(input_size=512, base_channels=24),
        )
        .to(device)
        .eval()
    )
    return horizontal, unoriented, boundary_model


@torch.no_grad()
def audit(manifest, native_rgb_root, coarse, boundary, output, device="cpu"):
    start = time.monotonic()
    output = Path(output)

    if output.exists():
        raise FileExistsError("Preserve the existing diagnostic output")

    pages = RGBPages(manifest, "validation", seed=73)

    if len(pages) != 126:
        raise ValueError("This diagnostic requires all 126 fixed validation captures")

    horizontal, unoriented, boundary_model = load_diagnostic_models(
        coarse, boundary, device
    )
    output.mkdir(parents=True)
    records = []
    pooled = {method: [] for method in METHODS}
    rejected = {method: 0 for method in METHODS}

    for index, entry in enumerate(pages.entries):
        image, mask, annotation_xy, receipt = native_validation_composition(
            pages, index, native_rgb_root, isotropic_augmentation=True
        )
        grid_hw = (177, 121)
        penalty = float(np.hypot(*image.shape[:2]))
        errors = {
            method: np.full(np.prod(grid_hw), penalty, dtype=np.float64)
            for method in METHODS
        }
        record = {"id": entry["id"], "source_composition": receipt}

        try:
            batch = native_diagnostic_batch(
                image,
                mask,
                annotation_xy,
                pages.samples[index]["xyz"],
                boundary_model,
                512,
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            target_xy, _, _ = coordinate_targets(batch, grid_hw)
            fields, coverage = ideal_cue_fields(horizontal, unoriented, batch)
            record["cue_support"] = coverage
            record["methods"] = {}

            for method in METHODS:
                if method not in fields:
                    record["methods"][method] = {
                        "status": "rejected",
                        "reason": coverage[method]["reason"],
                    }
                    continue

                try:
                    errors[method] = native_field_errors(
                        fields[method], target_xy, batch["unit_to_photo"]
                    )
                    record["methods"][method] = {"status": "ok"}
                except ValueError as error:
                    record["methods"][method] = {
                        "status": "rejected",
                        "reason": str(error),
                    }

        except (ValueError, RuntimeError) as error:
            record["methods"] = {
                method: {"status": "rejected", "reason": str(error)}
                for method in METHODS
            }

        for method in METHODS:
            pooled[method].append(errors[method])
            observation = record["methods"][method]
            observation["native_source_px"] = distribution(errors[method])
            rejected[method] += observation["status"] != "ok"

        records.append(record)

        if (index + 1) % 25 == 0:
            print(json.dumps({"audited_native_captures": index + 1}), flush=True)

    report = {
        "schema": "oneshotscan-straight-cue-limit-audit-v1",
        "scope": "annotation-assisted diagnosis after ordinary RGB coarse prediction",
        "qualifies_end_to_end_target": False,
        "annotation_role": "ideal directions, confidence, support and diagnostic scores",
        "rejected_capture_scoring": "retained with source-diagonal penalties",
        "unsupported_cue_regions": "retain the raw coarse mapping",
        "mapping_qualification": "raw-grid diagnosis; no boundary or topology qualification",
        "scoring_grid_hw": [177, 121],
        "metric_frame": "original native source-photo pixels",
        "boundary_fit": "raw mapping before the scanner's full-page boundary fitting",
        "captures": len(records),
        "methods": {
            method: {
                "rejected": rejected[method],
                "native_source_px": distribution(np.concatenate(pooled[method])),
            }
            for method in METHODS
        },
        "manifest_sha256": file_sha256(manifest),
        "coarse_sha256": file_sha256(coarse),
        "boundary_sha256": file_sha256(boundary),
        "records": records,
        "duration_seconds": time.monotonic() - start,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--native-rgb-root", type=Path, required=True)
    parser.add_argument("--coarse", type=Path, required=True)
    parser.add_argument("--boundary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    arguments = parser.parse_args()
    report = audit(**vars(arguments))
    print(json.dumps({key: value for key, value in report.items() if key != "records"}))


if __name__ == "__main__":
    main()
