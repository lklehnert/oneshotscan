"""Compare curve fitters using the same RGB-predicted connected traces.

Native mapping scores include every capture. This raw-map diagnostic does not
qualify the scanner's complete boundary, aspect and illumination pipeline.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from oneshotscan.aspect.image import (
    load_image_aspect_checkpoint,
    predict_image_aspect,
)
from oneshotscan.boundary.model import load_boundary_checkpoint, predict_boundary
from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.evaluation.photo_geometry import distribution
from oneshotscan.evaluation.straight_cue_audit import (
    file_sha256,
    native_diagnostic_batch,
    native_field_errors,
)
from oneshotscan.geometry.curve_mesh import CurveMeshConfig, fit_curve_mesh
from oneshotscan.geometry.latent_query import sample_latent_field
from oneshotscan.geometry.map_training import coordinate_targets
from oneshotscan.geometry.straight_field import load_straight_field_payload
from oneshotscan.geometry.straightening import (
    StraighteningConfig,
    fit_straight_traces,
    invert_forward_grid,
    trace_tangent_field,
)


METHODS = ("learned_coarse", "smooth_fixed", "mesh_fixed", "mesh_sliding")
EXAMPLES = ("08_00010_1", "08_00018_1", "10_00041_1")
SCORING_HW = (177, 121)


def predicted_traces(model, direction, confidence, condition):
    """Use the maintained detector's tracing frame and confidence threshold."""
    config = model.config
    angle = 0.5 * torch.atan2(direction[:, 1:2], direction[:, :1])
    square_angle = torch.atan2(
        angle.sin() / (config.grid_rows - 1),
        angle.cos() / (config.grid_cols - 1),
    )
    square_direction = torch.cat(
        ((2 * square_angle).cos(), (2 * square_angle).sin()), dim=1
    )
    raster_hw = (config.trace_size,) * 2
    square_direction = F.interpolate(
        square_direction, size=raster_hw, mode="bilinear", align_corners=True
    )
    square_confidence = F.interpolate(
        confidence, size=raster_hw, mode="bilinear", align_corners=True
    )
    support = F.interpolate(condition[:, 3:4], size=raster_hw, mode="nearest")
    return trace_tangent_field(
        square_direction[0].cpu().numpy(),
        square_confidence[0, 0].cpu().numpy(),
        support[0, 0].cpu().numpy() > 0.99,
        minimum_confidence=config.minimum_confidence,
        maximum_traces=config.maximum_traces,
        minimum_length_pixels=0.15 * config.trace_size,
    )


def compose_field(base_field, inverse, output_hw):
    """Sample the learned coarse map at the fitted inverse-warp locations."""
    locations = torch.as_tensor(
        inverse, device=base_field.device, dtype=base_field.dtype
    )
    sampled = sample_latent_field(base_field, locations.reshape(1, -1, 2))
    return sampled.transpose(1, 2).reshape(1, base_field.shape[1], *output_hw)


@torch.no_grad()
def matched_fields(model, image, mask, output_hw=SCORING_HW):
    """Infer once from RGB and a predicted mask; fit every method to those traces."""
    if image.shape[0] != 1 or mask.shape[0] != 1:
        raise ValueError("The curve comparison requires a single capture")

    direction, confidence, condition, base_field = model.predict_structure(image, mask)
    traces = predicted_traces(model, direction, confidence, condition)
    fields = {
        "learned_coarse": F.interpolate(
            base_field, size=output_hw, mode="bilinear", align_corners=True
        )
    }
    diagnostics = {"learned_coarse": {"status": "ok"}}

    for method in METHODS[1:]:
        started = time.monotonic()

        try:
            if method == "smooth_fixed":
                forward, details = fit_straight_traces(
                    traces,
                    StraighteningConfig(
                        grid_hw=(model.config.fitting_size,) * 2,
                        maximum_displacement=model.config.maximum_displacement,
                    ),
                )
                inverse = invert_forward_grid(forward, output_hw)
            else:
                config = CurveMeshConfig(
                    boundary="fixed" if method == "mesh_fixed" else "sliding",
                    maximum_displacement=model.config.maximum_displacement,
                )
                warp, details = fit_curve_mesh(traces, config)
                inverse = warp.inverse_grid(output_hw)
                details["configuration"] = asdict(config)

            if not details["solver_converged"]:
                raise RuntimeError(
                    "Connected-curve least-squares solver did not converge"
                )

            fields[method] = compose_field(base_field, inverse, output_hw)
            diagnostics[method] = {"status": "ok", **details}
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            diagnostics[method] = {"status": "rejected", "reason": str(error)}

        diagnostics[method]["fit_seconds"] = time.monotonic() - started

    return fields, diagnostics, traces


def render_field(image, field, transform, output_hw):
    xy = F.interpolate(
        field[:, :2], size=output_hw, mode="bilinear", align_corners=True
    )
    xy = xy[0].permute(1, 2, 0).cpu().numpy()
    transform = transform[0].cpu().numpy()
    source = xy @ transform[:2, :2].T + transform[:2, 2]
    return cv2.remap(
        image.astype(np.float32),
        source[..., 0].astype(np.float32),
        source[..., 1].astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(1, 1, 1),
    )


def save_example(directory, image, fields, batch, traces, ratio):
    directory.mkdir(parents=True)
    output_hw = (
        (1000, max(2, round(1000 * ratio)))
        if ratio <= 1
        else (max(2, round(1000 / ratio)), 1000)
    )

    def save(name, rgb):
        encoded = np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)

        if not cv2.imwrite(
            str(directory / name), cv2.cvtColor(encoded, cv2.COLOR_RGB2BGR)
        ):
            raise OSError("Could not save the curve comparison example")

    save("input.png", image)

    for method, field in fields.items():
        scan = render_field(image, field, batch["unit_to_photo"], output_hw)
        save(method + ".png", scan)

        if method == "learned_coarse":
            overlay = np.clip(scan * 255 + 0.5, 0, 255).astype(np.uint8)
            scale = np.array([output_hw[1] - 1, output_hw[0] - 1])

            for trace in traces:
                points = np.rint(trace.points * scale).astype(np.int32)
                cv2.polylines(overlay, [points], False, (255, 40, 20), 1, cv2.LINE_AA)

            save("detected-curves.png", overlay.astype(np.float32) / 255)

    payload = [
        {"points_coarse_uv": trace.points.tolist(), "confidence": trace.confidence}
        for trace in traces
    ]
    (directory / "traces.json").write_text(json.dumps(payload, indent=2) + "\n")


@torch.no_grad()
def audit(manifest, native_rgb_root, detector, boundary, aspect, output, device="cpu"):
    started = time.monotonic()
    output = Path(output)

    if output.exists():
        raise FileExistsError("Preserve the previous curve comparison")

    pages = RGBPages(manifest, "validation", seed=73)

    if len(pages) != 126:
        raise ValueError("The matched comparison requires all 126 fixed captures")

    payload = torch.load(detector, map_location="cpu", weights_only=True)

    if payload.get("format") != "oneshotscan-straight-field-map-v1":
        raise ValueError("Expected a trained arbitrary-direction cue detector")

    model, _ = load_straight_field_payload(payload)
    model.to(device).eval()
    boundary_model, _ = load_boundary_checkpoint(boundary)
    aspect_model, _ = load_image_aspect_checkpoint(aspect)
    aspect_model.to(device).eval()
    output.mkdir(parents=True)
    records = []
    pooled = {method: [] for method in METHODS}
    rejections = {method: 0 for method in METHODS}

    for index, entry in enumerate(pages.entries):
        image, mask, annotation_xy, receipt = native_validation_composition(
            pages, index, native_rgb_root, isotropic_augmentation=True
        )
        penalty = float(np.hypot(*image.shape[:2]))
        errors = {
            method: np.full(np.prod(SCORING_HW), penalty, dtype=np.float64)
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
                model.config.input_size,
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            fields, details, traces = matched_fields(
                model, batch["image"], batch["mask"]
            )
            target_xy, _, _ = coordinate_targets(batch, SCORING_HW)
            record["methods"] = details
            record["traces"] = len(traces)
            record["trace_points"] = sum(len(trace.points) for trace in traces)

            for method, field in fields.items():
                errors[method] = native_field_errors(
                    field, target_xy, batch["unit_to_photo"]
                )

            if entry["id"] in EXAMPLES:
                predicted_boundary = predict_boundary(boundary_model, image)
                ratio = predict_image_aspect(aspect_model, image, predicted_boundary)[
                    "width_over_height"
                ]
                save_example(
                    output / "examples" / entry["id"],
                    image,
                    fields,
                    batch,
                    traces,
                    ratio,
                )

        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            record["methods"] = {
                method: {"status": "rejected", "reason": str(error)}
                for method in METHODS
            }

        for method in METHODS:
            observation = record["methods"][method]

            if observation["status"] != "ok":
                errors[method].fill(penalty)
                rejections[method] += 1

            pooled[method].append(errors[method])
            observation["native_source_px"] = distribution(errors[method])

        records.append(record)
        (output / "records.json").write_text(json.dumps(records, indent=2) + "\n")

        if (index + 1) % 25 == 0:
            print(json.dumps({"audited_native_captures": index + 1}), flush=True)

    report = {
        "schema": "oneshotscan-matched-curve-mesh-audit-v1",
        "scope": "raw-map diagnostic using identical RGB-predicted traces",
        "qualifies_end_to_end_target": False,
        "annotation_role": "post-inference mapping scores and label construction only",
        "inference_inputs": "ordinary RGB and RGB-predicted foreground mask",
        "boundary_fit": "before scanner full-page boundary fitting",
        "metric_frame": "original native source-photo pixels",
        "scoring_grid_hw": list(SCORING_HW),
        "rejected_capture_scoring": "source-diagonal penalties retained",
        "trace_association": "same predicted tangent-field traces for every fitter",
        "absolute_geometry_identified_by_straightness": False,
        "captures": len(records),
        "methods": {
            method: {
                "rejected": rejections[method],
                "native_source_px": distribution(np.concatenate(pooled[method])),
            }
            for method in METHODS
        },
        "input_sha256": {
            name: file_sha256(path)
            for name, path in (
                ("manifest", manifest),
                ("detector", detector),
                ("boundary", boundary),
                ("aspect", aspect),
            )
        },
        "records": records,
        "duration_seconds": time.monotonic() - started,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    for name in (
        "manifest",
        "native-rgb-root",
        "detector",
        "boundary",
        "aspect",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)

    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    report = audit(**vars(parser.parse_args()))
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "records"}, indent=2
        )
    )


if __name__ == "__main__":
    main()
