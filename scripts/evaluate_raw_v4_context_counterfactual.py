"""Test whether source-photo context helps rather than just changing the gain."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from oneshotscan.data.io import write_json
from oneshotscan.lighting.illumination import linear_to_srgb, srgb_to_linear
from oneshotscan.pipeline.raw_scan import output_size, render_raw
from research.raw_v4_followup.light import projected_paper
from research.raw_v4_methods.intrinsic import (
    calibrate_relative,
    infer_field,
    load_intrinsic,
    project_field,
    render_field,
    uses_context,
)
from scripts.evaluate_raw_v4_differential import PROFILES, inject
from scripts.evaluate_raw_v4_fields import source_photo
from scripts.evaluate_raw_v4_interior import ARCHIVE, archive_rows, read_map
from scripts.evaluate_raw_v4_intrinsic import summarize
from scripts.evaluate_raw_v4_regional import sha256


MATERIAL_PROFILES = ("neutral-panel", "tinted-ramp", "narrow-rule")


def isolate_intervention(original, relit, paper, *, guard_px=3):
    """Keep the identical relit page and untouched paper-edge collar.

    The collar is relit in both the full and page intervention so the latter
    does not insert a fake shadow discontinuity right on the mask boundary.
    Exterior control changes no pixels on that same expanded paper mask.
    """
    edge = 2 * guard_px + 1
    collar = cv2.dilate(paper.astype(np.uint8), np.ones((edge, edge), np.uint8)) > 0
    on_page = np.where(collar[..., None], relit, original)
    exterior = np.where(collar[..., None], original, relit)
    return on_page, exterior


def fit(model, photo, paper, raw, support, xy, *, context):
    network, edge, _ = model
    field = infer_field(network, photo, paper, edge, context=context)
    gain = calibrate_relative(project_field(field, xy, photo.shape[:2], support.shape))
    return render_field(raw, support, gain)


def change_metrics(base, corrected, goal, support):
    """Separate missed intervention from motion on unchanged paper."""
    field_delta = corrected.requested_log_gain - base.requested_log_gain
    rgb_delta = np.abs(corrected.corrected - base.corrected)
    changed = support & (goal.mean(axis=-1) > 0.15)
    unchanged = support & (goal.max(axis=-1) < 0.015)
    return {
        "rgb_mae": float(rgb_delta[support].mean()),
        "delta_log_mae": float(np.abs(field_delta[support] - goal[support]).mean()),
        "changed_rgb_mae": float(rgb_delta[changed].mean()) if changed.any() else None,
        "unchanged_rgb_mae": (
            float(rgb_delta[unchanged].mean()) if unchanged.any() else None
        ),
    }


def case_inputs(row, warpdoc):
    case = row["id"]
    photo = source_photo(row, warpdoc, None)
    xy, _ = read_map(row, "localized")
    shape = output_size(xy, 760)
    mask = cv2.imread(
        str(ARCHIVE / "warpdoc" / case / "paper-mask.png"), cv2.IMREAD_GRAYSCALE
    )
    if mask is None or mask.shape != photo.shape[:2]:
        raise ValueError(f"Missing or wrong-sized mask: {case}")

    paper = mask >= 128
    raw, valid = render_raw(photo, xy, shape)
    support = valid & projected_paper(mask, xy, shape)
    return photo, paper, raw, support, xy, shape


def evaluate(row, index, warpdoc, models):
    case = row["id"]
    photo, paper, raw, support, xy, shape = case_inputs(row, warpdoc)
    base = {
        (name, context): fit(model, photo, paper, raw, support, xy, context=context)
        for name, model in models.items()
        for context in (False, True)
    }

    records = []
    for profile in PROFILES:
        relit, field = inject(photo, profile, index)
        page, exterior = isolate_intervention(photo, relit, paper)
        relit_raw, _ = render_raw(relit, xy, shape)
        relit_page, _ = render_raw(page, xy, shape)
        raw_exterior, _ = render_raw(exterior, xy, shape)
        goal = project_field(field, xy, photo.shape[:2], shape)
        zero = np.zeros_like(goal)

        # These checks also catch contamination across a bilinear pixel at
        # the paper edge. Use the common support for all four interventions.
        np.testing.assert_array_equal(relit_page[support], relit_raw[support])
        np.testing.assert_array_equal(raw_exterior[support], raw[support])

        scores = {}
        conditions = (
            ("shared", relit, relit_raw, goal, True),
            ("page-only", page, relit_raw, goal, True),
            ("masked", relit, relit_raw, goal, False),
            ("exterior-only", exterior, raw, zero, True),
        )
        for name, model in models.items():
            for condition, source, page_raw, expected, context in conditions:
                result = fit(
                    model, source, paper, page_raw, support, xy, context=context
                )
                key = f"{name}-{condition}"
                scores[key] = change_metrics(
                    base[name, context], result, expected, support
                )

        records.append(
            {
                "case": case,
                "profile": profile,
                "source_sha256": row["file_sha256"],
                "scores": scores,
            }
        )

    return records


def material_edit(photo, paper, profile, index):
    """Change reflectance in the page interior, without modifying the room."""
    rows, cols = np.where(paper)
    if not len(rows):
        raise ValueError("Material interventions need a visible paper region")

    y, x = np.ogrid[: paper.shape[0], : paper.shape[1]]
    u = (x - cols.min()) / max(1, cols.max() - cols.min()) - 0.5
    v = (y - rows.min()) / max(1, rows.max() - rows.min()) - 0.5
    angle = 0.22 * (index % 5 - 2)
    a = np.cos(angle) * u + np.sin(angle) * v
    b = np.cos(angle) * v - np.sin(angle) * u

    if profile == "neutral-panel":
        amount = 0.53 * ((np.abs(a + 0.09) < 0.21) & (np.abs(b) < 0.30))
        tone = (1, 1, 1)
    elif profile == "tinted-ramp":
        mask = (a / 0.34) ** 2 + ((b + 0.03) / 0.29) ** 2 < 1
        amount = mask * np.clip(0.38 + a, 0, 0.72)
        tone = (0.53, 0.92, 1.21)
    elif profile == "narrow-rule":
        amount = 0.60 * np.exp(-0.5 * ((a - 0.07) / 0.008) ** 2)
        amount *= np.abs(b) < 0.28
        tone = (1, 1, 1)
    else:
        raise ValueError(f"Unknown material profile: {profile}")

    collar = max(4, round(0.016 * min(paper.shape)))
    distance = cv2.distanceTransform(paper.astype(np.uint8), cv2.DIST_L2, 3)
    weight = np.clip((distance - collar) / collar, 0, 1)
    depth = np.float32((amount * weight)[..., None] * np.float32(tone))
    affected = depth.max(axis=-1) > 0.001
    edited = photo.copy()
    edited[affected] = linear_to_srgb(
        srgb_to_linear(photo[affected]) * np.exp(-depth[affected])
    )
    return edited, np.where(affected[..., None], depth, 0)


def evaluate_material(row, index, warpdoc, models):
    photo, paper, raw, support, xy, shape = case_inputs(row, warpdoc)
    baseline = {
        (name, context): fit(model, photo, paper, raw, support, xy, context=context)
        for name, model in models.items()
        for context in (False, True)
    }

    records = []
    for profile in MATERIAL_PROFILES:
        edited, depth = material_edit(photo, paper, profile, index)
        np.testing.assert_array_equal(edited[~paper], photo[~paper])
        edited_raw, _ = render_raw(edited, xy, shape)
        projected = project_field(depth, xy, photo.shape[:2], shape)
        changed = support & (projected.max(axis=-1) > 0.04)
        unchanged = support & (projected.max(axis=-1) < 0.001)
        if not changed.any() or not unchanged.any():
            raise ValueError(
                f"Material intervention too small or too large: {row['id']}"
            )

        scores = {}
        for name, model in models.items():
            for context in (True, False):
                result = fit(
                    model, edited, paper, edited_raw, support, xy, context=context
                )
                prior = baseline[name, context].requested_log_gain
                control = render_field(edited_raw, support, prior).corrected
                error = np.abs(result.corrected - control)
                key = f"{name}-{'context' if context else 'masked'}"
                scores[key] = {
                    "rgb_mae": float(error[support].mean()),
                    "delta_log_mae": float(
                        np.abs(
                            result.requested_log_gain[support] - prior[support]
                        ).mean()
                    ),
                    "changed_rgb_mae": float(error[changed].mean()),
                    "unchanged_rgb_mae": float(error[unchanged].mean()),
                }

        records.append(
            {
                "case": row["id"],
                "profile": profile,
                "source_sha256": row["file_sha256"],
                "edited_support_fraction": float(changed.sum() / support.sum()),
                "scores": scores,
            }
        )

    return records


def crossed_metrics(base, material, light, both, support, expected, edited):
    """Compare light response with and without the same print intervention."""
    plain_step = light - base
    printed_step = both - material
    changed = support & (edited.max(axis=-1) > 0.04)
    lit_overlap = changed & (expected.mean(axis=-1) > 0.15)

    def error(field, region):
        return float(np.abs(field[region]).mean()) if region.any() else None

    return {
        "light_log_mae": error(plain_step - expected, support),
        "light_on_print_log_mae": error(printed_step - expected, support),
        "overlap_log_mae": error(printed_step - expected, lit_overlap),
        "material_in_light_log_mae": error(material - base, changed),
        "material_in_shadow_log_mae": error(both - light, lit_overlap),
        "interaction_log_mae": error(printed_step - plain_step, support),
    }


def evaluate_crossed(row, index, warpdoc, models):
    # Four observations of the identical source scene and frozen V4 map:
    # original, print only, light only, and the two interventions together.
    photo, paper, raw, support, xy, shape = case_inputs(row, warpdoc)
    relit, depth = inject(photo, "mixed", index)
    lit_raw, _ = render_raw(relit, xy, shape)
    predicted_depth = project_field(depth, xy, photo.shape[:2], shape)

    def predict(name, source, raster, context):
        result = fit(models[name], source, paper, raster, support, xy, context=context)
        return result.requested_log_gain

    bases = {
        (name, context): (
            predict(name, photo, raw, context),
            predict(name, relit, lit_raw, context),
        )
        for name in models
        for context in (True, False)
    }

    records = []
    for profile in MATERIAL_PROFILES:
        printed, print_depth = material_edit(photo, paper, profile, index)
        crossed, _ = inject(printed, "mixed", index)
        np.testing.assert_array_equal(crossed[~paper], relit[~paper])

        printed_raw, _ = render_raw(printed, xy, shape)
        crossed_raw, _ = render_raw(crossed, xy, shape)
        projected_print = project_field(print_depth, xy, photo.shape[:2], shape)
        scores = {}
        for (name, context), (base, light) in bases.items():
            material = predict(name, printed, printed_raw, context)
            both = predict(name, crossed, crossed_raw, context)
            key = f"{name}-{'context' if context else 'masked'}"
            scores[key] = crossed_metrics(
                base, material, light, both, support, predicted_depth, projected_print
            )

        records.append(
            {
                "case": row["id"],
                "profile": profile,
                "source_sha256": row["file_sha256"],
                "scores": scores,
            }
        )

    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", nargs="+", type=Path, required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    intervention = parser.add_mutually_exclusive_group()
    intervention.add_argument("--material-only", action="store_true")
    intervention.add_argument("--crossed", action="store_true")
    parser.add_argument("--warpdoc", type=Path, default=Path("data/warpdoc-check-v2"))
    args = parser.parse_args()
    if len(args.weights) != len(args.labels) or len(set(args.labels)) != len(
        args.labels
    ):
        parser.error("Provide one unique label per checkpoint")

    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    models = {
        name: load_intrinsic(path, args.device)
        for name, path in zip(args.labels, args.weights, strict=True)
    }
    if not all(uses_context(mode) for _, _, mode in models.values()):
        raise ValueError("Context counterfactuals require context-capable checkpoints")

    args.output.mkdir(parents=True, exist_ok=False)
    rows = [row for row in archive_rows() if row["dataset"] == "warpdoc"]
    if args.crossed:
        assessment, profiles = evaluate_crossed, MATERIAL_PROFILES
        description = (
            "crossed page-material and mixed-light interventions on real photos"
        )
    elif args.material_only:
        assessment, profiles = evaluate_material, MATERIAL_PROFILES
        description = "invariance to page-material edits on real photos"
    else:
        assessment, profiles = evaluate, PROFILES
        description = "source-context response to controlled input changes"

    records = []
    for index, row in enumerate(rows):
        records.extend(assessment(row, index, args.warpdoc, models))
        print(row["id"], flush=True)

    write_json(
        args.output / "report.json",
        {
            "evaluation": description,
            "weights": {str(path): sha256(path) for path in args.weights},
            "macro": summarize(records, "scores"),
            "profiles": {
                profile: summarize(
                    [row for row in records if row["profile"] == profile], "scores"
                )
                for profile in profiles
            },
            "per_case": records,
        },
    )


if __name__ == "__main__":
    main()
