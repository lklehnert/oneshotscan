"""Test whether source-photo context helps rather than just changing the gain."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from oneshotscan.data.io import write_json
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


def evaluate(row, index, warpdoc, models):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", nargs="+", type=Path, required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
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
    records = []
    for index, row in enumerate(rows):
        records.extend(evaluate(row, index, args.warpdoc, models))
        print(row["id"], flush=True)

    write_json(
        args.output / "report.json",
        {
            "evaluation": "source-context response to controlled input changes",
            "weights": {str(path): sha256(path) for path in args.weights},
            "macro": summarize(records, "scores"),
            "profiles": {
                profile: summarize(
                    [row for row in records if row["profile"] == profile], "scores"
                )
                for profile in PROFILES
            },
            "per_case": records,
        },
    )


if __name__ == "__main__":
    main()
