"""Inject known light changes into real WarpDoc RGB with V4 geometry held fixed."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from oneshotscan.data.io import write_json
from oneshotscan.lighting.illumination import linear_to_srgb, srgb_to_linear
from oneshotscan.pipeline.raw_scan import output_size
from research.raw_v4_methods.intrinsic import load_intrinsic, project_field
from research.raw_v4_methods.intrinsic_scenes import _attenuation
from scripts.evaluate_raw_v4_fields import source_photo
from scripts.evaluate_raw_v4_interior import ARCHIVE, archive_rows, read_map
from scripts.evaluate_raw_v4_intrinsic import evaluate_image, summarize
from scripts.evaluate_raw_v4_lighting import comparison
from scripts.evaluate_raw_v4_regional import sha256


PROFILES = ("hard", "gradient", "crease", "mixed")


def inject(photo, kind, case_index, *, return_crease=False):
    """Apply a known optical change without replacing pixels or the camera view."""
    h, w = photo.shape[:2]
    raster = 400
    y, x = np.mgrid[:raster, :raster].astype(np.float32)
    rng = np.random.default_rng(np.random.SeedSequence([169729, case_index]))
    field, _, crease = _attenuation(
        rng,
        2 * x / (raster - 1) - 1,
        2 * y / (raster - 1) - 1,
        kind,
        return_crease=True,
    )
    # Change light across the photo, retaining its real folds and reflectance.
    # Reduce the artificial depth to avoid manufacturing sensor-black pixels.
    field *= 0.68
    transmission = np.exp(-cv2.resize(field, (w, h), interpolation=cv2.INTER_LINEAR))
    photo = linear_to_srgb(srgb_to_linear(photo) * transmission)
    if return_crease:
        return photo, field, crease * 0.68

    return photo, field


def stability(base, relit, region, unchanged, crease=None, *, paper_color=False):
    raw = relit["raw"]
    scores = {
        name: {
            "rgb_mae": float(np.abs(image[region] - base[name][region]).mean()),
            "unshaded_rgb_mae": (
                float(np.abs(image[unchanged] - base[name][unchanged]).mean())
                if unchanged.any()
                else None
            ),
            "crease_rgb_mae": (
                float(np.abs(image[crease] - base[name][crease]).mean())
                if crease is not None and crease.any()
                else None
            ),
            "new_saturation": float(
                ((image[region] >= 254.5 / 255) & (raw[region] < 254.5 / 255)).mean()
            ),
        }
        for name, image in relit.items()
    }
    if paper_color:
        # Exclude near-black camera values identically for every arm. A
        # scalar exposure difference should not count as a chromatic change.
        observed = region & (np.minimum(raw, base["raw"]).min(axis=-1) > 0.08)
        for name, image in relit.items():
            if not observed.any():
                scores[name]["delta_chroma_log_mae"] = None
                continue

            original = np.log(np.maximum(srgb_to_linear(base[name][observed]), 1e-4))
            changed = np.log(np.maximum(srgb_to_linear(image[observed]), 1e-4))
            delta = changed - original
            chroma = delta - delta.mean(axis=-1, keepdims=True)
            scores[name]["delta_chroma_log_mae"] = float(np.abs(chroma).mean())

    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", nargs="+", type=Path, required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--no-refine-envelope", action="store_true")
    parser.add_argument("--refine-crease", action="store_true")
    parser.add_argument("--verify-crease-contrast", action="store_true")
    parser.add_argument("--fuse-anchor", action="store_true")
    parser.add_argument("--fuse-consensus", action="store_true")
    parser.add_argument("--paper-color", action="store_true")
    parser.add_argument("--warpdoc", type=Path, default=Path("data/warpdoc-check-v2"))
    args = parser.parse_args()
    if len(args.weights) != len(args.labels) or len(set(args.labels)) != len(
        args.labels
    ):
        parser.error("Provide one unique label per checkpoint")

    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    models = {
        f"learned-{label}": load_intrinsic(path, args.device)
        for label, path in zip(args.labels, args.weights, strict=True)
    }
    options = {
        "refine": not args.no_refine_envelope,
        "directional": args.refine_crease,
        "verify_contrast": args.verify_crease_contrast,
        "anchored": args.fuse_anchor,
        "consensus": args.fuse_consensus,
        "paper_color": args.paper_color,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    cases = [row for row in archive_rows() if row["dataset"] == "warpdoc"]
    for case_index, row in enumerate(cases):
        case = row["id"]
        photo = source_photo(row, args.warpdoc, None)
        xy, _ = read_map(row, "localized")
        shape = output_size(xy, 760)
        mask = cv2.imread(
            str(ARCHIVE / "warpdoc" / case / "paper-mask.png"), cv2.IMREAD_GRAYSCALE
        )
        if mask is None or mask.shape != photo.shape[:2]:
            raise ValueError(f"Missing or wrong-sized mask: {case}")

        paper = mask >= 128
        base, base_fields, _, support = evaluate_image(
            photo, paper, xy, shape, models, **options
        )
        for kind in PROFILES:
            image, field, crease = inject(photo, kind, case_index, return_crease=True)
            relit, fields, _, relit_support = evaluate_image(
                image, paper, xy, shape, models, **options
            )
            np.testing.assert_array_equal(support, relit_support)
            projected = project_field(field, xy, photo.shape[:2], shape)
            crease_depth = project_field(crease, xy, photo.shape[:2], shape)
            crease_region = support & (crease_depth.mean(axis=-1) >= 0.12)
            unchanged = support & (projected.max(axis=-1) < 0.02)
            records.append(
                {
                    "case": case,
                    "profile": kind,
                    "source_sha256": row["file_sha256"],
                    "scores": stability(
                        base,
                        relit,
                        support,
                        unchanged,
                        crease_region,
                        paper_color=args.paper_color,
                    ),
                    "crease_pixels": int(crease_region.sum()),
                    "light_field": {
                        name: {
                            "delta_log_mae": float(
                                np.abs(
                                    (value - base_fields[name] - projected)[support]
                                ).mean()
                            )
                        }
                        for name, value in fields.items()
                    },
                }
            )

            if kind == "mixed" and case in {"fold-0001", "rotate-0000"}:
                selected = ["raw", "bounded-classical", "relative-rgb-gated", *models]
                if args.refine_crease or args.verify_crease_contrast:
                    selected.extend(f"{name}-directional" for name in models)
                if args.verify_crease_contrast:
                    selected.extend(f"{name}-directional-contrast" for name in models)
                if args.paper_color:
                    selected.extend(
                        ("paper-white-signed", "bounded-classical-paper-neutral")
                    )
                comparison(
                    args.output / f"{case}-{kind}.png",
                    [
                        ("Original photograph", photo),
                        ("Relit photograph", image),
                        *((f"Original: {name}", base[name]) for name in selected),
                        *((f"Relit: {name}", relit[name]) for name in selected),
                    ],
                    width=210,
                )

        print(case, flush=True)

    write_json(
        args.output / "report.json",
        {
            "evaluation": "differential stability, not absolute reflectance",
            "weights": {str(path): sha256(path) for path in args.weights},
            "options": options,
            "macro": summarize(records, "scores"),
            "light_field": summarize(records, "light_field"),
            "profiles": {
                kind: summarize(
                    [row for row in records if row["profile"] == kind], "scores"
                )
                for kind in PROFILES
            },
            "per_case": records,
        },
    )


if __name__ == "__main__":
    main()
