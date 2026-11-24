"""Original photograph to a raw v4 scan and a separate corrected scan."""

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from oneshotscan.data.io import read_rgb, write_json, write_rgb
from oneshotscan.pipeline.raw_scan import save_raw_scan
from research.raw_v4_followup.light import lighting_variants, projected_paper
from research.raw_v4_localization.scanner import LocalizedRawScanner
from research.raw_v4_methods.chroma import chroma_fields
from research.raw_v4_methods.inference import apply_log_gain
from research.raw_v4_methods.intrinsic import (
    calibrate_relative,
    infer_field,
    load_intrinsic,
    project_field,
    render_field,
    uses_context,
)
from research.raw_v4_methods.relative import relative_variants

EXPERIMENTAL_METHOD = "relative-rgb-gated"
INTRINSIC_METHOD = "intrinsic-experimental"
BOUNDED_METHOD = "bounded-classical"
METHODS = (
    "classical",
    BOUNDED_METHOD,
    "chroma-global",
    "neutral-smoothed-gated",
    EXPERIMENTAL_METHOD,
    INTRINSIC_METHOD,
)


def light_scan(result, source_mask, method):
    raw, valid = result["image"], result["valid"]
    paper = projected_paper(source_mask, result["xy"], valid.shape)
    support = paper & valid
    if method == EXPERIMENTAL_METHOD:
        corrected = relative_variants(raw, valid, paper, methods=(method,))[method]
        return corrected, support

    variants = lighting_variants(raw, valid, paper)
    if method == "chroma-global":
        neutral = variants["neutral-smoothed"]
        field = chroma_fields(raw, neutral.gain, neutral.paper_seed)[method]
        corrected = apply_log_gain(raw, support, field)
    else:
        corrected = variants[method].image

    return corrected, support


def bounded_scan(result, source_mask):
    raw, valid = result["image"], result["valid"]
    paper = projected_paper(source_mask, result["xy"], valid.shape)
    support = paper & valid
    classical = lighting_variants(raw, valid, paper)["classical"]
    field = np.log(np.clip(classical.gain, 1, 4))
    return render_field(raw, support, field), support


def intrinsic_scan(result, photo, source_mask, model, edge, mode):
    raw, valid, xy = result["image"], result["valid"], result["xy"]
    paper = projected_paper(source_mask, xy, valid.shape)
    support = paper & valid

    field = infer_field(
        model, photo, source_mask >= 128, edge, context=uses_context(mode)
    )
    warped_field = project_field(field, xy, photo.shape[:2], valid.shape)
    return render_field(raw, support, calibrate_relative(warped_field)), support


def save_illumination(output, field, support):
    transmission = np.exp(-field.requested_log_gain)
    np.savez_compressed(
        output / "illumination.npz",
        support=support,
        requested_transmission=transmission,
        applied_transmission=1 / field.applied_gain,
    )

    # Show relative attenuation directly, with unavailable pixels in magenta.
    preview = transmission.copy()
    preview[~support] = (1, 0, 1)
    write_rgb(output / "illumination.png", preview)


def run(args):
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)

    intrinsic = args.light == INTRINSIC_METHOD
    if intrinsic != (args.light_weights is not None):
        raise ValueError(f"--light-weights is required only with {INTRINSIC_METHOD}")

    exports_field = intrinsic or args.light == BOUNDED_METHOD
    field_metadata = {}
    if exports_field:
        field_metadata = {
            "illumination_schema": 1,
            "illumination_units": "dimensionless linear RGB relative transmission",
            "illumination_validity": "only where illumination.npz support is true",
            "context": False,
        }

    if intrinsic:
        model, edge, mode = load_intrinsic(args.light_weights, args.device)
        field_metadata.update(
            {
                "context": uses_context(mode),
                "lighting_analysis_edge": edge,
                "light_weights_sha256": hashlib.sha256(
                    args.light_weights.read_bytes()
                ).hexdigest(),
            }
        )
    elif exports_field:
        field_metadata["exposure_assumption"] = "approximately white paper"

    scanner = LocalizedRawScanner(
        args.checkpoint, args.mask_checkpoint, device=args.device
    )
    predict_foreground = scanner.predictor.foreground.predict
    masks = []

    def capture_mask(photo):
        mask = predict_foreground(photo)
        masks.append(mask)
        return mask

    scanner.predictor.foreground = SimpleNamespace(predict=capture_mask)
    photo = read_rgb(args.image)
    result = scanner.scan(photo, long_edge=args.long_edge, rotate=args.rotate)
    (mask,) = masks
    source_mask = np.rot90(mask, -(args.rotate // 90))

    if intrinsic:
        field, support = intrinsic_scan(result, photo, source_mask, model, edge, mode)
        corrected = field.corrected
    elif args.light == BOUNDED_METHOD:
        field, support = bounded_scan(result, source_mask)
        corrected = field.corrected
    else:
        corrected, support = light_scan(result, source_mask, args.light)

    np.testing.assert_array_equal(corrected[~support], result["image"][~support])

    save_raw_scan(args.output, result)
    write_rgb(args.output / "corrected.png", corrected)
    if exports_field:
        save_illumination(args.output, field, support)

    write_json(
        args.output / "pipeline.json",
        {
            "geometry": "v4-localized",
            "light": args.light,
            "generated_rgb": False,
            "changed_fraction": float(
                np.any(corrected != result["image"], axis=-1).mean()
            ),
            "lighting_support_fraction": float(support.mean()),
            **field_metadata,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--light",
        choices=METHODS,
        required=True,
        help="lighting correction method",
    )
    parser.add_argument("--light-weights", type=Path, help="intrinsic model checkpoint")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rotate", choices=(0, 90, 180, 270), type=int, default=0)
    parser.add_argument("--long-edge", type=int, default=2400)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/models/uvdoc.pkl")
    )
    parser.add_argument(
        "--mask-checkpoint", type=Path, default=Path("artifacts/models/mbd.pkl")
    )
    args = parser.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    run(args)


if __name__ == "__main__":
    main()
