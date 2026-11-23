"""Original photograph to a raw v4 scan and a separate corrected scan."""

import argparse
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
from research.raw_v4_methods.relative import relative_variants

EXPERIMENTAL_METHOD = "relative-rgb-gated"
METHODS = ("classical", "chroma-global", "neutral-smoothed-gated", EXPERIMENTAL_METHOD)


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


def run(args):
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)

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
    result = scanner.scan(
        read_rgb(args.image), long_edge=args.long_edge, rotate=args.rotate
    )
    (mask,) = masks
    corrected, support = light_scan(
        result, np.rot90(mask, -(args.rotate // 90)), args.light
    )
    np.testing.assert_array_equal(corrected[~support], result["image"][~support])

    save_raw_scan(args.output, result)
    write_rgb(args.output / "corrected.png", corrected)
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
        help=f"lighting method ({EXPERIMENTAL_METHOD} is experimental)",
    )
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
