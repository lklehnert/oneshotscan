"""Experimental page-localization rescue; no texture restoration or downloads."""

import argparse
from pathlib import Path

import cv2
import torch

from oneshotscan.data.io import read_rgb
from oneshotscan.pipeline.raw_scan import save_raw_scan
from research.raw_v4_localization.scanner import LocalizedRawScanner


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/models/uvdoc.pkl")
    )
    parser.add_argument(
        "--mask-checkpoint", type=Path, default=Path("artifacts/models/mbd.pkl")
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--render-device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="RGB renderer (independent of the geometry inference device)",
    )
    parser.add_argument("--long-edge", type=int, default=2400)
    parser.add_argument("--aspect-ratio", type=float)
    parser.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing output: {args.output}"
        )

    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    photo = read_rgb(args.image)
    scanner = LocalizedRawScanner(
        args.checkpoint, args.mask_checkpoint, device=args.device
    )
    result = scanner.scan(
        photo,
        long_edge=args.long_edge,
        aspect_ratio=args.aspect_ratio,
        rotate=args.rotate,
        render_device=args.render_device,
    )
    save_raw_scan(args.output, result)
    geometry = result["diagnostics"]["geometry"]
    print(
        f"Experimental localization rescue used: {geometry['localization_rescue_used']}"
    )
    print("valid.png describes photograph bounds, not paper or occlusion accuracy.")


if __name__ == "__main__":
    main()
