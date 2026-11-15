"""Verify a saved scan against its original RGB, without model weights/network."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from oneshotscan.data.io import read_rgb
from oneshotscan.pipeline.raw_scan import render_raw, source_digest


def verify(source, directory, *, photo=None):
    source, directory = Path(source), Path(directory)
    photo = read_rgb(source) if photo is None else photo
    diagnostic = json.loads((directory / "diagnostics.json").read_text())
    if source_digest(photo) != diagnostic["source_sha256"]:
        raise ValueError(f"Decoded original differs: {source}")
    with np.load(directory / "backward-map.npz", allow_pickle=False) as saved:
        alignment = (
            str(saved["grid_alignment"]) if "grid_alignment" in saved else "endpoints"
        )
        image, valid = render_raw(
            photo, saved["xy"], tuple(saved["output_hw"]), alignment=alignment
        )
    png = np.asarray(Image.open(directory / "scan.png").convert("RGB"))
    mask = np.asarray(Image.open(directory / "valid.png")) > 0
    if not np.array_equal(png, np.rint(image * 255).astype(np.uint8)):
        raise ValueError(f"PNG is not the original-RGB map replay: {directory}")
    if not np.array_equal(mask, valid):
        raise ValueError(f"Saved photo-bounds mask differs: {directory}")
    return {
        "source": str(source),
        "directory": str(directory),
        "source_digest_exact": True,
        "png_replay_exact": True,
        "photo_bounds_mask_replay_exact": True,
        "grid_alignment": alignment,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--scan", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.source, args.scan), indent=2))
