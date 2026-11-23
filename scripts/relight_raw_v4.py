"""Write an experimental illumination correction next to, not over, a v4 scan."""

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from oneshotscan.data.io import read_rgb, write_json, write_rgb
from research.raw_v4_followup.light import ARMS, lighting_variants, projected_paper


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relight(scan, output, method, source_paper_mask=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Separate, fresh output required: {output}")

    image_path, valid_path = scan / "scan.png", scan / "valid.png"
    image = read_rgb(image_path)
    with Image.open(valid_path) as saved:
        values = np.asarray(saved.convert("L"))
        if not np.isin(values, (0, 255)).all():
            raise ValueError("Expected a binary raw photo-validity mask")

        valid = values == 255

    paper, mask_digest = None, None
    if source_paper_mask is not None:
        mask = cv2.imread(str(source_paper_mask), cv2.IMREAD_GRAYSCALE)
        with np.load(scan / "backward-map.npz", allow_pickle=False) as saved:
            if mask is None or mask.shape != tuple(saved["source_hw"]):
                raise ValueError(
                    "Predicted paper mask must match original photo dimensions"
                )

            if str(saved["grid_alignment"]) != "endpoints" or image.shape[:2] != tuple(
                saved["output_hw"]
            ):
                raise ValueError("Expected the matching v4 endpoint map")

            paper = projected_paper(mask, saved["xy"], image.shape[:2])
            mask_digest = digest(source_paper_mask)

    variant = lighting_variants(image, valid, paper)[method]
    output.mkdir(parents=True, exist_ok=False)
    write_rgb(output / "corrected.png", variant.image)
    np.savez_compressed(
        output / "gain.npz", gain=variant.gain, paper_seed=variant.paper_seed
    )
    write_json(
        output / "lighting.json",
        {
            "method": method,
            "scan_sha256": digest(image_path),
            "validity_sha256": digest(valid_path),
            "source_paper_mask_sha256": mask_digest,
            "paper_seed_fraction": float(variant.paper_seed.mean()),
            "maximum_gain": float(variant.gain.max()),
            "geometry_changed": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scan",
        type=Path,
        required=True,
        help="Directory containing the v4 scan.png and valid.png",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=ARMS[1:], required=True)
    parser.add_argument(
        "--source-paper-mask",
        type=Path,
        help="Optional v4 prediction in original-photo coordinates",
    )
    args = parser.parse_args()
    cv2.setNumThreads(2)
    relight(args.scan, args.output, args.method, args.source_paper_mask)


if __name__ == "__main__":
    main()
