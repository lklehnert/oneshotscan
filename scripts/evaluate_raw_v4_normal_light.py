"""Test whether frozen UVDoc shape helps estimate V4 illumination."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.geometry.rgb_grid import RGBGridPredictor
from oneshotscan.lighting.spherical_lighting import geometry_context
from oneshotscan.pipeline.raw_scan import output_size, render_raw, sample_grid
from research.raw_v4_methods.intrinsic import load_intrinsic, render_field
from research.raw_v4_methods.normal_light import fit_normal_fields
from scripts.evaluate_raw_v4_fields import source_photo
from scripts.evaluate_raw_v4_interior import ARCHIVE, archive_rows, read_map
from scripts.evaluate_raw_v4_intrinsic import evaluate_image, measures, summarize
from scripts.evaluate_raw_v4_lighting import comparison
from scripts.evaluate_raw_v4_regional import sha256


def normal_grid(prediction, localized, source_hw, scan_hw):
    """Only use normals if the auxiliary grid shares V4's material coordinates."""
    along = np.linspace(0.06, 0.94, 15)
    material = np.stack(np.meshgrid(along, along), axis=-1)
    distance_px = np.linalg.norm(
        sample_grid(prediction["xy"], material) - sample_grid(localized, material),
        axis=-1,
    )
    error = float(np.quantile(distance_px, 0.90) / max(source_hw))
    if error > 0.045:
        return None, error

    features, _ = geometry_context(prediction, scan_hw)
    return features[..., :3].copy(), error


def reference(row, root, blanks, hashes, raw, valid, xy):
    case = row["id"]
    metadata = json.loads((root / "metadata_sample" / f"{case}.json").read_bytes())
    path = blanks / (metadata["geom_name"] + ".png")
    if sha256(path) != hashes[path.name]:
        raise ValueError(f"Unexpected registered blank: {path}")

    flat, blank_valid = render_raw(read_rgb(path), xy, valid.shape)
    eligible = (
        valid & blank_valid & (flat.min(axis=-1) > 0.08) & (flat.max(axis=-1) < 0.995)
    )
    return np.clip(0.97 * raw / np.maximum(flat, 0.08), 0, 1), eligible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("uvdoc", "warpdoc"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/models/uvdoc.pkl")
    )
    parser.add_argument("--uvdoc", type=Path, default=Path("data/raw-scan-benchmark"))
    parser.add_argument(
        "--blank", type=Path, default=Path("data/raw-v4-registered-blank")
    )
    parser.add_argument("--warpdoc", type=Path, default=Path("data/warpdoc-check-v2"))
    args = parser.parse_args()

    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    model = RGBGridPredictor(args.checkpoint, device=args.device)
    learned = load_intrinsic(args.weights, args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    hashes = None
    if args.split == "uvdoc":
        hashes = json.loads((args.blank / "receipt.json").read_bytes())["sha256"]

    records = []
    for row in archive_rows():
        if row["dataset"] != args.split:
            continue

        case = row["id"]
        photo = source_photo(row, args.warpdoc, args.uvdoc)
        xy, _ = read_map(row, "localized")
        shape = output_size(xy, 760)
        mask = cv2.imread(
            str(ARCHIVE / args.split / case / "paper-mask.png"), cv2.IMREAD_GRAYSCALE
        )
        if mask is None or mask.shape != photo.shape[:2]:
            raise ValueError(f"Unexpected paper mask for {case}")

        images, gains, valid, support = evaluate_image(
            photo, mask >= 128, xy, shape, {"learned": learned}
        )
        raw = images["raw"]
        prediction = model.predict_frame(photo)
        normals, disagreement = normal_grid(prediction, xy, photo.shape[:2], shape)
        diagnostic = {
            "material_disagreement_p90": disagreement,
            "aligned": normals is not None,
        }
        if normals is None:
            # Even a planar prior has a suitable control when no normals align.
            normals = np.zeros_like(raw)
            normals[..., 2] = 1

        fields, fit = fit_normal_fields(raw, support, normals)
        rest, residual_fit = fit_normal_fields(images["learned"], support, normals)
        diagnostic.update(fit=fit, residual_fit=residual_fit)

        for variant, field in fields.items():
            images[variant] = render_field(raw, support, field).corrected

        # The learned result acts as a spatial residual prior, not a new image.
        for variant in ("plane", "normal-gated"):
            total = gains["learned"] + rest[variant]
            images["learned-then-" + variant] = render_field(
                raw, support, total
            ).corrected

        result = {"case": case, "source_sha256": row["file_sha256"], **diagnostic}
        if hashes is not None:
            target, eligible = reference(
                row, args.uvdoc, args.blank, hashes, raw, valid, xy
            )
            result["scores"] = measures(images, target, eligible)

        if case in {"00015", "00025", "00041", "fold-0001", "rotate-0000"}:
            panels = [
                (name, images[name])
                for name in (
                    "raw",
                    "bounded-classical",
                    "learned",
                    "plane",
                    "normal-gated",
                    "learned-then-normal-gated",
                )
            ]
            comparison(
                args.output / f"{case}.png", [("Original", photo), *panels], width=192
            )

        records.append(result)
        print(
            case,
            diagnostic["aligned"],
            fit["normal_used"],
            residual_fit["normal_used"],
            flush=True,
        )

    write_json(
        args.output / "report.json",
        {
            "split": args.split,
            "checkpoint_sha256": model.checkpoint_sha256,
            "weights_sha256": sha256(args.weights),
            "macro": summarize(records, "scores"),
            "per_case": records,
        },
    )


if __name__ == "__main__":
    main()
