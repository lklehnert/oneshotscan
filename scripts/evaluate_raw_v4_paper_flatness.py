"""Measure same-stock paper consistency on real WarpDoc photographs."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.evaluation.paired_geometry import invert_grid
from oneshotscan.lighting.illumination import srgb_to_linear
from oneshotscan.pipeline.raw_scan import output_size
from research.raw_v4_methods.intrinsic import load_intrinsic
from scripts.evaluate_raw_v4_fields import source_photo, target_path
from scripts.evaluate_raw_v4_interior import ARCHIVE, archive_rows, read_map
from scripts.evaluate_raw_v4_intrinsic import evaluate_image, summarize
from scripts.evaluate_raw_v4_regional import sha256


RECEIPT = Path("docs/data/raw-scanner-v2/warpdoc-receipt.json")


def projected_white(reference, xy, correspondence, output_hw):
    """Find paper pixels using no restored RGB or exposure target."""
    uv, supported = invert_grid(xy, correspondence["source_xy"])
    train = correspondence["calibration_indices"]
    verify = correspondence["evaluation_indices"]
    train = train[supported[train]]
    verify = verify[supported[verify]]
    if min(len(train), len(verify)) < 12:
        return None, {"reason": "insufficient_pairs"}

    h, w = reference.shape[:2]
    diagonal = np.hypot(h, w)
    expected = correspondence["reference_xy"]
    uv = uv.astype(np.float32)
    transform, inlier = cv2.estimateAffine2D(
        uv[train], expected[train], ransacReprojThreshold=0.015 * diagonal
    )
    if transform is None or inlier.mean() < 0.65:
        return None, {"reason": "weak_affine_alignment"}

    predicted = uv[verify] @ transform[:, :2].T + transform[:, 2]
    error = np.linalg.norm(predicted - expected[verify], axis=-1)
    heldout = float(np.quantile(error, 0.90) / diagonal)
    diagnostic = {"alignment_p90_diagonal": heldout, "heldout_matches": len(verify)}
    if heldout > 0.028:
        return None, diagnostic | {"reason": "large_heldout_alignment_error"}

    # Stay farther from digital ink than the observed 90th-percentile
    # correspondence error. The resulting region is only a paper proxy.
    white = (reference.min(axis=-1) >= 0.94).astype(np.uint8)
    distance = cv2.distanceTransform(
        np.pad(white, 1, constant_values=0), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )[1:-1, 1:-1]
    safe = np.uint8(distance > max(4, heldout * diagonal + 3))
    oh, ow = output_hw
    transform[:, 0] /= ow - 1
    transform[:, 1] /= oh - 1
    region = cv2.warpAffine(
        safe, transform, (ow, oh), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
    ).astype(bool)
    return region, diagnostic


def paper_metrics(raw, image, region):
    value = image[region]
    level = np.maximum(srgb_to_linear(value).mean(axis=-1), 0.005)
    lower, upper = np.quantile(np.log(level), [0.10, 0.90])
    return {
        "paper_log_p90_minus_p10": float(upper - lower),
        "paper_rgb_median": float(np.median(value.mean(axis=-1))),
        "paper_chroma_mean": float(np.ptp(value, axis=-1).mean()),
        "paper_new_saturation": float(
            ((value >= 254.5 / 255) & (raw[region] < 254.5 / 255)).mean()
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--warpdoc", type=Path, default=Path("data/warpdoc-check-v2"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--fuse-anchor", action="store_true")
    args = parser.parse_args()
    if len(args.weights) != len(args.labels) or len(set(args.labels)) != len(
        args.labels
    ):
        parser.error("Provide one unique label per checkpoint")

    cv2.setNumThreads(2)
    cv2.setRNGSeed(130973)
    torch.set_num_threads(2)
    models = {
        f"learned-{label}": load_intrinsic(path, args.device)
        for label, path in zip(args.labels, args.weights, strict=True)
    }
    hashes = {
        m["member"]: m["sha256"] for m in json.loads(RECEIPT.read_text())["members"]
    }
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for row in archive_rows():
        if row["dataset"] != "warpdoc":
            continue

        case = row["id"]
        photo = source_photo(row, args.warpdoc, None)
        xy, _ = read_map(row, "localized")
        shape = output_size(xy, 760)
        directory = ARCHIVE / "warpdoc" / case
        source_mask = cv2.imread(
            str(directory / "paper-mask.png"), cv2.IMREAD_GRAYSCALE
        )
        if source_mask is None or source_mask.shape != photo.shape[:2]:
            raise ValueError(f"Invalid source mask: {case}")

        outputs, _, _, support = evaluate_image(
            photo,
            source_mask >= 128,
            xy,
            shape,
            models,
            refine=not args.fuse_anchor,
            anchored=args.fuse_anchor,
        )
        target = target_path(args.warpdoc, case)
        expected = hashes["WarpDoc/" + target.relative_to(args.warpdoc).as_posix()]
        if sha256(target) != expected:
            raise ValueError(f"Unexpected digital reference: {target}")

        evidence = ARCHIVE / "scores" / f"warpdoc-{case}.npz"
        with np.load(evidence, allow_pickle=False) as matches:
            region, diagnostic = projected_white(read_rgb(target), xy, matches, shape)

        record = {"case": case, "target_sha256": expected, **diagnostic}
        if region is not None:
            region &= support
            record["paper_fraction"] = float(region.sum() / max(1, support.sum()))
            if record["paper_fraction"] >= 0.10:
                record["scores"] = {
                    name: paper_metrics(outputs["raw"], image, region)
                    for name, image in outputs.items()
                }
            else:
                record["reason"] = "insufficient_confident_blank_paper"

        records.append(record)
        print(case, record.get("reason", record.get("paper_fraction")), flush=True)

    write_json(
        args.output / "report.json",
        {
            "evaluation": "consistency on confidently mapped digitally white paper, not a reflectance target",
            "weights": {str(path): sha256(path) for path in args.weights},
            "anchored": args.fuse_anchor,
            "macro": summarize(records, "scores"),
            "per_case": records,
        },
    )


if __name__ == "__main__":
    main()
