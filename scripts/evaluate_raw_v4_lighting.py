"""Compare post-v4 lighting variants with synthetic truth and real replays."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from oneshotscan.data.io import read_rgb, write_json, write_rgb
from oneshotscan.lighting.illumination import linear_to_srgb, srgb_to_linear
from oneshotscan.pipeline.raw_scan import output_size, render_raw
from research.raw_v4_followup.interior import lattice
from research.raw_v4_followup.light import (
    ARMS,
    GATED_ARM,
    lighting_variants,
    projected_paper,
)
from scripts.evaluate_raw_v4_interior import (
    ARCHIVE,
    PROTOCOL,
    archive_rows,
    digest,
    read_map,
    warp_photo,
)

PROFILES = ("identity", "diffuse", "hard-shadow", "colored-cast")
GATE_PROTOCOL = Path("docs/raw-v4-light-gate-protocol.md")
GALLERY = ("fold-0001", "random-0000", "random-0001", "rotate-0000", "rotate-0001")


def shade(reference, profile):
    u, v = lattice(reference.shape[:2]).transpose(2, 0, 1)
    shapes = {
        "identity": np.ones_like(u),
        "diffuse": 0.42 + 0.49 * (0.7 * u + 0.3 * v),
        "hard-shadow": 0.30
        + 0.63 * (0.5 + 0.5 * np.tanh((u - 0.55 - 0.22 * v) / 0.012)),
        "colored-cast": (0.43 + 0.49 * v)[..., None]
        * np.stack([0.72 + 0.26 * u, np.ones_like(u), 0.98 - 0.29 * u], -1),
    }
    shading = np.asarray(shapes[profile], dtype=np.float32)
    if shading.ndim == 2:
        shading = shading[..., None]

    valid = (v > 0.012) & (((u - 0.88) / 0.055) ** 2 + ((v - 0.84) / 0.07) ** 2 >= 1)
    observation = (
        reference.copy()
        if profile == "identity"
        else linear_to_srgb(srgb_to_linear(reference) * shading)
    )
    observation[~valid] = 1
    return observation, valid


def metric(image, reference, observation, valid):
    residual = np.abs(image - reference).mean(axis=-1)
    subsets = {
        "rgb_mae": valid,
        "paper_mae": valid & (reference.min(axis=-1) >= 0.9),
        "foreground_mae": valid & (reference.mean(axis=-1) < 0.7),
        "colored_mae": valid & (np.ptp(reference, axis=-1) > 0.15),
    }
    out = {
        name: float(residual[mask].mean()) if mask.any() else None
        for name, mask in subsets.items()
    }

    gray_residual = (image - reference).mean(axis=-1)
    horizontal = valid[:, 1:] & valid[:, :-1]
    vertical = valid[1:] & valid[:-1]
    gradients = np.concatenate(
        [
            np.diff(gray_residual, axis=1)[horizontal],
            np.diff(gray_residual, axis=0)[vertical],
        ]
    )
    out["gradient_mae"] = float(np.abs(gradients).mean())

    def chromaticity(rgb):
        linear = srgb_to_linear(rgb)
        return linear / np.maximum(1e-5, linear.sum(axis=-1, keepdims=True))

    bright_color = subsets["colored_mae"] & (reference.max(axis=-1) > 0.15)
    out["colored_chromaticity_mae"] = (
        float(
            np.abs(
                chromaticity(image[bright_color])
                - chromaticity(reference[bright_color])
            ).mean()
        )
        if bright_color.any()
        else None
    )
    before, after = np.rint(observation.max(axis=-1) * 255), np.rint(
        image.max(axis=-1) * 255
    )
    out["new_saturation"] = float(
        ((after[valid] == 255) & (before[valid] < 255)).mean()
    )
    return out


def thumbnail(image, width):
    height = round(width * image.shape[0] / image.shape[1])
    small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return Image.fromarray(np.rint(np.clip(small, 0, 1) * 255).astype(np.uint8))


def comparison(path, named_images, width=310):
    images = [(name, thumbnail(image, width)) for name, image in named_images]
    strip = Image.new(
        "RGB",
        (len(images) * (width + 8), max(im.height for _, im in images) + 26),
        "#f5f5f5",
    )
    draw = ImageDraw.Draw(strip)
    for i, (name, image) in enumerate(images):
        x = i * (width + 8) + 4
        draw.text((x, 5), name, fill="black")
        strip.paste(image, (x, 24))

    strip.save(path)


def synthetic(rows, data, gallery):
    records = []
    for row in rows:
        case = row["id"]
        category, number = case.rsplit("-", 1)
        reference_path = data / "digital" / category / f"{number}.jpg"
        original = read_rgb(reference_path)
        scale = 768 / max(original.shape[:2])
        shape = tuple(round(n * scale) for n in original.shape[:2])
        reference = cv2.resize(original, shape[::-1], interpolation=cv2.INTER_AREA)
        # Float32 area-resize can overshoot 1 by one rounding step on pure white.
        np.clip(reference, 0, 1, out=reference)
        for profile in PROFILES:
            observation, valid = shade(reference, profile)
            variants = lighting_variants(observation, valid)
            results = {
                name: metric(result.image, reference, observation, valid)
                for name, result in variants.items()
            }
            records.append(
                {
                    "case": case,
                    "profile": profile,
                    "reference_file_sha256": digest(reference_path),
                    "gate_changed_output": not np.array_equal(
                        variants[GATED_ARM].image, observation
                    ),
                    "arms": results,
                }
            )
            if (case, profile) in {
                ("fold-0001", "hard-shadow"),
                ("random-0000", "colored-cast"),
            }:
                comparison(
                    gallery / f"synthetic-{case}-{profile}.png",
                    [
                        ("Reference", reference),
                        *((name, arm.image) for name, arm in variants.items()),
                    ],
                )

    summary = {}
    for profile in PROFILES:
        summary[profile] = {}
        for name in ARMS:
            samples = [r["arms"][name] for r in records if r["profile"] == profile]
            means = {}
            for key in samples[0]:
                values = [sample[key] for sample in samples if sample[key] is not None]
                means[key] = float(np.mean(values)) if values else None

            summary[profile][name] = means

    gate_counts = {
        profile: sum(
            r["gate_changed_output"] for r in records if r["profile"] == profile
        )
        for profile in PROFILES
    }
    return {
        "macro_by_profile": summary,
        "gate_changed_counts": gate_counts,
        "per_sample": records,
    }


def real(rows, data, gallery, output):
    records = []
    for row in rows:
        case = row["id"]
        grid, _ = read_map(row, "localized")
        shape = output_size(grid, 1200)
        photo = warp_photo(data, row)
        image, valid = render_raw(photo, grid, shape)
        del photo
        mask_path = ARCHIVE / "warpdoc" / case / "paper-mask.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != tuple(row["source_hw"]):
            raise ValueError(f"Archived mask is missing or changed: {mask_path}")

        paper = projected_paper(mask, grid, shape)
        variants = lighting_variants(image, valid, paper)
        seeds = variants["raw"].paper_seed
        stats = {}
        for name, result in variants.items():
            changed = np.any(result.image != image, axis=-1)
            if changed[~(paper & valid)].any():
                raise ValueError(
                    f"Correction escaped the shared analysis support: {case}/{name}"
                )

            paper_values = result.image[seeds].mean(axis=-1)
            stats[name] = {
                "changed_fraction": float(changed.mean()),
                "paper_seed_p90_minus_p10": (
                    float(np.diff(np.quantile(paper_values, (0.1, 0.9)))[0])
                    if len(paper_values)
                    else None
                ),
                "maximum_gain": float(result.gain.max()),
            }

        records.append(
            {
                "case": case,
                "source_file_sha256": row["file_sha256"],
                "paper_mask_sha256": digest(mask_path),
                "output_hw": list(shape),
                "projected_paper_fraction": float((paper & valid).mean()),
                "paper_seed_fraction": float(seeds.mean()),
                "arms": stats,
            }
        )
        if case in GALLERY:
            comparison(
                gallery / f"real-{case}.png",
                [(name, arm.image) for name, arm in variants.items()],
            )
            folder = output / case
            folder.mkdir()
            for name, result in variants.items():
                write_rgb(folder / f"{name}.png", result.image)
            Image.fromarray(valid.astype(np.uint8) * 255).save(folder / "valid.png")

    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/warpdoc-check-v2"))
    args = parser.parse_args()
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    gallery = args.output / "gallery"
    gallery.mkdir()
    rows = [row for row in archive_rows() if row["dataset"] == "warpdoc"]
    results = {
        "protocol_sha256": digest(PROTOCOL),
        "gate_protocol_sha256": digest(GATE_PROTOCOL),
        "scorer_sha256": digest(Path(__file__)),
        "method_sha256": digest(Path("research/raw_v4_followup/light.py")),
        "synthetic": synthetic(rows, args.data, gallery),
        "real_fixed_v4_geometry": real(rows, args.data, gallery, args.output),
    }
    write_json(args.output / "lighting.json", results)
    print(
        f"Measured {len(results['synthetic']['per_sample'])} synthetic cases and {len(rows)} original photographs"
    )


if __name__ == "__main__":
    main()
