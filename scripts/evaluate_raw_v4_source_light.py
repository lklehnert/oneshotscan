"""Compare source-photo shadow cues to cropped V4 relighting controls."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.pipeline.raw_scan import output_size, render_raw
from research.raw_v4_followup.light import projected_paper
from research.raw_v4_methods.regional import regional_variants
from research.raw_v4_methods.relative import relative_variants
from research.raw_v4_methods.source_light import apply_edge, find_edges
from research.raw_v4_methods.source_mixed import apply_source_field, mixed_fields
from research.raw_v4_methods.source_scenes import PROFILES, scene
from research.raw_v4_methods.source_smooth import apply_smooth_light, fit_smooth_light
from scripts.evaluate_raw_v4_fields import source_photo
from scripts.evaluate_raw_v4_interior import ARCHIVE, archive_rows, digest, read_map
from scripts.evaluate_raw_v4_lighting import comparison, metric

ARMS = (
    "raw",
    "classical",
    "bounded-classical",
    "relative-rgb-gated",
    "paper-edge",
    "shared-edge",
    "shared-over-relative",
    "paper-smooth",
    "shared-smooth",
    "crease-only",
    "mixed-paper",
    "mixed-context",
)
EDGE_ARMS = ("paper-edge", "shared-edge")
PLANE_ARMS = ("paper-smooth", "shared-smooth")


def predict(photo, mask, grid, shape, output_source):
    # A fixed geometry and one RGB render serve *every* arm.
    raw, valid = render_raw(photo, grid, shape)
    paper = projected_paper(mask, grid, shape)
    support = valid & paper
    baseline, _ = regional_variants(raw, valid, paper)
    relative = relative_variants(raw, valid, paper, methods=("relative-rgb-gated",))[
        "relative-rgb-gated"
    ]
    baselines = {arm: baseline[arm] for arm in ARMS[:3]} | {
        "relative-rgb-gated": relative
    }

    mask_bool = mask >= 128
    edges = find_edges(photo, mask_bool)
    inferred = dict(zip(EDGE_ARMS, edges, strict=True))
    corrected = {
        name: apply_edge(raw, support, grid, photo.shape[:2], edge)
        for name, edge in inferred.items()
    }
    corrected["shared-over-relative"] = (
        corrected["shared-edge"] if inferred["shared-edge"] is not None else relative
    )

    plane, confirmed = fit_smooth_light(photo, mask_bool)
    planes = dict(zip(PLANE_ARMS, (plane, plane if confirmed else None), strict=True))
    corrected.update(
        {
            name: apply_smooth_light(raw, support, grid, photo.shape[:2], field)
            for name, field in planes.items()
        }
    )

    multiscale = mixed_fields(photo, mask_bool, *edges)
    corrected.update(
        {
            name: apply_source_field(raw, support, grid, photo.shape[:2], field)
            for name, (field, _) in multiscale.items()
        }
    )
    images = baselines | corrected
    for image in images.values():
        np.testing.assert_array_equal(image[~support], raw[~support])

    record = {
        "fits": {
            arm: asdict(fit) if fit is not None else None
            for arm, fit in (inferred | planes).items()
        },
        "components": {arm: details for arm, (_, details) in multiscale.items()},
        "photo_support": float(valid.mean()),
        "lighting_support": float(support.mean()),
        "source": output_source,
        "altered_fraction": {
            arm: float(
                np.any(np.rint(image * 255) != np.rint(raw * 255), axis=-1).mean()
            )
            for arm, image in images.items()
        },
    }
    return images, valid, support, record


def score(images, target, valid):
    if not valid.any():
        return {}

    return {
        arm: metric(image, target, images["raw"], valid)
        for arm, image in images.items()
    }


def synthetic(output):
    rows = []
    for profile in PROFILES:
        for index in range(12):
            name = f"{profile}-{index:02d}"
            photo, target, paper, grid = scene(index, profile)
            shape = (382, 302)
            results, valid, support, record = predict(
                photo, np.uint8(paper) * 255, grid, shape, name
            )
            reference, ref_valid = render_raw(target, grid, shape)
            record.update(
                profile=profile,
                scores=score(results, reference, valid & support & ref_valid),
            )
            rows.append(record)
            if index == 2 and profile in {
                "shared-hard",
                "shared-penumbra",
                "paper-only",
                "matched-materials",
                "shared-gradient",
                "crease-only",
                "printed-band",
                "mixed-internal",
                "mixed-shared",
            }:
                chosen = (
                    "raw",
                    "bounded-classical",
                    "paper-edge",
                    "paper-smooth",
                    "mixed-paper",
                    "mixed-context",
                )
                comparison(
                    output / f"{name}.png",
                    [
                        ("Photo", photo),
                        ("Target", reference),
                        *[(arm, results[arm]) for arm in chosen],
                    ],
                    width=196,
                )

        print(f"{profile}: 12 pairs", flush=True)

    return rows


def real(kind, args):
    records = []
    if kind == "uvdoc":
        blank_hashes = json.loads((args.blank / "receipt.json").read_text())["sha256"]

    for row in archive_rows():
        if row["dataset"] != kind:
            continue

        case = row["id"]
        photo = source_photo(row, args.warpdoc, args.uvdoc)
        grid, _ = read_map(row, "localized")
        shape = output_size(grid, 760)
        mask = cv2.imread(
            str(ARCHIVE / kind / case / "paper-mask.png"), cv2.IMREAD_GRAYSCALE
        )
        if mask is None or mask.shape != photo.shape[:2]:
            raise ValueError(f"Unexpected V4 paper mask for {kind}/{case}")

        images, valid, _, record = predict(photo, mask, grid, shape, case)
        record["source_file_sha256"] = row["file_sha256"]
        if kind == "uvdoc":
            metadata = json.loads(
                (args.uvdoc / "metadata_sample" / f"{case}.json").read_text()
            )
            path = args.blank / (metadata["geom_name"] + ".png")
            if digest(path) != blank_hashes[path.name]:
                raise ValueError(f"Unexpected blank image: {path}")

            blank, blank_support = render_raw(read_rgb(path), grid, shape)
            eligible = (
                valid
                & blank_support
                & (blank.min(axis=-1) > 0.08)
                & (blank.max(axis=-1) < 0.995)
            )
            target = np.clip(0.97 * images["raw"] / np.maximum(blank, 0.08), 0, 1)
            record.update(
                scores=score(images, target, eligible),
                scored_fraction=float(eligible.mean()),
            )

        if kind == "warpdoc" and (
            record["fits"]["shared-edge"]
            or record["fits"]["shared-smooth"]
            or case in {"fold-0000", "fold-0001", "rotate-0000", "rotate-0001"}
        ):
            chosen = (
                "raw",
                "bounded-classical",
                "relative-rgb-gated",
                "mixed-paper",
                "mixed-context",
            )
            comparison(
                args.output / f"warpdoc-{case}.png",
                [("Photo", photo), *[(arm, images[arm]) for arm in chosen]],
                width=218,
            )

        records.append(record)
        print(
            f"{kind}/{case} shared-edge={record['fits']['shared-edge'] is not None} shared-plane={record['fits']['shared-smooth'] is not None}",
            flush=True,
        )

    return records


def summarize(rows):
    report = {
        "count": len(rows),
        "detected": {
            arm: sum(r["fits"][arm] is not None for r in rows)
            for arm in (*EDGE_ARMS, *PLANE_ARMS)
        },
        "mean": {},
    }
    scored = [r["scores"] for r in rows if r.get("scores")]
    if not scored:
        return report

    for arm in ARMS:
        report["mean"][arm] = {}
        for key in scored[0][arm]:
            values = [s[arm][key] for s in scored if s[arm][key] is not None]
            report["mean"][arm][key] = float(np.mean(values)) if values else None

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("synthetic", "uvdoc", "warpdoc"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--uvdoc", type=Path, default=Path("data/raw-scan-benchmark"))
    parser.add_argument(
        "--blank", type=Path, default=Path("data/raw-v4-registered-blank")
    )
    parser.add_argument("--warpdoc", type=Path, default=Path("data/warpdoc-check-v2"))
    args = parser.parse_args()
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=False)

    if args.split == "synthetic":
        rows = synthetic(args.output)
        groups = {
            profile: [r for r in rows if r["profile"] == profile]
            for profile in PROFILES
        }
    else:
        rows = real(args.split, args)
        groups = {args.split: rows}

    sources = (
        "scripts/evaluate_raw_v4_source_light.py",
        "research/raw_v4_methods/source_light.py",
        "research/raw_v4_methods/source_smooth.py",
        "research/raw_v4_methods/source_mixed.py",
        "research/raw_v4_methods/source_scenes.py",
        "docs/raw-v4-source-light-protocol.md",
    )
    write_json(
        args.output / "report.json",
        {
            "sources_sha256": {p: digest(Path(p)) for p in sources},
            "groups": {name: summarize(rows) for name, rows in groups.items()},
            "per_case": rows,
        },
    )


if __name__ == "__main__":
    main()
