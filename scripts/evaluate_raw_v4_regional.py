"""Score fixed V4 illumination arms on registered and external shadows."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageOps

from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.pipeline.raw_scan import output_size, render_raw
from research.raw_v4_followup.light import projected_paper
from research.raw_v4_methods.regional import COMPARISON_ARMS, regional_variants
from research.raw_v4_methods.relative import RELATIVE_ARMS, relative_variants
from scripts.evaluate_raw_v4_fields import source_photo
from scripts.evaluate_raw_v4_interior import ARCHIVE, archive_rows, read_map
from scripts.evaluate_raw_v4_lighting import comparison, metric

EXTERNAL = {
    "Jung": (20, "2d39c73efdf691bc4938733f9171ee4bea3545079e49ebb28198367434ec990e"),
    "Kligler": (28, "3c24264225b43bb3cd7d089ff6fbd9d90a6fa932e4418aac1e7f9c4ebc2cbbec"),
}
ARMS = (*COMPARISON_ARMS, *RELATIVE_ARMS)


def variants(image, valid, paper=None):
    regional, weights = regional_variants(image, valid, paper)
    return regional | relative_variants(image, valid, paper), weights


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def score(image, output, reference, valid, shadow=None):
    error = np.abs(output - reference).mean(axis=-1)
    scores = metric(output, reference, image, valid)
    scores["changed_8bit"] = float(
        np.any(
            np.rint(output[valid] * 255) != np.rint(image[valid] * 255), axis=-1
        ).mean()
    )
    if shadow is not None:
        regions = {
            "shadow_mae": shadow,
            "nonshadow_mae": ~shadow,
            "shadow_paper_mae": shadow & (reference.min(axis=-1) >= 0.9),
            "shadow_foreground_mae": shadow & (reference.mean(axis=-1) < 0.7),
        }
        for key, mask in regions.items():
            region = mask & valid
            scores[key] = float(error[region].mean()) if region.any() else None

    return scores


def _fit(image, longest=760, *, mask=False):
    h, w = image.shape[:2]
    scale = min(1, longest / max(h, w))
    if scale == 1:
        return image

    flags = cv2.INTER_NEAREST if mask else cv2.INTER_AREA
    resized = cv2.resize(
        image, (round(w * scale), round(h * scale)), interpolation=flags
    )
    return np.clip(resized, 0, 1)


def _read(archive, name, mode):
    member = archive.getinfo(name)
    if member.file_size > 16000000:
        raise ValueError(f"Excessive ZIP member: {name}")

    with Image.open(BytesIO(archive.read(member))) as image:
        orientation = image.getexif().get(274, 1)
        pixels = np.asarray(
            ImageOps.exif_transpose(image).convert(mode), dtype=np.float32
        )
    return pixels / 255, orientation


def external(path, dataset, gallery):
    count, expected_sha256 = EXTERNAL[dataset]
    actual_sha256 = sha256(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(f"Unexpected {dataset} archive SHA256: {actual_sha256}")

    records = []
    with ZipFile(path) as archive:
        members = {}
        for role in ("input", "target", "mask"):
            files = [
                n
                for n in archive.namelist()
                if n.startswith(f"{dataset}/test/{role}/") and not n.endswith("/")
            ]
            members[role] = {Path(n).stem: n for n in files}
            if len(files) != count or len(members[role]) != count:
                raise ValueError(f"Missing or duplicate {dataset} {role} members")

        ids = set(members["input"])
        if any(ids != set(files) for files in members.values()):
            raise ValueError(f"Unmatched pairs for {dataset}")

        for case in sorted(ids):
            image, orientation = _read(archive, members["input"][case], "RGB")
            shape = image.shape[:2]
            image = _fit(image)
            valid = np.ones(image.shape[:2], dtype=bool)
            methods, weight = variants(image, valid)

            # The target and human mask are scoring inputs, opened after inference.
            reference, target_orientation = _read(
                archive, members["target"][case], "RGB"
            )
            mask, mask_orientation = _read(archive, members["mask"][case], "L")
            if (
                reference.shape[:2] != shape
                or mask.shape != shape
                or target_orientation != orientation
                or mask_orientation != orientation
            ):
                raise ValueError(f"Unregistered geometry for {dataset}/{case}")

            reference = _fit(reference)
            shadow = _fit(mask, mask=True) >= 0.5
            clean, _ = variants(reference, valid)
            scores = {
                arm: score(image, restored, reference, valid, shadow)
                for arm, restored in methods.items()
            }
            clean_scores = {
                arm: score(reference, restored, reference, valid)
                for arm, restored in clean.items()
            }
            records.append(
                {
                    "case": case,
                    "scores": scores,
                    "clean_identity": clean_scores,
                    "shadow_fraction": float(shadow.mean()),
                    "mean_paper_weight": {
                        k: float(a.mean()) for k, a in weight.items()
                    },
                }
            )

        # External imagery is local-only; do not redistribute this gallery.
        worst = max(
            records,
            key=lambda r: r["scores"]["regional-support"]["rgb_mae"]
            - r["scores"]["chroma-global"]["rgb_mae"],
        )
        case = worst["case"]
        image = _fit(_read(archive, members["input"][case], "RGB")[0])
        reference = _fit(_read(archive, members["target"][case], "RGB")[0])
        methods, _ = variants(image, np.ones(image.shape[:2], bool))
        comparison(
            gallery / f"{dataset}-worst-{case}.png",
            [("target", reference), *methods.items()],
            width=210,
        )

    return {"archive_sha256": expected_sha256, "per_case": records}


def uvdoc(uvdoc_data, blank_data, gallery):
    records = []
    receipt = json.loads((blank_data / "receipt.json").read_text())["sha256"]
    for row in archive_rows():
        if row["dataset"] != "uvdoc":
            continue

        case = row["id"]
        photo = source_photo(row, None, uvdoc_data)
        grid, _ = read_map(row, "localized")
        shape = output_size(grid, 760)
        image, valid = render_raw(photo, grid, shape)
        paper_path = ARCHIVE / "uvdoc" / case / "paper-mask.png"
        mask = cv2.imread(str(paper_path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != photo.shape[:2]:
            raise ValueError(f"Unexpected paper mask in {case}")

        paper = projected_paper(mask, grid, shape)
        arms, weights = variants(image, valid, paper)

        metadata = json.loads(
            (uvdoc_data / "metadata_sample" / (case + ".json")).read_text()
        )
        blank = blank_data / (metadata["geom_name"] + ".png")
        if sha256(blank) != receipt[blank.name]:
            raise ValueError(f"Blank reference changed: {blank}")

        registered, support = render_raw(read_rgb(blank), grid, shape)
        eligible = (
            valid
            & support
            & (registered.min(axis=-1) > 0.08)
            & (registered.max(axis=-1) < 0.995)
        )
        reference = np.clip(0.97 * image / np.maximum(registered, 0.08), 0, 1)
        scores = (
            {
                arm: score(image, output, reference, eligible)
                for arm, output in arms.items()
            }
            if eligible.any()
            else {}
        )
        records.append(
            {
                "case": case,
                "scored_fraction": float(eligible.mean()),
                "blank_sha256": receipt[blank.name],
                "scores": scores,
                "mean_paper_weight": {k: float(a.mean()) for k, a in weights.items()},
            }
        )
        if case in {"00001", "00041"}:
            comparison(
                gallery / f"uvdoc-{case}.png",
                [("target proxy", reference), *arms.items()],
                width=205,
            )

    return {"per_case": records}


def macro(records, key):
    panels = [r[key] for r in records if r.get(key)]
    if not panels:
        return {}

    summary = {}
    for arm in ARMS:
        summary[arm] = {}
        for measure in panels[0][arm]:
            values = [p[arm][measure] for p in panels if p[arm][measure] is not None]
            entry = {
                "mean": float(np.mean(values)) if values else None,
                "cases": len(values),
            }
            summary[arm][measure] = entry

    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--external", type=Path, default=Path("data/paired-shadow-research")
    )
    parser.add_argument(
        "--blank", type=Path, default=Path("data/raw-v4-registered-blank")
    )
    parser.add_argument("--uvdoc", type=Path, default=Path("data/raw-scan-benchmark"))
    args = parser.parse_args()
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    results = {"UVDoc": uvdoc(args.uvdoc, args.blank, args.output)}
    for name in EXTERNAL:
        results[name] = external(
            args.external / f"{name.lower()}.zip", name, args.output
        )

    for name, data in results.items():
        data["macro"] = macro(data["per_case"], "scores")
        data["clean_macro"] = macro(data["per_case"], "clean_identity")
        print(name, len(data["per_case"]), "cases", flush=True)

    sources = [
        "scripts/evaluate_raw_v4_regional.py",
        "research/raw_v4_methods/regional.py",
        "research/raw_v4_methods/relative.py",
        "docs/raw-v4-regional-protocol.md",
    ]
    write_json(
        args.output / "report.json",
        {"sources_sha256": {f: sha256(f) for f in sources}, "datasets": results},
    )


if __name__ == "__main__":
    main()
