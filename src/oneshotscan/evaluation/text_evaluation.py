"""Frozen OCR agreement on original document pixels, with explicit references."""

from pathlib import Path
import re
import shutil
import subprocess
import unicodedata

import numpy as np

from oneshotscan.data.rgb_data import file_hash as file_sha256
from oneshotscan.geometry.interpolation import BackwardMap
from oneshotscan.geometry.resample import resample


FROZEN_OCR = {
    "output_hw": [801, 541],
    "language": "eng",
    "page_segmentation_mode": 3,
    "normalization": "Unicode NFC; collapse all whitespace; preserve case and punctuation",
    "domain": "nominal rows 4..84 and columns 3..57 of the 89x61 material grid",
    "references": ["annotation-resampled-source", "digital-texture-nominal-uv-crop"],
    "invalid_pixels": "white; included in image and OCR comparisons",
    "rejected_or_failed_hypothesis": "empty text; count all reference characters as deletions",
    "reference_limitation": "OCR outputs, not human transcripts; not official benchmark CER",
}
OCR_ENVIRONMENT = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "OMP_THREAD_LIMIT": "2"}


def normalized_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def codepoint_edit_distance(first: str, second: str) -> int:
    """Exact unit-cost Levenshtein distance using Python integer bit vectors."""
    if len(first) > len(second):
        first, second = second, first

    length = len(first)

    if not length:
        return len(second)

    equality_masks = {}

    for index, character in enumerate(first):
        equality_masks[character] = equality_masks.get(character, 0) | (1 << index)

    mask = (1 << length) - 1
    highest = 1 << (length - 1)
    positive = mask
    negative = 0
    distance = length

    for character in second:
        equality = equality_masks.get(character, 0)
        vertical = equality | negative
        horizontal = (((equality & positive) + positive) ^ positive) | equality
        positive_horizontal = negative | ~(horizontal | positive)
        negative_horizontal = positive & horizontal

        if positive_horizontal & highest:
            distance += 1
        elif negative_horizontal & highest:
            distance -= 1

        positive_horizontal = (positive_horizontal << 1) | 1
        negative_horizontal <<= 1
        positive = (negative_horizontal | ~(vertical | positive_horizontal)) & mask
        negative = positive_horizontal & vertical & mask

    return distance


def text_agreement(reference: str, hypothesis: str) -> dict:
    reference = normalized_text(reference)
    hypothesis = normalized_text(hypothesis)
    distance = codepoint_edit_distance(reference, hypothesis)
    return {
        "edit_distance": distance,
        "reference_codepoints": len(reference),
        "hypothesis_codepoints": len(hypothesis),
        "character_error_rate": (
            distance / len(reference)
            if reference
            else (0.0 if not hypothesis else None)
        ),
    }


def ocr_engine_receipt() -> dict:
    executable = shutil.which("tesseract")

    if executable is None:
        raise RuntimeError("Tesseract is unavailable; OCR evaluation cannot run")

    executable = str(Path(executable).resolve())
    version = subprocess.run(
        [executable, "--version"],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
        env=OCR_ENVIRONMENT,
    )
    languages = subprocess.run(
        [executable, "--list-langs"],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
        env=OCR_ENVIRONMENT,
    )
    match = re.search(r'in "([^"]+)"', languages.stdout)

    if match is None or "eng" not in languages.stdout.splitlines():
        raise RuntimeError("Tesseract English language data could not be pinned")

    language_path = Path(match.group(1)) / "eng.traineddata"
    return {
        "executable": executable,
        "executable_sha256": file_sha256(executable),
        "version": version.stdout.splitlines()[0],
        "language_path": str(language_path.resolve()),
        "language_sha256": file_sha256(language_path),
        "page_segmentation_mode": 3,
        "omp_thread_limit": 2,
        "role": "evaluation only; no OCR model trains or supervises the detector",
    }


def ocr_image(path: str | Path, engine: dict) -> str:
    command = [
        engine["executable"],
        str(Path(path).resolve()),
        "stdout",
        "--tessdata-dir",
        str(Path(engine["language_path"]).parent),
        "-l",
        "eng",
        "--psm",
        "3",
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
        env=OCR_ENVIRONMENT,
    )
    return normalized_text(result.stdout)


def digital_texture_reference(
    texture: np.ndarray, output_hw: tuple[int, int]
) -> np.ndarray:
    row, column = np.meshgrid(
        np.linspace(4 / 88, 84 / 88, output_hw[0]),
        np.linspace(3 / 60, 57 / 60, output_hw[1]),
        indexing="ij",
    )
    # This is a declared nominal material-UV crop, not an official UV-map score.
    xy = np.stack((column, row), axis=-1) * texture.shape[1::-1] - 0.5
    valid = np.ones(output_hw, dtype=bool)
    backward = BackwardMap(
        xy, valid, valid.astype(float), {"method": "nominal-texture-uv-crop"}
    )
    return resample(texture, backward).image


def summarize_text_records(records: list[dict], methods: tuple[str, ...]) -> dict:
    summary = {}

    for method in methods:
        selected = [record for record in records if record["method"] == method]
        result = {
            "captures": len(selected),
            "successful_ocr_images": sum(
                record["status"] == "ok" for record in selected
            ),
            "rejected_or_failed_captures": sum(
                record["status"] != "ok" for record in selected
            ),
        }

        for reference in ("annotation", "digital"):
            comparisons = [record[reference] for record in selected]
            total_characters = sum(item["reference_codepoints"] for item in comparisons)
            total_distance = sum(item["edit_distance"] for item in comparisons)
            result[reference + "_reference"] = {
                "total_reference_codepoints": total_characters,
                "total_edit_distance": total_distance,
                "pooled_character_error_rate_all_captures": (
                    total_distance / total_characters if total_characters else None
                ),
                "empty_reference_captures": sum(
                    not item["reference_codepoints"] for item in comparisons
                ),
            }

        for field in ("ms_ssim_annotation", "ms_ssim_digital"):
            values = [
                record[field] for record in selected if record.get(field) is not None
            ]
            result["mean_successful_" + field] = (
                float(np.mean(values)) if values else None
            )

        summary[method] = result

    return summary
