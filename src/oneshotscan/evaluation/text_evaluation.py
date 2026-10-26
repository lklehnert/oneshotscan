"""Frozen OCR agreement on original document pixels, with explicit references."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata

import numpy as np

from oneshotscan.markers.benchmark_assets import file_sha256, verify_benchmark_freeze
from oneshotscan.data.io import (
    load_sample,
    read_manifest,
    read_rgb,
    write_json,
    write_rgb,
)
from oneshotscan.geometry.interpolation import (
    BackwardMap,
    dense_backward_map,
    four_corner_map,
)
from oneshotscan.geometry.grid import GridSpec, resize_points
from oneshotscan.evaluation.metrics import ms_ssim
from oneshotscan.geometry.resample import resample
from oneshotscan.markers.uv_evaluation import METHODS, _predicted_maps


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


def evaluate_uv_text(
    freeze_path: str | Path,
    lock_path: str | Path,
    index_path: str | Path,
    manifest_path: str | Path,
    raw_directory: str | Path,
    prediction_directory: str | Path,
    output_directory: str | Path,
    *,
    allow_test: bool = False,
    resume: bool = False,
) -> dict:
    """Score one fixed INT8 pipeline; all rejected maps remain in the OCR denominator."""
    if not allow_test:
        raise ValueError("Text evaluation requires explicit frozen-test opt-in")

    freeze = verify_benchmark_freeze(freeze_path, lock_path, index_path)
    engine = ocr_engine_receipt()

    if (
        freeze.get("text_evaluation") != FROZEN_OCR
        or freeze.get("ocr_engine") != engine
    ):
        raise ValueError(
            "OCR engine or evaluation settings differ from the pre-test freeze"
        )

    manifest = Path(manifest_path)
    root = manifest.parent
    raw = Path(raw_directory)
    predictions = Path(prediction_directory)
    output = Path(output_directory)
    entries = read_manifest(manifest)
    metrics_path = predictions / "metrics.json"
    evidence = json.loads(metrics_path.read_text())["summary"]

    if (
        len(entries) != 50
        or any(
            entry["split"] != "test" or entry["source_dataset"] != "uvdoc-benchmark"
            for entry in entries
        )
        or evidence.get("split") != "test"
        or evidence.get("manifest_sha256") != file_sha256(manifest)
        or evidence.get("model_checkpoint_sha256") != freeze["assets"]["detector.pt"]
        or evidence.get("integer_artifact_sha256")
        != freeze["assets"]["detector.int8.tflite"]
        or evidence.get("input_framing", {}).get("input_frame") != "uvdoc-canvas"
        or evidence.get("direction_mode") != "macro-tps"
    ):
        raise ValueError(
            "OCR evaluation requires the frozen INT8 benchmark predictions"
        )

    protocol = {
        "freeze_sha256": file_sha256(freeze_path),
        "manifest_sha256": file_sha256(manifest),
        "prediction_report_sha256": file_sha256(metrics_path),
        "settings": FROZEN_OCR,
        "engine": engine,
    }

    if output.exists():
        protocol_path = output / "protocol.json"

        if (
            not resume
            or not protocol_path.is_file()
            or json.loads(protocol_path.read_text()) != protocol
        ):
            raise FileExistsError(
                "Text output needs a fresh directory or identical-protocol resume"
            )
    else:
        output.mkdir(parents=True)
        write_json(output / "protocol.json", protocol)

    output_hw = tuple(FROZEN_OCR["output_hw"])
    records = []

    for entry in entries:
        identifier = entry["id"]
        record_path = output / "records" / (identifier + ".json")

        if resume and record_path.is_file():
            completed = json.loads(record_path.read_text())
            records.extend(completed["methods"])
            continue

        sample = load_sample(root / entry["path"])
        source_path = root / "native/samples/rgb" / (identifier + ".png")

        if file_sha256(source_path) != file_sha256(raw / "img" / (identifier + ".png")):
            raise ValueError("Benchmark source PNG was modified before OCR evaluation")

        source = read_rgb(source_path)
        directory = output / "images" / identifier
        directory.mkdir(parents=True, exist_ok=True)
        texture = read_rgb(raw / "texture_sample" / (identifier + ".png"))
        digital = digital_texture_reference(texture, output_hw)
        rows = np.asarray(sample.metadata["selected_rows"])
        columns = np.asarray(sample.metadata["selected_cols"])

        with np.load(
            root / "dense_annotations" / (identifier + ".npz"), allow_pickle=False
        ) as arrays:
            truth = arrays["xy"][rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]

        truth = resize_points(truth, (512, 512), source.shape[:2])
        annotation_map = dense_backward_map(
            GridSpec(*truth.shape[:2]), truth.reshape(-1, 2), output_hw
        )
        annotation_image = resample(source, annotation_map).image
        digital_path = directory / "digital-reference.png"
        annotation_path = directory / "annotation-reference.png"
        write_rgb(digital_path, digital)
        write_rgb(annotation_path, annotation_image)
        digital_text = ocr_image(digital_path, engine)
        annotation_text = ocr_image(annotation_path, engine)

        with np.load(
            predictions / "predictions" / (identifier + ".npz"), allow_pickle=False
        ) as arrays:
            cached = {key: arrays[key].copy() for key in arrays.files}

        maps, failures = _predicted_maps(source, sample, cached, output_hw)
        corners = truth[[0, 0, -1, -1], [0, -1, -1, 0]]

        try:
            maps["oracle-corner-homography"] = four_corner_map(corners, output_hw)
        except ValueError as error:
            failures["oracle-corner-homography"] = str(error)

        maps["dense-annotation-oracle"] = annotation_map
        capture_records = []

        for method in (*METHODS, "dense-annotation-oracle"):
            record = {"id": identifier, "method": method, "status": "rejected"}
            hypothesis = ""

            if method in failures:
                record["reason"] = failures[method]
            else:
                try:
                    restored = resample(source, maps[method])
                    image_path = directory / (method + ".png")
                    write_rgb(image_path, restored.image)
                    hypothesis = (
                        annotation_text
                        if method == "dense-annotation-oracle"
                        else ocr_image(image_path, engine)
                    )
                    record.update(
                        status="ok",
                        valid_fraction=float(restored.valid.mean()),
                        ms_ssim_annotation=ms_ssim(restored.image, annotation_image),
                        ms_ssim_digital=ms_ssim(restored.image, digital),
                        resampled_png_sha256=file_sha256(image_path),
                    )
                except (ValueError, subprocess.SubprocessError) as error:
                    hypothesis = ""
                    record.update(status="failed", reason=str(error))

            record.update(
                hypothesis=hypothesis,
                annotation=text_agreement(annotation_text, hypothesis),
                digital=text_agreement(digital_text, hypothesis),
            )
            capture_records.append(record)

        write_json(
            record_path,
            {
                "id": identifier,
                "source_png_sha256": file_sha256(source_path),
                "prediction_cache_sha256": file_sha256(
                    predictions / "predictions" / (identifier + ".npz")
                ),
                "annotation_reference_text": annotation_text,
                "digital_reference_text": digital_text,
                "methods": capture_records,
            },
        )
        records.extend(capture_records)
        print(f"Frozen OCR capture {identifier} complete", flush=True)

    summary = summarize_text_records(records, (*METHODS, "dense-annotation-oracle"))
    report = {**protocol, "summary": summary, "per_sample": records}
    write_json(output / "text-report.json", report)
    return summary
