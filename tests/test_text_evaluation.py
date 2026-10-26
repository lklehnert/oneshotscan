from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from oneshotscan.evaluation.metrics import edit_distance
from oneshotscan.evaluation.text_evaluation import (
    FROZEN_OCR,
    OCR_ENVIRONMENT,
    codepoint_edit_distance,
    digital_texture_reference,
    evaluate_uv_text,
    normalized_text,
    ocr_engine_receipt,
    ocr_image,
    summarize_text_records,
    text_agreement,
)


def test_bit_vector_distance_matches_dynamic_programming_for_unicode():
    rng = np.random.default_rng(44)
    alphabet = np.array(list("abcé紙🙂"))

    for _ in range(150):
        first = "".join(rng.choice(alphabet, size=rng.integers(0, 70)))
        second = "".join(rng.choice(alphabet, size=rng.integers(0, 70)))
        expected = edit_distance(first, second)

        assert codepoint_edit_distance(first, second) == expected
        assert codepoint_edit_distance(second, first) == expected

    assert codepoint_edit_distance("a" * 10000 + "紙", "a" * 10000 + "🙂") == 1
    assert codepoint_edit_distance("", "🙂紙") == 2


def test_text_normalization_is_explicit_and_preserves_case_and_punctuation():
    assert normalized_text("\n Cafe\u0301\t  紙\u2003🙂  ") == "Café 紙 🙂"
    assert text_agreement("Café 紙", "Cafe\u0301\n紙")["edit_distance"] == 0
    assert text_agreement("A.", "a!")["edit_distance"] == 2
    assert text_agreement("abcd", "")["character_error_rate"] == 1
    assert text_agreement("", "")["character_error_rate"] == 0
    assert text_agreement("", "inserted")["character_error_rate"] is None


def test_rejected_captures_remain_in_pooled_ocr_denominator():
    records = []

    for identifier, reference, hypothesis, status in (
        ("00000", "abcd", "abxd", "ok"),
        ("00001", "xy", "", "failed"),
        ("00002", "", "", "rejected"),
    ):
        records.append(
            {
                "id": identifier,
                "method": "graph",
                "status": status,
                "annotation": text_agreement(reference, hypothesis),
                "digital": text_agreement(reference, hypothesis),
                "ms_ssim_annotation": 0.9 if status == "ok" else None,
                "ms_ssim_digital": 0.8 if status == "ok" else None,
            }
        )

    result = summarize_text_records(records, ("graph",))["graph"]

    assert result["captures"] == 3
    assert result["successful_ocr_images"] == 1
    assert result["rejected_or_failed_captures"] == 2
    assert result["annotation_reference"]["total_reference_codepoints"] == 6
    assert result["annotation_reference"]["total_edit_distance"] == 3
    assert (
        result["annotation_reference"]["pooled_character_error_rate_all_captures"]
        == 0.5
    )
    assert result["annotation_reference"]["empty_reference_captures"] == 1
    assert result["mean_successful_ms_ssim_annotation"] == pytest.approx(0.9)


def test_nominal_digital_reference_uses_declared_interior_uv_and_original_pixels():
    y, x = np.mgrid[:100, :200]
    texture = np.stack((x / 200, y / 100, np.full_like(x, 0.5, dtype=float)), axis=-1)
    original = texture.copy()
    image = digital_texture_reference(texture, (5, 7))

    assert image.shape == (5, 7, 3)
    np.testing.assert_array_equal(texture, original)
    np.testing.assert_allclose(
        image[0, 0], [3 / 60 - 0.5 / 200, 4 / 88 - 0.5 / 100, 0.5], atol=1e-6
    )
    np.testing.assert_allclose(
        image[-1, -1], [57 / 60 - 0.5 / 200, 84 / 88 - 0.5 / 100, 0.5], atol=1e-6
    )


def test_ocr_invocation_uses_argv_and_only_the_frozen_language_settings(
    tmp_path, monkeypatch
):
    seen = {}

    def runner(argv, **kwargs):
        seen.update(argv=argv, options=kwargs)
        return SimpleNamespace(stdout="  Café\n 紙 \t ")

    monkeypatch.setattr("oneshotscan.evaluation.text_evaluation.subprocess.run", runner)
    engine = {
        "executable": "/usr/bin/tesseract",
        "language_path": "/usr/share/tesseract-ocr/5/tessdata/eng.traineddata",
    }
    path = tmp_path / "image;not-a-shell-command.png"
    result = ocr_image(path, engine)

    assert result == "Café 紙"
    assert seen["argv"] == [
        "/usr/bin/tesseract",
        str(path.resolve()),
        "stdout",
        "--tessdata-dir",
        "/usr/share/tesseract-ocr/5/tessdata",
        "-l",
        "eng",
        "--psm",
        "3",
    ]
    assert seen["options"]["env"] == OCR_ENVIRONMENT
    assert not seen["options"].get("shell", False)
    assert seen["options"]["check"]
    assert seen["options"]["timeout"] == 60


def test_ocr_engine_pins_installed_binary_and_language_without_model_training():
    import shutil

    if shutil.which("tesseract") is None:
        pytest.skip("Tesseract is not installed")

    engine = ocr_engine_receipt()

    assert Path(engine["executable"]).is_file()
    assert len(engine["executable_sha256"]) == 64
    assert Path(engine["language_path"]).name == "eng.traineddata"
    assert len(engine["language_sha256"]) == 64
    assert engine["page_segmentation_mode"] == 3
    assert "evaluation only" in engine["role"]
    assert "not human transcripts" in FROZEN_OCR["reference_limitation"]


def test_text_test_opt_in_is_checked_before_files_or_ocr(tmp_path):
    output = tmp_path / "must-not-exist"

    with pytest.raises(ValueError, match="frozen-test opt-in"):
        evaluate_uv_text(
            "absent", "absent", "absent", "absent", "absent", "absent", output
        )

    assert not output.exists()
