"""RGB-only controls for the classical evidence and scanner pipeline."""

import ast
from pathlib import Path

import cv2
import numpy as np
import pytest

from oneshotscan.geometry.heuristic_evidence import extract_page_evidence, rgb_u8
from oneshotscan.geometry.resample import resample_bilinear_tiled
from oneshotscan.pipeline.heuristic_scanner import (
    classical_illumination,
    scan_heuristic,
)


def printed_page(*, landscape=False):
    height, width = (480, 800) if landscape else (700, 520)
    image = np.full((height, width, 3), 35, dtype=np.uint8)
    image[45 : height - 45, 50 : width - 50] = 235

    for row in range(90, height - 60, 36):
        cv2.putText(
            image,
            "Paper geometry and text",
            (68, row),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )

    return image


@pytest.mark.parametrize("landscape", [False, True])
def test_contrast_page_detection_keeps_all_four_margins(landscape):
    image = printed_page(landscape=landscape)
    evidence = extract_page_evidence(image, maximum_edge=800)
    expected = np.array(
        [
            [49.5, 44.5],
            [image.shape[1] - 50.5, 44.5],
            [image.shape[1] - 50.5, image.shape[0] - 45.5],
            [49.5, image.shape[0] - 45.5],
        ]
    )
    np.testing.assert_allclose(evidence.corners, expected, atol=1.5)
    assert evidence.mask[50, 55]
    assert evidence.mask[-51, -56]
    assert not evidence.mask[20, 20]
    assert len(evidence.sides) == 4
    assert len(evidence.traces) >= 3
    assert all(0 < trace.score <= 1 for trace in evidence.traces)
    assert evidence.diagnostics["uses_learned_weights"] is False


def test_native_edge_coordinates_survive_feature_downsampling():
    image = printed_page()
    evidence = extract_page_evidence(image, maximum_edge=350)
    assert evidence.diagnostics["feature_hw"] == [350, 260]
    expected = np.array([[49.5, 44.5], [469.5, 44.5], [469.5, 654.5], [49.5, 654.5]])
    np.testing.assert_allclose(evidence.corners, expected, atol=2.5)


def test_insufficient_boundary_evidence_is_explicit():
    with pytest.raises(ValueError, match="page contour"):
        extract_page_evidence(np.full((250, 300, 3), 128, dtype=np.uint8))


@pytest.mark.parametrize("value", [np.nan, -0.01, 1.01])
def test_invalid_rgb_values_are_rejected(value):
    image = np.full((50, 60, 3), 0.5)
    image[0, 0, 0] = value

    with pytest.raises(ValueError, match="RGB pixels"):
        rgb_u8(image)


@pytest.mark.parametrize("floating", [False, True])
def test_full_scanner_has_exact_native_source_replay(floating):
    image = printed_page()

    if floating:
        image = image.astype(np.float32) / 255 * 0.99783

    original = image.copy()
    result = scan_heuristic(
        image,
        strips=4,
        max_nfev=80,
        focal_seeds=(1.4,),
        maximum_output_edge=800,
    )
    source = image if floating else image.astype(np.float32) / 255
    replay = resample_bilinear_tiled(source, result.backward)
    np.testing.assert_array_equal(replay.image, result.scan)
    np.testing.assert_array_equal(image, original)
    assert result.backward.valid.mean() > 0.98
    assert result.diagnostics["uses_learned_weights"] is False
    assert result.diagnostics["width_over_height"] == pytest.approx(420 / 610, rel=0.02)
    assert result.scan.shape == result.corrected.shape == result.illumination.shape


def test_illumination_correction_preserves_black_ink_and_reduces_shading():
    field = np.linspace(0.4, 0.9, 240)[None, :, None]
    image = np.broadcast_to(field, (180, 240, 3)).copy().astype(np.float32)
    image[60:65, 40:200] = 0
    valid = np.ones(image.shape[:2], dtype=bool)
    illumination, corrected = classical_illumination(image, valid)
    assert np.isfinite(illumination).all()
    assert np.std(corrected[20, :, 0]) < np.std(image[20, :, 0]) / 3
    assert np.max(corrected[60:65, 40:200]) == 0


def test_heuristic_modules_have_no_learned_model_imports():
    root = Path(__file__).resolve().parents[1] / "src/oneshotscan"
    paths = [
        root / "geometry/ribbon_geometry.py",
        root / "geometry/heuristic_evidence.py",
        root / "pipeline/heuristic_scanner.py",
    ]

    for path in paths:
        imports = [
            node.module or ""
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.ImportFrom)
        ]
        assert not any("torch" in name or "training" in name for name in imports)
        assert not any(
            "boundary" in name or "map_inference" in name for name in imports
        )
