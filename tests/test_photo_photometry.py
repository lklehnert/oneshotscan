from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from oneshotscan.geometry.interpolation import BackwardMap
from oneshotscan.evaluation.photo_photometry import (
    score_photo_photometry,
    summarize_photo_photometry,
)
from oneshotscan.data.rgb_data import RGBPages


def fixture():
    row, column = np.mgrid[:16, :16]
    xy = np.stack((column, row), axis=-1).astype(np.float32)
    valid = np.ones((16, 16), dtype=bool)
    backward = BackwardMap(xy, valid, valid.astype(np.float32), {})
    target = np.full((16, 16, 3), 0.95, dtype=np.float32)
    target[4:8, 4:8] = [0.2, 0.3, 0.5]
    reference = {
        "target_rgb": target,
        "illumination_rgb": np.full_like(target, 0.4),
        "support": valid.copy(),
    }
    return target, backward, reference


def test_correction_errors_measure_print_and_paper_on_identical_support():
    target, backward, reference = fixture()
    report, sampled_target, support = score_photo_photometry(
        target * 0.4, target, backward.valid, backward, reference
    )
    original = report["methods"]["uncorrected"]
    corrected = report["methods"]["corrected"]

    assert report["scored_pixels"] == 256
    assert report["scored_valid_fraction"] == 1
    assert not report["geometry_accuracy_included"]
    assert corrected["all"]["mae"] == 0
    assert original["all"]["mae"] > 0.5
    assert original["ink"]["pixels"] == 16
    assert original["colored_ink"]["pixels"] == 16
    assert original["shadow_paper"]["pixels"] == 240
    np.testing.assert_array_equal(sampled_target, target)
    assert support.all()


def test_reference_support_excludes_incomplete_and_edge_clamped_footprints():
    target, backward, reference = fixture()
    reference["support"][6, 6] = False
    backward.xy[0, 0] = [-0.25, 0]
    backward.xy[0, 1] = [5.5, 5.5]
    source_mask = np.ones((16, 16), dtype=bool)
    source_mask[8, 8] = False
    backward = replace(backward, source_mask=source_mask)
    report, _, selected = score_photo_photometry(
        target, target, backward.valid, backward, reference
    )

    assert not selected[0, 0]
    assert not selected[0, 1]
    assert not selected[6, 6]
    assert not selected[8, 8]
    assert report["scored_pixels"] == 252
    assert report["methods"]["corrected"]["all"]["pixels"] == 252


def test_summary_pools_pixels_and_reports_rejections_separately():
    target, backward, reference = fixture()
    first, _, _ = score_photo_photometry(
        target * 0.5, target, backward.valid, backward, reference
    )
    reference["support"][:] = False
    second, _, _ = score_photo_photometry(
        target, target, backward.valid, backward, reference
    )
    report = summarize_photo_photometry(
        [
            {"status": "ok", "photometry": first},
            {"status": "ok", "photometry": second},
            {"status": "ok"},
            {"status": "rejected"},
        ]
    )

    assert report["accepted_scans"] == 3
    assert report["rejected_scans"] == 1
    assert report["captures_with_reference"] == 2
    assert report["captures_with_scored_pixels"] == 1
    assert report["accepted_without_reference"] == 1
    assert report["scored_pixels"] == 256
    assert (
        report["methods"]["uncorrected"]["all"]["mae"]
        == first["methods"]["uncorrected"]["all"]["mae"]
    )
    assert report["methods"]["corrected"]["shadow_boundary"]["mae"] is None


def test_composition_reference_does_not_change_rgb_or_camera():
    size = 320
    row, column = np.mgrid[:size, :size]
    uv = np.stack((column, row), axis=-1).astype(np.float32) / (size - 1)
    visible = np.zeros((size, size), dtype=bool)
    visible[40:280, 50:270] = True
    dataset = SimpleNamespace(
        split="validation",
        source_warp="none",
        input_hw=(size, size),
        samples=[
            {
                "blank": np.full((size, size, 3), 128, dtype=np.uint8),
                "visible": visible,
                "material_uv": uv,
                "xy": np.array([[[50, 40], [269, 40]], [[50, 279], [269, 279]]]),
            }
        ],
        entries=[{"source_dataset": "uvdoc-raw"}],
        texture_pixels=[np.full((64, 64, 3), 0.6, dtype=np.float32)],
    )
    camera = np.array([[400, 0, 160], [0, 400, 160], [0, 0, 1]], dtype=float)
    original = RGBPages.composition(dataset, 0, intrinsics=camera)
    measured = RGBPages.composition(
        dataset, 0, intrinsics=camera, return_reference=True
    )

    for expected, actual in zip(original, measured[:-1], strict=True):
        np.testing.assert_array_equal(expected, actual)

    image, _, _, _, reference = measured
    selected = reference["support"]
    recovered = 0.97 * image[selected] / reference["illumination_rgb"][selected]
    np.testing.assert_allclose(recovered, reference["target_rgb"][selected], atol=1e-6)
    assert selected.any()
    assert "physical albedo unavailable" in reference["scope"]


def test_invalid_photometry_shapes_are_explicit_errors():
    target, backward, reference = fixture()

    with pytest.raises(ValueError, match="registered RGB"):
        score_photo_photometry(target, target[:8], backward.valid, backward, reference)

    reference["support"] = reference["support"].astype(float)

    with pytest.raises(ValueError, match="boolean support"):
        score_photo_photometry(target, target, backward.valid, backward, reference)
