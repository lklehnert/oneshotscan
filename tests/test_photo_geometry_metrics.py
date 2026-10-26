import numpy as np
import pytest

from oneshotscan.geometry.interpolation import BackwardMap
from oneshotscan.evaluation.photo_geometry_metrics import (
    material_line_metrics,
    summarize_material_lines,
)


def field(size=101):
    row, column = np.mgrid[:size, :size]
    return np.stack((column, row), axis=-1).astype(np.float32)


def backward(xy):
    valid = np.ones(xy.shape[:2], dtype=bool)
    return BackwardMap(xy, valid, valid.astype(np.float32), {})


def test_matched_source_map_has_straight_material_lines():
    source = field()
    report = material_line_metrics(backward(source), source)

    for direction in ("horizontal", "vertical"):
        scores = report[direction]
        assert scores["point_coverage"] == 1
        assert scores["usable_lines"] == 9
        assert scores["axis_std_mean"] < 1e-6
        assert scores["detrended_rms_mean"] < 1e-6

    assert not report["official_uvdoc_raster_line_metric"]


def test_wrong_curved_map_produces_curvature_and_density_independent_units():
    reports = []

    for size in (101, 201):
        source = field(size)
        warped = source.copy()
        x, y = source[..., 0], source[..., 1]
        warped[..., 1] += (
            0.06
            * (size - 1)
            * np.sin(2 * np.pi * x / (size - 1))
            * np.sin(np.pi * y / (size - 1))
        )
        reports.append(material_line_metrics(backward(warped), source))

    first, second = [report["horizontal"]["detrended_rms_mean"] for report in reports]
    assert first > 10
    assert first == pytest.approx(second, rel=0.003)
    assert all(report["horizontal"]["point_coverage"] == 1 for report in reports)


def test_linear_shear_is_tilt_without_residual_curvature():
    source = field()
    warped = source.copy()
    warped[..., 1] += 0.03 * (source[..., 0] - 50)
    report = material_line_metrics(backward(warped), source)

    assert report["horizontal"]["axis_std_mean"] > 1
    assert report["horizontal"]["detrended_rms_mean"] < 1e-4


def test_failures_and_missing_lines_are_not_reported_as_perfect_geometry():
    source = field()
    predicted = backward(source)
    predicted.valid[:] = False
    report = material_line_metrics(predicted, source)
    summary = summarize_material_lines(
        [
            {"status": "ok", "material_lines": report},
            {"status": "rejected"},
        ]
    )

    assert report["horizontal"]["point_coverage"] == 0
    assert report["horizontal"]["detrended_rms_mean"] is None
    assert summary["rejected_captures"] == 1
    assert summary["horizontal"]["captures_with_usable_lines"] == 0
    assert summary["horizontal"]["curvature_rms_median"] is None

    with pytest.raises(ValueError, match="finite annotated"):
        material_line_metrics(predicted, source[..., 0])
