import numpy as np
import pytest

from oneshotscan.geometry.conformal_flatten import (
    flatten_surface,
    rectangle_gauge,
    structured_triangles,
)


def fixture_page(height=19, width=15, *, curved=False):
    u, v = np.meshgrid(np.linspace(0, 0.7, width), np.linspace(0, 1, height))

    if curved:
        radius = 0.6
        xyz = np.stack(
            (radius * np.sin(u / radius), v, radius * (1 - np.cos(u / radius))),
            axis=-1,
        )
    else:
        xyz = np.stack((u, v, 0.3 * u - 0.2 * v), axis=-1)
        horizontal = np.array([1, 0, 0.3])
        vertical = np.cross(np.array([0, 1, -0.2]), horizontal)
        vertical = np.cross(horizontal, vertical)
        vertical /= np.linalg.norm(vertical)
        xyz = u[..., None] * horizontal / np.linalg.norm(horizontal)
        xyz += v[..., None] * vertical

    truth = np.stack((u / 0.7, v), axis=-1)
    corners = np.array([0, width - 1, height * width - 1, (height - 1) * width])
    return xyz.reshape(-1, 3), truth.reshape(-1, 2), corners


@pytest.mark.parametrize("curved", [False, True])
def test_intrinsic_flattening_recovers_developable_rectangle(curved):
    xyz, truth, corners = fixture_page(curved=curved)
    chart, diagnostics = flatten_surface(
        xyz, structured_triangles((19, 15)), corners[[0, 2]]
    )
    normalized, gauge = rectangle_gauge(chart, corners)
    assert diagnostics["nonpositive_face_fraction"] == 0
    assert diagnostics["global_overlap_checked"] is False
    np.testing.assert_allclose(normalized, truth, atol=1e-8)
    expected_aspect = 0.7

    if curved:
        step = 0.7 / 14
        expected_aspect *= np.sin(step / (2 * 0.6)) / (step / (2 * 0.6))

    assert abs(gauge["aspect_width_over_height"] - expected_aspect) < 1e-8


def test_flattening_is_invariant_to_rigid_surface_motion():
    xyz, _, corners = fixture_page(curved=True)
    triangles = structured_triangles((19, 15))
    first, _ = flatten_surface(xyz, triangles, corners[[0, 2]])
    axis, _ = np.linalg.qr(np.array([[0.1, 2, 3], [4, 0.2, 6], [7, 8, 0.3]]))
    second, _ = flatten_surface(xyz @ axis + [4, 2, -3], triangles, corners[[0, 2]])
    np.testing.assert_allclose(first, second, atol=1e-8)


@pytest.mark.parametrize("fault", ["nan", "bad_face", "duplicate_anchor", "collapse"])
def test_invalid_surface_is_rejected(fault):
    xyz, _, corners = fixture_page()
    triangles = structured_triangles((19, 15))
    anchors = corners[[0, 2]]

    if fault == "nan":
        xyz[0, 0] = np.nan
    elif fault == "bad_face":
        triangles[0, 0] = len(xyz)
    elif fault == "duplicate_anchor":
        anchors[1] = anchors[0]
    else:
        xyz[1] = xyz[0]

    with pytest.raises(ValueError):
        flatten_surface(xyz, triangles, anchors)
