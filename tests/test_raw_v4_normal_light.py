import numpy as np

from oneshotscan.lighting.illumination import linear_to_srgb
from research.raw_v4_methods.intrinsic import render_field
from research.raw_v4_methods.normal_light import fit_normal_fields
from scripts.evaluate_raw_v4_normal_light import normal_grid


def test_slope_fit_separates_facet_lighting_from_planar_trend():
    y, x = np.meshgrid(np.linspace(-1, 1, 144), np.linspace(-1, 1, 144), indexing="ij")
    nx = np.float32(0.56 * np.tanh(23 * (x + 0.19 * y)))
    ny = np.float32(0.25 * np.sin(3 * np.pi * y))
    normals = np.stack((nx, ny, np.sqrt(1 - nx**2 - ny**2)), axis=-1)
    observed = np.float32(0.76 * np.exp(-0.28 + 0.52 * nx + 0.31 * ny + 0.09 * y))
    linear = np.repeat(observed[..., None], 3, axis=-1)
    raw = linear_to_srgb(linear)
    raw[::11, 9:-9] *= 0.35  # Lines of print are not reliable paper seeds.
    support = np.ones(raw.shape[:2], dtype=bool)
    fields, info = fit_normal_fields(raw, support, normals)

    assert info["normal_used"]
    assert np.mean(info["errors"]["normal"]) < np.mean(info["errors"]["plane"])
    unprinted = np.arange(len(raw)) % 11 != 0
    base = render_field(raw, support, fields["plane"]).corrected[unprinted]
    corrected = render_field(raw, support, fields["normal-gated"]).corrected[unprinted]
    assert corrected.std() < base.std() * 0.6


def test_flat_paper_and_bad_grid_match_never_confirm_normal_component():
    raw = np.full((90, 90, 3), 0.45, dtype=np.float32)
    support = np.ones(raw.shape[:2], dtype=bool)
    normals = np.zeros_like(raw)
    normals[..., 2] = 1
    fields, info = fit_normal_fields(raw, support, normals)
    assert not info["normal_used"]
    assert fields["normal-gated"].max() < 1e-5

    x, y = np.meshgrid(np.linspace(0, 89, 3), np.linspace(0, 89, 3))
    points = np.stack((x, y), axis=-1)
    shape = np.stack((x, y, np.zeros_like(x)), axis=-1)
    predicted = {"xy": points, "shape_normalized": shape}
    aligned, error = normal_grid(predicted, points, (90, 90), (90, 90))
    assert error == 0 and np.allclose(aligned, normals)
    assert normal_grid(predicted, points + 8, (90, 90), (90, 90))[0] is None
