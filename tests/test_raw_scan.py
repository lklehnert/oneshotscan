"""Geometry-only scanner contracts; fixtures are numerical, not training data."""

from types import SimpleNamespace

import numpy as np
import pytest

from oneshotscan.cli import parser
from oneshotscan.pipeline.raw_scan import (
    RawScanner,
    analysis_crop,
    check_grid,
    output_size,
    render_raw,
    sample_grid,
    save_raw_scan,
    source_digest,
)


def grid(height=11, width=9):
    u, v = np.meshgrid(np.linspace(0, width - 1, 4), np.linspace(0, height - 1, 5))
    return np.stack([u, v], axis=-1)


def test_identity_preserves_unstructured_rgb_and_shadows_exactly():
    photo = np.random.default_rng(412).random((11, 9, 3), dtype=np.float32)
    image, valid = render_raw(photo, grid(), photo.shape[:2], tile_rows=3)
    np.testing.assert_allclose(image, photo, atol=1e-7)
    assert valid.all()


def test_fractional_samples_are_original_pixel_bilinear_not_opencv_table():
    photo = np.random.default_rng(1).random((11, 9, 3), dtype=np.float32)
    xy = grid() * 0.8 + [0.123, 0.231]
    image, valid = render_raw(photo, xy, (17, 13), tile_rows=2)
    u, v = np.meshgrid(np.linspace(0, 1, 13), np.linspace(0, 1, 17))
    location = np.stack([u * 6.4 + 0.123, v * 8 + 0.231], axis=-1)
    left, top = np.floor(location).astype(int).transpose(2, 0, 1)
    a, b = (location - np.floor(location)).transpose(2, 0, 1)
    expected = (
        photo[top, left] * ((1 - a) * (1 - b))[..., None]
        + photo[top, left + 1] * (a * (1 - b))[..., None]
        + photo[top + 1, left] * ((1 - a) * b)[..., None]
        + photo[top + 1, left + 1] * (a * b)[..., None]
    )
    np.testing.assert_allclose(image, expected, atol=1e-7)
    assert valid.all()


def test_missing_photo_support_is_masked_not_inpainted_or_border_repeated():
    photo = np.full((11, 9, 3), 0.25, dtype=np.float32)
    image, valid = render_raw(photo, grid() + [-1, 0], (11, 9))
    assert not valid[:, 0].any()
    assert valid[:, 1:].all()
    assert (image[:, 0] == 1).all()
    assert (image[:, 1:] == 0.25).all()


@pytest.mark.parametrize("kind", ["nan", "fold", "mirror", "collapse"])
def test_invalid_grids_are_rejected(kind):
    xy = grid()
    if kind == "nan":
        xy[1, 1] = np.nan
    elif kind == "fold":
        xy[2, 2] = xy[2, 0]
    elif kind == "mirror":
        xy = xy[:, ::-1]
    else:
        xy[:] = 0
    with pytest.raises(ValueError):
        check_grid(xy)


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
def test_analysis_rotation_is_composed_before_only_source_sample(rotate):
    photo = np.random.default_rng(3).random((41, 33, 3), dtype=np.float32)
    scanner = object.__new__(RawScanner)
    scanner.predictor = SimpleNamespace(
        predict_frame=lambda image: {"xy": grid(*image.shape[:2])},
        checkpoint_sha256="unit-test-no-weights",
    )
    result = scanner.scan(photo, rotate=rotate, long_edge=41)
    np.testing.assert_allclose(
        result["image"], np.rot90(photo, rotate // 90), atol=1e-7
    )
    assert result["valid"].all()
    assert result["diagnostics"]["source_sha256"] == source_digest(photo)


def test_serialized_grid_replays_the_lossless_scan(tmp_path):
    scanner = object.__new__(RawScanner)
    scanner.predictor = SimpleNamespace(
        predict_frame=lambda image: {"xy": grid(*image.shape[:2]) * 0.9},
        checkpoint_sha256="unit-test-no-weights",
    )
    photo = np.random.default_rng(4).random((45, 32, 3), dtype=np.float32)
    result = scanner.scan(photo, long_edge=70)
    target = tmp_path / "scan"
    save_raw_scan(target, result)
    with np.load(target / "backward-map.npz", allow_pickle=False) as data:
        replay, mask = render_raw(photo, data["xy"], tuple(data["output_hw"]))
    np.testing.assert_array_equal(replay, result["image"])
    np.testing.assert_array_equal(mask, result["valid"])
    with pytest.raises(FileExistsError):
        save_raw_scan(target, result)


def test_aspect_is_explicit_and_not_silently_fixed_to_a4():
    assert output_size(grid(101, 51), 101) == (101, 51)
    assert output_size(grid(), 101, 2) == (51, 101)
    for bad in (0, np.nan, -1, np.inf):
        with pytest.raises(ValueError):
            output_size(grid(), 100, bad)


def test_raw_cli_default_and_research_escape_hatch():
    args = parser().parse_args(["scan", "--image", "photo.jpg", "--output", "result"])
    assert args.backend == "raw"
    assert args.quality == "balanced"
    assert not args.refine_boundary
    assert args.long_edge == 2400
    assert args.device == "auto"
    assert args.aspect_ratio is None
    assert args.rotate == 0
    assert args.crop == "none"


def test_analysis_crop_keeps_context_and_no_detection_is_not_a_rejection():
    photo = np.full((300, 220, 3), 0.1, np.float32)
    photo[65:240, 55:170] = 0.8
    box, reason = analysis_crop(photo, "auto")
    l, t, r, b = box
    assert l < 55 and t < 65 and r > 169 and b > 239
    assert l > 0 and t > 0 and r < 220 and b < 300
    assert "5%" in reason
    box, _ = analysis_crop(np.full_like(photo, 0.5), "auto")
    assert box == (0, 0, 220, 300)
    with pytest.raises(ValueError):
        analysis_crop(photo, "oracle")


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
def test_analysis_crop_offset_then_rotation_composition(monkeypatch, rotate):
    import oneshotscan.pipeline.raw_scan as module

    photo = np.random.default_rng(7).random((41, 33, 3), dtype=np.float32)
    rotated = np.rot90(photo, rotate // 90)
    box = (3, 5, rotated.shape[1] - 4, rotated.shape[0] - 6)
    monkeypatch.setattr(module, "analysis_crop", lambda image, mode: (box, "fixture"))
    scanner = object.__new__(RawScanner)
    scanner.predictor = SimpleNamespace(
        predict_frame=lambda image: {"xy": grid(*image.shape[:2])},
        checkpoint_sha256="unit-test-no-weights",
    )
    l, t, r, b = box
    expected = rotated[t:b, l:r]
    result = scanner.scan(photo, rotate=rotate, long_edge=64)
    # Output_size has a lower bound of 32, so choose an explicit analytic resize
    # of the crop using the same endpoint convention, without using its grid.
    h, w = result["image"].shape[:2]
    u, v = np.meshgrid(
        np.linspace(0, expected.shape[1] - 1, w),
        np.linspace(0, expected.shape[0] - 1, h),
    )
    from oneshotscan.geometry.resample import bilinear_samples

    target, _ = bilinear_samples(expected, np.stack([u, v], -1))
    np.testing.assert_allclose(result["image"], target, atol=1e-7)


def test_endpoint_alignment_agrees_with_published_torch_interpolation():
    torch = pytest.importorskip("torch")
    xy = grid() + np.random.default_rng(2).normal(0, 0.01, (5, 4, 2))
    u, v = np.meshgrid(np.linspace(0, 1, 23), np.linspace(0, 1, 31))
    ours = sample_grid(xy, np.stack([u, v], axis=-1))
    reference = (
        torch.nn.functional.interpolate(
            torch.from_numpy(xy.transpose(2, 0, 1))[None],
            size=(31, 23),
            mode="bilinear",
            align_corners=True,
        )[0]
        .numpy()
        .transpose(1, 2, 0)
    )
    np.testing.assert_allclose(ours, reference, atol=1e-12)
