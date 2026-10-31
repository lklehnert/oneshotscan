"""Fixed geometry, disjoint assets and source-frame bookkeeping for paired RGB."""

from types import SimpleNamespace

import numpy as np
import pytest

from oneshotscan.data.counterfactual_rgb import (
    CounterfactualPairs,
    analysis_frame,
    inverse_frame_points,
    replace_page_appearance,
    transform_points,
)


def fake_training_pages():
    v, u = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    visible = (u >= 8) & (u <= 55) & (v >= 8) & (v <= 55)
    uv = np.stack(((u - 8) / 47, (v - 8) / 47), -1).astype(np.float32)
    uv[~visible] = np.nan
    photo = np.full((64, 64, 3), 0.2, dtype=np.float32)
    photo[visible] = 0.9
    photo[visible & (v % 6 < 2)] = 0.1
    blank = np.full_like(photo, 0.2)
    blank[visible] = 0.9
    vv, uu = np.meshgrid(np.linspace(0, 1, 13), np.linspace(0, 1, 9), indexing="ij")
    xy = np.stack((8 + 47 * uu, 8 + 47 * vv), -1).astype(np.float32)
    xyz = np.stack((uu * 0.21, vv * 0.297, np.zeros_like(uu)), -1).astype(np.float32)
    entries = []
    samples = []

    for source in ("doc3d", "uvdoc-raw"):
        for index in range(4):
            entries.append(
                {
                    "id": f"{source}-{index}",
                    "source_dataset": source,
                    "split": "train",
                    "native_rgb_hw": [48, 64],
                }
            )
            samples.append(
                {
                    "rgb": np.rint(photo * 255).astype(np.uint8),
                    "blank": np.rint(blank * 255).astype(np.uint8),
                    "visible": visible.copy(),
                    "material_uv": uv.copy(),
                    "xy": xy.copy(),
                    "xyz": xyz.copy(),
                }
            )

    texture_a = np.full((32, 24, 3), [0.1, 0.6, 0.9], dtype=np.float32)
    texture_b = np.full((32, 24, 3), [0.8, 0.2, 0.1], dtype=np.float32)
    return SimpleNamespace(
        entries=entries,
        samples=samples,
        texture_pixels=[texture_a, texture_b],
        __len__=lambda: len(entries),
    )


def test_letterbox_affine_uses_pixel_centers_and_has_an_exact_inverse():
    photo = np.full((48, 64, 3), 0.6, dtype=np.float32)
    image, affine = analysis_frame(photo, 128)
    assert image.shape == (128, 128, 3)
    expected = np.array([[2, 0, 0.5], [0, 2, 16.5]])
    np.testing.assert_allclose(affine, expected)
    points = np.array([[0, 0], [63, 47], [15.35, 19.8]])
    restored = inverse_frame_points(transform_points(points, affine), affine)
    np.testing.assert_allclose(restored, points, atol=1e-13)


def test_native_proportion_repair_does_not_use_page_dimensions():
    square_cache = np.full((64, 64, 3), 0.7, dtype=np.float32)
    _, affine = analysis_frame(square_cache, 128, physical_hw=(48, 64))
    np.testing.assert_allclose(affine, [[2, 0, 0.5], [0, 1.5, 16.25]])


@pytest.mark.parametrize("index", [0, 4])
def test_intervention_changes_appearance_but_preserves_control_pose_and_labels(index):
    pages = fake_training_pages()
    pairs = CounterfactualPairs(pages, edge=128, grid_hw=(13, 9))
    natural = pairs.pair(index, 81, intervene=False)
    swapped = pairs.pair(index, 81, intervene=True)
    repeated = pairs.pair(index, 81, intervene=True)
    np.testing.assert_array_equal(natural["xy_unit"], swapped["xy_unit"])
    assert natural["log_aspect"] == swapped["log_aspect"]
    np.testing.assert_array_equal(swapped["rgb"], repeated["rgb"])
    assert swapped["rgb"].shape == (2, 3, 128, 128)
    assert np.abs(natural["rgb"] - swapped["rgb"]).max() > 0.05
    assert np.isfinite(swapped["rgb"]).all()
    assert 0 <= swapped["rgb"].min() <= swapped["rgb"].max() <= 1
    assert swapped["xy_unit"].min() > 0
    assert swapped["xy_unit"].max() < 1


def test_replacement_changes_no_background_pixels_and_requires_visible_uv():
    pages = fake_training_pages()
    sample = pages.samples[0]
    photo = sample["rgb"].astype(np.float32) / 255
    illumination = sample["blank"].astype(np.float32) / 255
    changed = replace_page_appearance(
        photo,
        sample["visible"],
        sample["material_uv"],
        pages.texture_pixels[0],
        illumination,
    )
    np.testing.assert_array_equal(
        changed[~sample["visible"]], photo[~sample["visible"]]
    )
    invalid = sample["material_uv"].copy()
    invalid[20, 20] = np.nan

    with pytest.raises(ValueError, match="visible UV"):
        replace_page_appearance(
            photo, sample["visible"], invalid, pages.texture_pixels[0], illumination
        )


def test_validation_or_unapproved_source_assets_are_rejected():
    pages = fake_training_pages()
    pages.entries[0]["split"] = "validation"

    with pytest.raises(ValueError, match="training split"):
        CounterfactualPairs(pages)

    pages.entries[0]["split"] = "train"
    pages.entries[0]["source_dataset"] = "external"

    with pytest.raises(ValueError, match="only Doc3D and UVDoc"):
        CounterfactualPairs(pages)


def test_pose_and_appearance_streams_leave_pages_rng_and_source_arrays_unchanged():
    pages = fake_training_pages()
    original = pages.samples[0]["rgb"].copy()
    pairs = CounterfactualPairs(pages, edge=128, grid_hw=(13, 9))
    pairs.pair(0, 3, intervene=True)
    np.testing.assert_array_equal(pages.samples[0]["rgb"], original)
    first = pairs.rng(0, 3, 1).random(5)
    pairs.rng(0, 3, 2).random(100)
    np.testing.assert_array_equal(first, pairs.rng(0, 3, 1).random(5))
