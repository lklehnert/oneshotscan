"""Geometry, color and disk-isolation contracts for the v4 quality research."""

import numpy as np
from PIL import Image
import pytest

from oneshotscan.data.io import read_rgb, write_rgb
from oneshotscan.lighting.illumination import srgb_to_linear
from research.raw_v4_followup.interior import coons_boundary, lattice, transfer
from research.raw_v4_followup.light import (
    GATED_ARM,
    NEW_ARMS,
    lighting_variants,
    projected_paper,
)
from scripts.relight_raw_v4 import relight


def test_coons_extension_interpolates_all_boundaries():
    field = np.random.default_rng(714).normal(size=(15, 11, 2))
    extension = coons_boundary(field)
    np.testing.assert_allclose(extension[[0, -1]], field[[0, -1]], atol=1e-14)
    np.testing.assert_allclose(extension[:, [0, -1]], field[:, [0, -1]], atol=1e-14)


@pytest.mark.parametrize("projective", [False, True])
def test_only_interior_displacement_transfers(projective):
    uv = lattice((19, 13))
    anchor = uv * [180, 220] + [24, 20]
    donor = anchor.copy()
    donor[..., 0] += 5 * np.sin(np.pi * uv[..., 0]) * np.sin(np.pi * uv[..., 1])
    donor += [12, -7]

    corrected, result = transfer(anchor, donor, (270, 240), projective=projective)
    assert result["accepted"]
    np.testing.assert_array_equal(corrected[[0, -1]], anchor[[0, -1]])
    np.testing.assert_array_equal(corrected[:, [0, -1]], anchor[:, [0, -1]])
    np.testing.assert_allclose(corrected[9, 6] - anchor[9, 6], [2.5, 0], atol=1e-5)


def test_projective_arm_removes_pure_corner_gauge_change():
    anchor = lattice((19, 13)) * [180, 220] + [24, 20]
    donor = (anchor + [10, 6]) / (1 + 0.0009 * anchor[..., :1])

    corrected, result = transfer(anchor, donor, (270, 240), projective=True)
    assert result["accepted"]
    np.testing.assert_allclose(corrected, anchor, atol=2e-5, rtol=0)


def test_bad_donors_return_exact_v4_map():
    anchor = lattice((11, 11)) * [180, 220] + [24, 20]
    overstrong = anchor.copy()
    uv = lattice(anchor.shape[:2])
    overstrong[..., 0] += 30 * np.sin(np.pi * uv[..., 0]) * np.sin(np.pi * uv[..., 1])
    for donor in (None, np.rot90(anchor, 1), overstrong):
        corrected, result = transfer(anchor, donor, (270, 240))
        assert not result["accepted"]
        np.testing.assert_array_equal(corrected, anchor)


def field():
    image = np.full((100, 120, 3), 0.62, dtype=np.float32)
    image[:, :50, :] *= 0.6
    image[49:52, 15:22] = [0.25, 0.09, 0.18]
    image[20, 53] = [1.0, 0.5, 0.9]
    valid = np.ones(image.shape[:2], bool)
    valid[:8, :6] = False
    image[~valid] = 1
    return image, valid


def test_neutral_gain_preserves_channels_protects_bright_pixels_and_respects_masks():
    image, valid = field()
    paper = np.ones_like(valid)
    paper[-7:, -13:] = False
    original = image.copy()
    result = lighting_variants(image, valid, paper)

    for name in NEW_ARMS:
        corrected = result[name].image
        gain = result[name].gain
        assert gain.max() > 1.5
        assert ((gain >= 1) & (gain <= 3)).all()
        np.testing.assert_array_equal(
            corrected[~(paper & valid)], image[~(paper & valid)]
        )
        np.testing.assert_array_equal(corrected[20, 53], image[20, 53])
        np.testing.assert_allclose(
            srgb_to_linear(corrected),
            srgb_to_linear(image) * gain[..., None],
            atol=4e-7,
        )
        assert not (
            (np.rint(corrected.max(axis=-1) * 255) == 255)
            & (image.max(axis=-1) < 254.5 / 255)
        ).any()

    np.testing.assert_array_equal(image, original)


def test_no_paper_support_is_exact_identity():
    image, valid = field()
    for variant in lighting_variants(image, valid, np.zeros_like(valid)).values():
        np.testing.assert_array_equal(variant.image, image)
        assert (variant.gain == 1).all()


def test_gated_mode_protects_bright_paper_and_runs_on_dim_paper():
    image = np.full((80, 100, 3), 0.93, dtype=np.float32)
    image[20:23, 25:70] = 0.32
    valid = np.ones(image.shape[:2], dtype=bool)
    bright = lighting_variants(image, valid)
    np.testing.assert_array_equal(bright[GATED_ARM].image, image)

    dim = lighting_variants(image * 0.6, valid)
    assert dim[GATED_ARM].gain.max() > 1.5
    np.testing.assert_array_equal(dim[GATED_ARM].image, dim["neutral-smoothed"].image)


def test_projected_paper_does_not_declare_outside_photo_valid():
    mask = np.full((31, 35), 255, dtype=np.uint8)
    mask[:, :7] = 0
    grid = lattice((2, 2)) * [35, 30] + [-1, 0]
    projected = projected_paper(mask, grid, (31, 36), tile_rows=7)
    assert not projected[:, :8].any()
    assert projected[:, 8:].all()


def test_relighter_writes_separate_files_and_refuses_overwrite(tmp_path):
    scan = tmp_path / "scan"
    scan.mkdir()
    image, valid = field()
    write_rgb(scan / "scan.png", image)
    Image.fromarray(valid.astype(np.uint8) * 255).save(scan / "valid.png")
    before = {f.name: f.read_bytes() for f in scan.iterdir()}

    output = tmp_path / "corrected"
    relight(scan, output, "neutral-smoothed")
    after = {f.name: f.read_bytes() for f in scan.iterdir()}
    assert before == after
    assert {f.name for f in output.iterdir()} == {
        "corrected.png",
        "gain.npz",
        "lighting.json",
    }
    np.testing.assert_array_equal(read_rgb(output / "corrected.png")[~valid], 1)

    with pytest.raises(FileExistsError):
        relight(scan, output, "neutral-smoothed")
