from dataclasses import replace

import numpy as np
from PIL import Image
import pytest

from oneshotscan.geometry.interpolation import BackwardMap
from oneshotscan.pipeline.restoration import save_restoration
from oneshotscan.geometry.resample import (
    bilinear_samples,
    masked_bilinear_samples,
    resample,
)
from oneshotscan.geometry.rgb_rectification import rgb_backward_map
from oneshotscan.pipeline.restoration import Restoration
from test_rgb_rectification import page


def test_masked_bilinear_excludes_background_without_discarding_edge_content():
    source = np.zeros((8, 8, 3), dtype=np.float32)
    source[:] = [1, 0, 1]
    mask = np.zeros((8, 8), dtype=bool)
    mask[2:6, 2:6] = True
    source[mask] = [0.2, 0.5, 0.8]
    xy = np.array([[1.7, 2.5], [5.4, 4.2], [0, 0], [3, 3]])
    actual, valid = masked_bilinear_samples(source, xy, mask)
    plain, _ = bilinear_samples(source, xy)

    np.testing.assert_allclose(actual[[0, 1, 3]], [[0.2, 0.5, 0.8]] * 3)
    np.testing.assert_array_equal(valid, [True, True, False, True])
    assert np.max(np.abs(plain[0] - actual[0])) > 0.1

    with pytest.raises(ValueError, match="Source mask"):
        masked_bilinear_samples(source, xy, mask.astype(float))


def test_without_source_support_legacy_sampling_remains_identical():
    source = np.random.default_rng(12).random((16, 16, 3), dtype=np.float32)
    y, x = np.mgrid[:8, :8]
    xy = np.stack((2 + 1.3 * x, 2 + 1.3 * y), axis=-1)
    mask = np.ones((8, 8), dtype=bool)
    backward = BackwardMap(xy, mask, mask.astype(float), {})
    plain = resample(source, backward)
    supported = resample(source, replace(backward, source_mask=np.ones((16, 16), bool)))

    np.testing.assert_array_equal(plain.image, supported.image)


def test_uncertainty_ring_clamps_to_real_edge_pixels_but_large_gaps_stay_invalid():
    mask = np.zeros((12, 12), dtype=bool)
    mask[3:9, 3:9] = True
    source = np.ones((12, 12, 3), dtype=np.float32)
    source[mask] = [0.1, 0.3, 0.7]
    xy = np.array([[2, 4], [2, 2], [0, 0], [10.5, 4]])
    sampled, valid = masked_bilinear_samples(source, xy, mask)

    np.testing.assert_array_equal(valid, [True, True, False, False])
    np.testing.assert_allclose(sampled[:2], [[0.1, 0.3, 0.7]] * 2)


@pytest.mark.parametrize("filter_name", ["bilinear", "anisotropic"])
def test_all_four_page_edges_sample_paper_only_and_keep_content(filter_name, tmp_path):
    source, boundary, grid = page()
    mask = boundary["mask"]
    source[:] = [1, 0, 1]
    source[mask] = [0.2, 0.5, 0.8]
    source[20, 30:120] = 0
    source[180, 30:120] = 0
    source[30:170, 20] = 0
    source[30:170, 130] = 0
    backward = rgb_backward_map(boundary, grid, (321, 221))
    first = resample(source, backward, filter_name=filter_name)
    changed = source.copy()
    changed[~mask] = [0, 1, 0]
    second = resample(changed, backward, filter_name=filter_name)

    np.testing.assert_array_equal(first.image, second.image)
    assert first.valid.all()
    assert backward.diagnostics["predicted_mask_footprint_coverage"] == 1

    for edge in (
        first.image[0],
        first.image[-1],
        first.image[:, 0],
        first.image[:, -1],
    ):
        assert (edge.mean(axis=-1) < 0.1).any()

    restored = Restoration(first, backward, grid.reshape(-1, 2), backward.diagnostics)
    save_restoration(tmp_path / "scan", restored)

    with np.load(tmp_path / "scan/backward-map.npz") as arrays:
        replay_map = BackwardMap(
            arrays["xy"], arrays["valid"], arrays["support"], {}, arrays["source_mask"]
        )

    replay = resample(source, replay_map, filter_name=filter_name)
    expected = np.rint(replay.image * 255).astype(np.uint8)
    np.testing.assert_array_equal(
        np.asarray(Image.open(tmp_path / "scan/restored.png")), expected
    )
