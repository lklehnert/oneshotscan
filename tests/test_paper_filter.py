from dataclasses import replace

import numpy as np
from PIL import Image
import pytest

from oneshotscan.geometry.interpolation import BackwardMap
from oneshotscan.markers.marker_graph import uv_paper_mask
from oneshotscan.pipeline.restoration import save_restoration
from oneshotscan.geometry.resample import (
    bilinear_samples,
    masked_bilinear_samples,
    resample,
)
from test_page_extent import page_fixture, restore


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


@pytest.mark.parametrize("filter_name", ["bilinear", "anisotropic"])
def test_all_four_page_edges_sample_paper_only_and_keep_content(filter_name, tmp_path):
    source, marker, graph, rows, columns = page_fixture()
    mask = uv_paper_mask(marker)
    source[:] = [1, 0, 1]
    source[mask] = [0.2, 0.5, 0.8]
    # Include distinct content on the first and last visible paper pixels.
    source[20, 30:70] = [0, 0, 0]
    source[100, 30:70] = [0, 0, 0]
    source[30:90, 20] = [0, 0, 0]
    source[30:90, 80] = [0, 0, 0]
    first = restore(source, marker, graph, rows, columns, filter_name=filter_name)
    changed_background = source.copy()
    changed_background[~mask] = [0, 1, 0]
    second = restore(
        changed_background, marker, graph, rows, columns, filter_name=filter_name
    )

    np.testing.assert_array_equal(first.result.image, second.result.image)
    assert first.result.valid.all()
    assert first.diagnostics["observed_paper_footprint_coverage"] == 1
    assert first.diagnostics["boundary_guard_native_px"] == 1

    for edge in (
        first.result.image[0],
        first.result.image[-1],
        first.result.image[:, 0],
        first.result.image[:, -1],
    ):
        assert (edge.mean(axis=-1) < 0.1).any()

    save_restoration(tmp_path / "scan", first)

    with np.load(tmp_path / "scan/backward-map.npz") as arrays:
        reconstructed_map = BackwardMap(
            arrays["xy"], arrays["valid"], arrays["support"], {}, arrays["source_mask"]
        )

    reproduced = resample(source, reconstructed_map, filter_name=filter_name)
    expected = np.rint(reproduced.image * 255).astype(np.uint8)
    np.testing.assert_array_equal(
        np.asarray(Image.open(tmp_path / "scan/restored.png")), expected
    )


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
