import numpy as np
import pytest

from oneshotscan.geometry.equivariant_grid import (
    align_chart,
    consensus,
    inverse_image_transform,
    transformed_predictions,
    uv_lattice,
)


@pytest.mark.parametrize("turns", range(4))
@pytest.mark.parametrize("mirror", [False, True])
def test_coordinate_transform_inverts_actual_pixel_transform(turns, mirror):
    h, w = 19, 13
    original = np.arange(h * w).reshape(h, w)
    image = np.rot90(original, turns)
    if mirror:
        image = image[:, ::-1]
    y, x = np.indices(image.shape)
    restored = inverse_image_transform(np.stack([x, y], -1), (h, w), turns, mirror)
    assert np.array_equal(
        original[restored[..., 1].astype(int), restored[..., 0].astype(int)], image
    )


def test_consensus_aligns_predicted_charts_not_reference():
    anchor = uv_lattice((9, 7)) * [90, 120] + [15, 23]
    for turns in range(4):
        for mirror in (False, True):
            transformed = np.rot90(anchor, turns)
            if mirror:
                transformed = transformed[:, ::-1]
            aligned, _, error = align_chart(transformed, anchor, reflected=mirror)
            assert np.allclose(aligned, anchor)
            assert error < 1e-10
    assert np.allclose(
        consensus({"a": anchor, "b": anchor + 2}, ["a", "b"]), anchor + 1
    )
    with pytest.raises(ValueError):
        consensus({"a": anchor}, ["a"], reduction="oracle")


def test_d4_identity_predictor_is_exact_and_never_sees_labels():
    class Predictor:
        def predict_frame(self, photo):
            h, w = photo.shape[:2]
            return {"xy": uv_lattice((9, 7)) * [w - 1, h - 1]}

    grids, records = transformed_predictions(Predictor(), np.zeros((37, 21, 3)))
    assert len(grids) == len(records) == 8
    for xy in grids.values():
        assert np.allclose(xy, grids["r0"])
