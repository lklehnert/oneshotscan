import numpy as np
import pytest

from oneshotscan.roi.folds import (
    fold_importance_target,
    project_fold_angles,
    surface_fold_angles,
)


def surface(size=65, angle=0):
    row, column = np.meshgrid(
        np.linspace(0, 1, size), np.linspace(0, 1, size), indexing="ij"
    )
    offset = np.maximum(column - 0.5, 0)
    x = column + (np.cos(angle) - 1) * offset
    z = np.sin(angle) * offset
    xyz = np.stack((x, row, z), axis=-1)
    return xyz, np.stack((column, row), axis=-1).astype(np.float32)


def test_fold_angles_are_zero_on_a_rigidly_transformed_plane():
    xyz, _ = surface()
    rotation, _ = np.linalg.qr(np.random.default_rng(11).normal(size=(3, 3)))
    transformed = xyz @ rotation * 7.3 + np.array([4, -9, 2])

    assert surface_fold_angles(transformed).max() < 1e-10


def test_normal_changes_localize_a_fold_and_ignore_the_silhouette():
    xyz, uv = surface(angle=np.deg2rad(60))
    angles = surface_fold_angles(xyz)
    mask = np.ones(uv.shape[:2], dtype=bool)
    mask[:4] = False
    projected = project_fold_angles(xyz, uv, mask)
    target, valid = fold_importance_target(uv, mask, mask, xyz)

    assert angles[:, 30:35].max() > np.deg2rad(25)
    assert angles[:, :20].max() < 1e-7
    assert (projected[~mask] == 0).all()
    assert (target[~mask] == 0).all()
    assert (target[mask] > 0).all()
    assert not valid[:6].any()
    assert target[10:55, 30:35].mean() > 100 * target[10:55, 10:20].mean()


def test_planar_perspective_does_not_create_a_false_physical_fold():
    xyz, uv = surface()
    uv[..., 0] = uv[..., 0] / (0.6 + 0.4 * uv[..., 0])
    mask = np.ones(uv.shape[:2], dtype=bool)
    mask[:5] = False
    uv[~mask] = 0
    target, valid = fold_importance_target(uv, mask, mask, xyz)

    assert valid.any()
    np.testing.assert_allclose(target[mask], 1e-4, rtol=0, atol=1e-8)


@pytest.mark.parametrize("invalid", [np.zeros((5, 5, 3)), np.ones((5, 5, 2))])
def test_degenerate_fold_annotations_fail_explicitly(invalid):
    with pytest.raises(ValueError):
        surface_fold_angles(invalid)
