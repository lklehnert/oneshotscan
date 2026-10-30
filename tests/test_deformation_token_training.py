import numpy as np
import torch

from oneshotscan.evaluation.deformation_token_training import (
    atomic_save,
    canonical_target,
    dictionary_provenance,
    fit_centers,
)
from oneshotscan.geometry.deformation_tokens import chart_basis


def synthetic_target():
    uv = chart_basis((17, 13))[:2].permute(1, 2, 0).numpy()
    xy = (uv + 1) * [80, 100] + [19.5, 29.5]
    xyz = np.dstack(
        ((uv[..., 0] + 1) * 0.1, (uv[..., 1] + 1) * 0.15, np.zeros((17, 13)))
    )
    return xy.astype(np.float32), xyz.astype(np.float32)


def test_target_uses_pixel_centers_and_material_aspect():
    xy, xyz = synthetic_target()
    target, aspect = canonical_target(xy, xyz, (256, 256), grid_hw=(17, 13))
    expected = 2 * (torch.from_numpy(xy).permute(2, 0, 1) + 0.5) / 256 - 1
    torch.testing.assert_close(target, expected)
    np.testing.assert_allclose(np.exp(aspect), 2 / 3, rtol=1e-6)


def test_target_origin_changes_with_photo_rotation():
    xy, xyz = synthetic_target()
    rotated_xy = np.stack((xy[..., 1], 255 - xy[..., 0]), -1)
    target, aspect = canonical_target(rotated_xy, xyz, (256, 256), grid_hw=(17, 13))
    corners = target[:, [0, 0, -1, -1], [0, -1, -1, 0]].T
    assert corners.sum(-1).argmin() == 0
    np.testing.assert_allclose(np.exp(aspect), 1.5, rtol=1e-6)


def test_kmeans_fits_two_clusters_without_scatter():
    vectors = torch.cat((torch.zeros(20, 4), torch.ones(20, 4)))
    centers = fit_centers(vectors, 2, 8, torch.Generator().manual_seed(5))
    assert centers.min() == 0
    assert centers.max() == 1
    assert torch.linalg.vector_norm(centers[0] - centers[1]) == 2


def test_checkpoint_remains_weights_only_loadable(tmp_path):
    path = tmp_path / "last.pt"
    atomic_save(path, {"model": {"tensor": torch.ones(2)}, "step": 1})
    payload = torch.load(path, weights_only=True)
    assert payload["step"] == 1
    assert not path.with_suffix(".pt.tmp").exists()


def test_dictionary_provenance_excludes_unused_tail_candidates():
    entries = [
        {"id": str(index), "geometry_id": f"shape-{index}", "source_dataset": "doc3d"}
        for index in range(5)
    ]
    recorded = dictionary_provenance(entries, sample_count=7, per_capture=3)
    assert recorded["candidate_training_ids"] == ["0", "1", "2", "3", "4"]
    assert recorded["training_ids"] == ["0", "1", "2"]
    assert recorded["training_sources"] == {"doc3d": 3}
