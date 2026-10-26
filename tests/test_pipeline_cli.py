import numpy as np
import pytest

from oneshotscan.geometry.grid import GridSpec, Observation
from oneshotscan.pipeline.restoration import (
    restore_material,
    restore_projected,
    save_restoration,
)
from synthetic_fixture import generate_sample


def test_material_pipeline_resamples_only_original_pixels(tmp_path):
    spec = GridSpec(3, 3)
    source = np.random.default_rng(4).random((64, 64, 3), dtype=np.float32)
    observation = Observation(
        spec, spec.uv() * 63, np.ones(spec.count), index_verified=True
    )
    restored = restore_material(source, observation, (64, 64))
    save_restoration(tmp_path, restored)

    np.testing.assert_allclose(restored.result.image, source, atol=1e-6)
    assert restored.result.valid.all()
    assert not restored.diagnostics["metric_3d_reconstruction"]
    assert not restored.diagnostics["occluded_texture_recovery"]
    assert (tmp_path / "backward-map.npz").is_file()
    assert (tmp_path / "valid.png").is_file()


def test_projected_pipeline_triangulates_and_preserves_metric_aspect():
    spec = GridSpec(3, 3)
    sample = generate_sample(
        7,
        spec,
        image_hw=(128, 128),
        mode="projected",
        occlusion_probability=0.0,
    )

    assert sample.visible.all()

    observation = Observation(spec, sample.xy, np.ones(spec.count), index_verified=True)
    restored = restore_projected(
        sample.source_rgb,
        observation,
        sample.camera,
        sample.projector,
        sample.projector_xy,
        128,
    )

    assert restored.diagnostics["mode"] == "projected"
    assert restored.diagnostics["relative_edge_rmse"] < 0.05
    assert restored.result.valid.mean() > 0.5
    assert restored.diagnostics["coverage"] == "illuminated_grid_patch_only"


def test_projected_pipeline_rejects_missing_depth():
    spec = GridSpec(3, 3)
    sample = generate_sample(7, spec, image_hw=(128, 128), mode="projected")
    confidence = np.ones(spec.count)
    confidence[4] = 0.0
    observation = Observation(spec, sample.xy, confidence, index_verified=True)

    with pytest.raises(ValueError, match="lack reliable depth"):
        restore_projected(
            sample.source_rgb,
            observation,
            sample.camera,
            sample.projector,
            sample.projector_xy,
            128,
        )
