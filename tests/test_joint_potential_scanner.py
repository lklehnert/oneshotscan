"""RGB-only native-axis scaling and exact source resampling for both decoders."""

import numpy as np
import pytest
import torch

from oneshotscan.geometry.joint_discrete_map import grid_edges
from oneshotscan.geometry.joint_potentials import JointPotentialConfig, quantize_targets
from oneshotscan.geometry.resample import resample
from oneshotscan.pipeline.joint_potential_scanner import JointPotentialScanner


class PlanarPotentialModel:
    def __init__(self):
        self.config = JointPotentialConfig(image_edge=32, grid_hw=(5, 7), candidates=2)
        v, u = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 7), indexing="ij")
        self.points = torch.tensor(
            np.stack((0.1 + 0.8 * u, 0.1 + 0.8 * v), axis=-1).reshape(1, -1, 2),
            dtype=torch.float32,
        )

    def __call__(self, image):
        assert image.shape == (1, 3, 32, 32)
        labels, offsets = quantize_targets(self.points, self.config)
        logits = torch.full((1, 35, 256), -30.0)
        logits.scatter_(2, labels[..., None], 30.0)
        subcells = torch.zeros((1, 35, 256, 2))
        subcells.scatter_(
            2, labels[..., None, None].expand(-1, -1, 1, 2), offsets[:, :, None]
        )
        edges = grid_edges(self.config.grid_hw)
        displacements = self.points[:, edges[:, 1]] - self.points[:, edges[:, 0]]
        return (
            logits,
            subcells,
            displacements,
            torch.tensor([np.log(1.5)], dtype=torch.float32),
        )


@pytest.mark.parametrize("joint", [False, True])
def test_full_rgb_pipeline_scales_native_axes_and_replays_original_pixels(
    tmp_path, monkeypatch, joint
):
    import oneshotscan.pipeline.joint_potential_scanner as implementation

    model = PlanarPotentialModel()
    monkeypatch.setattr(
        implementation, "load_model", lambda *args, **kwargs: (model, {"step": 7})
    )
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"synthetic loader fixture")
    rng = np.random.default_rng(29)
    photo = rng.random((180, 320, 3), dtype=np.float32)
    scanner = JointPotentialScanner(
        checkpoint, joint=joint, iterations=2, maximum_output_edge=256
    )
    result = scanner.scan(photo)
    expected = model.points[0].numpy().reshape(5, 7, 2) * [319, 179]
    np.testing.assert_allclose(result["grid"]["xy"], expected, atol=3e-5)
    replay = resample(photo, result["restoration"].backward)
    np.testing.assert_array_equal(replay.image, result["restoration"].result.image)
    assert result["diagnostics"]["uses_learned_weights"] is True
    assert result["diagnostics"]["timing_ms"]["total"] > 0
    assert result["diagnostics"]["joint_solver"]["selected_non_top_unary_fraction"] == 0
    assert result["aspect"]["width_over_height"] == pytest.approx(1.5)
    assert (
        result["restoration"].corrected.shape
        == result["restoration"].result.image.shape
    )
    assert result["geometry_parameters"]["retained_source_candidates"].shape == (
        35,
        2,
        2,
    )


def test_invalid_decode_budget_fails_before_checkpoint_access():
    with pytest.raises(ValueError, match="positive iteration"):
        JointPotentialScanner("must-not-load.pt", iterations=0)
