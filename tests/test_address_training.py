import numpy as np
import pytest
import torch

from oneshotscan.evaluation.address_training import (
    choose_eight,
    targets_for_composition,
    train,
)
from oneshotscan.geometry.radix_address import load_address_model


def planar_surface():
    y, x = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 2, 7), indexing="ij")
    return np.stack((x, y, np.zeros_like(x)), axis=-1).astype(np.float32)


def test_targets_use_half_pixel_units_and_canonical_material_aspect():
    surface = planar_surface()
    xy = surface[..., :2] * np.array([20, 30]) + np.array([10, 15])
    target, aspect = targets_for_composition(xy, surface, (64, 64), (9, 11))

    np.testing.assert_allclose(target[0, 0], np.array([10.5, 15.5]) / 64)
    np.testing.assert_allclose(target[-1, -1], np.array([50.5, 45.5]) / 64)
    np.testing.assert_allclose(np.exp(aspect), 2)

    rotated_xy = np.stack((xy[..., 1], 63 - xy[..., 0]), axis=-1)
    rotated, rotated_aspect = targets_for_composition(
        rotated_xy, surface, (64, 64), (9, 11)
    )
    np.testing.assert_allclose(np.exp(rotated_aspect), 0.5)
    np.testing.assert_allclose(rotated[0, 0], np.array([15.5, 13.5]) / 64)
    np.testing.assert_allclose(rotated[-1, -1], np.array([45.5, 53.5]) / 64)


def test_eight_capture_selection_is_independent_of_input_order():
    entries = [
        {"source_dataset": source, "id": f"{source}-{index}"}
        for source in ("doc3d", "uvdoc-raw")
        for index in range(6)
    ]
    chosen = choose_eight(entries)

    assert choose_eight(entries[::-1]) == chosen
    assert len(set(chosen)) == 8
    assert sum(capture.startswith("doc3d") for capture in chosen) == 4

    with pytest.raises(ValueError, match="four captures"):
        choose_eight(entries[:3])


@pytest.mark.parametrize("mode", ["radix", "coordinate"])
def test_real_training_resumes_model_optimizer_and_sampler_exactly(tmp_path, mode):
    rng = np.random.default_rng(71)
    images = rng.uniform(0, 1, (2, 64, 64, 3)).astype(np.float32)
    surface = planar_surface()
    xy = surface[..., :2] * np.array([20, 30]) + np.array([10, 15])
    data = tmp_path / "fixed.npz"
    np.savez_compressed(
        data,
        images=images,
        ids=np.array(["training-a", "training-b"]),
        xy_0=xy,
        xy_1=xy,
        xyz_0=surface,
        xyz_1=surface,
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    configuration = dict(
        manifest=manifest,
        fixed_data=data,
        mode=mode,
        edge=64,
        grid_hw=(5, 7),
        channels=16,
        levels=4,
        steps=4,
        batch=2,
        device="cpu",
    )
    direct = train(output=tmp_path / "direct", **configuration)
    partial = train(output=tmp_path / "resumed", stop_after=2, **configuration)
    resumed = train(output=tmp_path / "resumed", resume=True, **configuration)

    assert not partial["complete"]
    assert resumed["complete"]
    assert direct["initial_feature_sha256"] == resumed["initial_feature_sha256"]

    first = load_address_model(tmp_path / "direct/model.pt")
    second = load_address_model(tmp_path / "resumed/model.pt")

    for name, parameter in first.state_dict().items():
        torch.testing.assert_close(parameter, second.state_dict()[name], rtol=0, atol=0)

    assert direct["final_training_minibatch"] == resumed["final_training_minibatch"]

    with pytest.raises(ValueError, match="existing experiment"):
        train(output=tmp_path / "resumed", **configuration)

    changed = {**configuration, "seed": 99}

    with pytest.raises(ValueError, match="identity differs"):
        train(output=tmp_path / "resumed", resume=True, **changed)
