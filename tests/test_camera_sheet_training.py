import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from oneshotscan.evaluation import camera_sheet_training as training
from oneshotscan.geometry.camera_sheet_model import CameraSheetConfig, CameraSheetNet


def material_fixture():
    y, x = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 7), indexing="ij")
    xy = np.stack((100 + x * 400, 50 + y * 500), axis=-1)
    xyz = np.stack((x * 2, y * 3, np.zeros_like(x)), axis=-1)
    return xy, xyz


def test_target_preserves_perimeter_3d_width_and_material_aspect():
    xy, xyz = material_fixture()
    grid, sheet, aspect = training.prepare_target((640, 640), xy, xyz, (17, 13))
    np.testing.assert_allclose(grid[:, 0, 0], 2 * (xy[0, 0] + 0.5) / 640 - 1, atol=1e-7)
    np.testing.assert_allclose(
        grid[:, -1, -1], 2 * (xy[-1, -1] + 0.5) / 640 - 1, atol=1e-7
    )
    torch.testing.assert_close(sheet.mean((-2, -1)), torch.zeros(3), atol=1e-7, rtol=0)
    assert np.exp(aspect) == pytest.approx(2 / 3)


def test_target_rotation_changes_both_3d_and_projected_material_axes():
    xy, xyz = material_fixture()
    xy = np.stack((xy[..., 1], 640 - xy[..., 0]), axis=-1)
    grid, sheet, aspect = training.prepare_target((640, 640), xy, xyz, (17, 13))
    assert np.exp(aspect) == pytest.approx(1.5)
    assert grid[0, 0, 0] < grid[0, 0, -1]
    assert grid[1, 0, 0] < grid[1, -1, 0]
    assert sheet[0, 0, 0] < sheet[0, 0, -1]
    assert sheet[1, 0, 0] < sheet[1, -1, 0]


def test_intrinsic_metric_ignores_rigid_motion_but_detects_stretch():
    _, xyz = material_fixture()
    sheet = torch.from_numpy(xyz).permute(2, 0, 1)[None]
    rotation = torch.tensor([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=sheet.dtype)
    moved = torch.einsum("ij,bjhw->bihw", rotation, sheet) + 4
    torch.testing.assert_close(
        training.metric_tensor(moved), training.metric_tensor(sheet)
    )
    assert (
        training.metric_tensor(sheet * 2) - training.metric_tensor(sheet)
    ).abs().max() > 1


def test_exact_geometry_has_finite_zero_loss_gradients():
    xy, xyz = material_fixture()
    grid, sheet, aspect = training.prepare_target((640, 640), xy, xyz, (17, 13))
    predicted_grid = grid[None].clone().requires_grad_()
    predicted_sheet = sheet[None].clone().requires_grad_()
    predicted_aspect = torch.tensor([aspect], requires_grad=True)
    depth = torch.ones(1, 17, 13, requires_grad=True)
    loss, terms, distances = training.camera_sheet_loss(
        {
            "grid": predicted_grid,
            "sheet": predicted_sheet,
            "log_aspect": predicted_aspect,
            "depth": depth,
        },
        grid[None],
        sheet[None],
        torch.tensor([aspect]),
    )
    loss.backward()
    assert loss == 0
    assert distances.shape == (1, 17, 13)
    assert set(terms) == {
        "reprojection",
        "reprojection_tail",
        "edge",
        "sheet_3d",
        "intrinsic_metric",
        "aspect",
        "camera_depth",
    }

    for tensor in (predicted_grid, predicted_sheet, predicted_aspect, depth):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_fixed_manifest_keeps_four_training_ids_from_each_source(tmp_path, monkeypatch):
    manifest = tmp_path / "full.json"
    manifest.write_text("{}")
    entries = [
        {"id": f"{source}-{index}", "source_dataset": source, "split": "train"}
        for source in ("doc3d", "uvdoc-raw")
        for index in range(6)
    ]
    entries.append(
        {"id": "validation-only", "split": "validation", "source_dataset": "uvdoc-raw"}
    )
    payload = {
        "samples": entries,
        "textures": [{"split": "train"}, {"split": "validation"}],
    }
    monkeypatch.setattr(training, "load_rgb_manifest", lambda _: payload)
    destination = tmp_path / "subset.json"
    training.control_manifest(manifest, destination, 7193)
    subset = json.loads(destination.read_text())
    assert len(subset["samples"]) == 8
    assert all(entry["split"] == "train" for entry in subset["samples"])
    assert len(training.source_groups(subset["samples"])[0]) == 4
    assert len(training.source_groups(subset["samples"])[1]) == 4
    assert subset["textures"] == [{"split": "train"}]

    with pytest.raises(FileExistsError):
        training.control_manifest(manifest, destination, 7193)

    with pytest.raises(ValueError, match="dataset root"):
        training.control_manifest(manifest, tmp_path / "nested/subset.json", 7193)


def test_resume_identity_is_checked_before_any_dataset_access(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    monkeypatch.setattr(
        training,
        "EXPANDED_MANIFEST_SHA256",
        hashlib.sha256(manifest.read_bytes()).hexdigest(),
    )
    output = tmp_path / "trial"
    output.mkdir()
    torch.save({"identity": {"schema": "foreign"}}, output / "last.pt")

    def refuse_dataset(*args, **kwargs):
        raise AssertionError("A changed resume accessed dataset arrays")

    monkeypatch.setattr(training, "RGBPages", refuse_dataset)

    with pytest.raises(ValueError, match="Resume configuration"):
        training.train(manifest, output, device="cpu", resume=True)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA runtime required"
            ),
        ),
    ],
)
def test_checkpoint_replays_next_camera_sheet_optimizer_update(tmp_path, device):
    training.configure_runtime(7193, device)
    config = CameraSheetConfig(
        image_edge=64,
        encoder_width=8,
        latent_width=64,
        decoder_width=16,
        grid_hw=(17, 13),
    )
    model = CameraSheetNet(config).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    generator = np.random.default_rng(7194)
    pages = SimpleNamespace(rng=np.random.default_rng(7193))

    def draw_batch():
        indices = generator.integers(0, 2111, size=2)
        pixels = pages.rng.random((2, 3, 64, 64), dtype=np.float32)
        image = (torch.from_numpy(pixels) + torch.rand(2, 3, 64, 64) * 0.01).to(device)
        grid = torch.rand(2, 2, 17, 13, device=device) * 0.8 - 0.4
        sheet = torch.rand(2, 3, 17, 13, device=device) * 0.1
        aspect = torch.rand(2, device=device) * 0.2
        return indices, image, grid, sheet, aspect

    def update(active_model, active_optimizer, batch):
        _, image, grid, sheet, aspect = batch
        loss, _, _ = training.camera_sheet_loss(
            active_model(image), grid, sheet, aspect
        )
        active_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(active_model.parameters(), 5.0)
        active_optimizer.step()
        return loss.detach()

    update(model, optimizer, draw_batch())
    state = training.checkpoint_state(
        model, optimizer, {"fixture": True}, 1, generator, pages, {"doc3d", "uvdoc"}, 4
    )
    path = tmp_path / "last.pt"
    torch.save(state, path)
    expected_batch = draw_batch()
    expected_loss = update(model, optimizer, expected_batch)
    expected_parameters = {
        name: value.clone() for name, value in model.state_dict().items()
    }
    expected_optimizer = optimizer.state_dict()
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    recovered = CameraSheetNet(CameraSheetConfig(**loaded["config"])).to(device).train()
    recovered.load_state_dict(loaded["model"], strict=True)
    recovered_optimizer = torch.optim.AdamW(recovered.parameters(), lr=0.0003)
    recovered_optimizer.load_state_dict(loaded["optimizer"])
    generator.bit_generator.state = loaded["generator"]
    pages.rng.bit_generator.state = loaded["composition_rng"]
    torch.set_rng_state(loaded["torch_rng"])

    if device == "cuda":
        torch.cuda.set_rng_state_all(loaded["cuda_rng"])

    actual_batch = draw_batch()
    np.testing.assert_array_equal(actual_batch[0], expected_batch[0])

    for actual, expected in zip(actual_batch[1:], expected_batch[1:], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    actual_loss = update(recovered, recovered_optimizer, actual_batch)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)

    for name, value in recovered.state_dict().items():
        torch.testing.assert_close(value, expected_parameters[name], rtol=0, atol=0)

    actual_optimizer = recovered_optimizer.state_dict()
    assert actual_optimizer["param_groups"] == expected_optimizer["param_groups"]

    for index, moments in actual_optimizer["state"].items():
        for name, value in moments.items():
            torch.testing.assert_close(
                value, expected_optimizer["state"][index][name], rtol=0, atol=0
            )
