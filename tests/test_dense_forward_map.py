import numpy as np
import pytest
import torch

from oneshotscan.geometry.dense_map import (
    DenseForwardUNet,
    DenseMapConfig,
    load_dense_checkpoint,
    save_dense_checkpoint,
)
from oneshotscan.geometry.forward_map_loss import (
    forward_mapping_loss,
    project_uv_displacement,
    source_jacobian,
)
from oneshotscan.geometry.map_inference import DenseGridPredictor, invert_dense_uv
from oneshotscan.geometry.map_training import create_geometry_model, initialize_geometry


def small_model():
    return DenseForwardUNet(
        DenseMapConfig(input_size=128, grid_rows=13, grid_cols=9, base_channels=16)
    )


def supervision_fixture():
    row, column = torch.meshgrid(
        torch.linspace(0, 1, 128), torch.linspace(0, 1, 128), indexing="ij"
    )
    image_xy = torch.stack((column, row))[None]
    row, column = torch.meshgrid(
        torch.linspace(0, 1, 13), torch.linspace(0, 1, 9), indexing="ij"
    )
    material = torch.stack((column, row))[None]
    shape = torch.cat((material - 0.5, torch.zeros_like(material[:, :1])), 1)
    dense_shape = torch.cat((image_xy - 0.5, torch.zeros_like(image_xy[:, :1])), 1)
    source = material * torch.tensor([600.0, 400.0])[None, :, None, None]
    source = source + torch.tensor([100.0, 50.0])[None, :, None, None]
    batch = {
        "canonical_xy": source.permute(0, 2, 3, 1),
        "canonical_xyz": shape.permute(0, 2, 3, 1),
        "unit_to_photo": torch.tensor([[[600.0, 0, 100], [0, 400, 50], [0, 0, 1]]]),
        "photo_hw": torch.tensor([[640, 960]]),
        "material_uv": image_xy,
        "label_support": torch.ones(1, 1, 128, 128, dtype=torch.bool),
    }
    return batch, torch.cat((image_xy, dense_shape), 1)


def test_forward_field_is_image_aligned_at_full_input_resolution():
    model = small_model().eval()

    with torch.no_grad():
        uv, shape = model(torch.rand(2, 3, 128, 128), torch.ones(2, 1, 128, 128))

    assert uv.shape == (2, 2, 128, 128)
    assert shape.shape == (2, 3, 128, 128)
    torch.testing.assert_close(
        uv, model.image_coordinates.expand_as(uv), rtol=0, atol=0
    )
    torch.testing.assert_close(shape, torch.zeros_like(shape), rtol=0, atol=0)
    assert model.describe_mapping()["classical_inversion_used"] is True
    assert not model.describe_mapping()["coordinate_query_model_used"]


def test_nonzero_forward_head_is_foreground_sensitive_and_background_invariant():
    torch.manual_seed(541)
    model = small_model().eval()
    torch.nn.init.normal_(model.field[0].weight, std=0.003)
    image = torch.rand(1, 3, 128, 128)
    mask = torch.zeros(1, 1, 128, 128)
    mask[..., 12:117, 18:111] = 1

    with torch.no_grad():
        baseline = model.predict_field(image, mask)
        same = model.predict_field(
            image * mask + (1 - mask) * torch.rand_like(image), mask
        )
        changed = model.predict_field(
            image * (1 - mask) + mask * torch.rand_like(image), mask
        )

    torch.testing.assert_close(baseline, same, rtol=0, atol=0)
    assert (baseline - changed).abs().max() > 1e-4


def test_source_jacobian_converts_uv_displacements_in_both_source_axes():
    row, column = torch.meshgrid(
        torch.linspace(0, 1, 13), torch.linspace(0, 1, 9), indexing="ij"
    )
    source = torch.stack((100 + 200 * column - 30 * row, 50 + 40 * column + 150 * row))[
        None
    ]
    jacobian = source_jacobian(source)
    expected = torch.tensor([200.0, 40, -30, 150])[None, :, None, None]
    torch.testing.assert_close(
        jacobian, expected.expand_as(jacobian), atol=2e-4, rtol=1e-6
    )
    delta = torch.ones(1, 2, 13, 9) * 0.01
    converted = project_uv_displacement(delta, jacobian)
    torch.testing.assert_close(
        converted[:, 0], torch.full((1, 13, 9), 1.7), atol=3e-6, rtol=1e-6
    )
    torch.testing.assert_close(
        converted[:, 1], torch.full((1, 13, 9), 1.9), atol=3e-6, rtol=1e-6
    )


def test_source_displacement_objective_and_all_parameter_gradients_are_finite():
    batch, exact = supervision_fixture()
    minimum, minimum_parts = forward_mapping_loss([exact], batch, topology_weight=0.5)
    assert minimum_parts["position_320eq"] == pytest.approx(0.01, abs=1e-5)
    assert minimum_parts["orientation_violation"] == 0
    shifted = exact.clone()
    shifted[:, :2] += 0.01
    shifted.requires_grad_()
    higher, parts = forward_mapping_loss([shifted], batch, topology_weight=0.5)
    higher.backward()
    assert higher > minimum
    assert parts["position_320eq"] > 2
    assert torch.isfinite(shifted.grad).all()
    assert shifted.grad[:, :2].abs().sum() > 0

    model = small_model().train()
    torch.nn.init.normal_(model.field[0].weight, std=0.003)
    image = torch.rand(1, 3, 128, 128, requires_grad=True)
    stages = model.training_predictions(image, torch.ones(1, 1, 128, 128))
    loss, _ = forward_mapping_loss(stages, batch, topology_weight=0.5)
    loss.backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0

    assert torch.isfinite(image.grad).all()
    assert image.grad.abs().sum() > 0


def test_dense_labels_outside_support_do_not_become_background_supervision():
    batch, exact = supervision_fixture()
    batch["label_support"][..., :16, :] = False
    batch["label_support"][..., -16:, :] = False
    batch["label_support"][..., :, :16] = False
    batch["label_support"][..., :, -16:] = False
    baseline, _ = forward_mapping_loss([exact], batch)
    changed = exact.clone()
    unsupported = ~batch["label_support"].expand_as(changed)
    changed[unsupported] = 50
    modified, _ = forward_mapping_loss([changed], batch)
    torch.testing.assert_close(baseline, modified, rtol=0, atol=0)

    batch["label_support"].zero_()

    with pytest.raises(ValueError, match="supported points"):
        forward_mapping_loss([exact], batch)


def test_classical_inversion_recovers_a_known_affine_without_clipping_observations():
    row, column = np.meshgrid(
        np.linspace(0, 1, 64), np.linspace(0, 1, 64), indexing="ij"
    )
    uv = np.stack((0.05 + 0.9 * column, 0.07 + 0.8 * row), axis=-1)
    shape = np.stack((column - 0.5, row - 0.5, np.zeros_like(row)), axis=-1)
    mask = np.ones((64, 64), dtype=bool)
    uv[0, 0] = [-0.2, 0]
    first = invert_dense_uv(uv, shape, mask, (13, 9), maximum_points=1000)
    second = invert_dense_uv(uv, shape, mask, (13, 9), maximum_points=1000)
    material_row, material_column = np.meshgrid(
        np.linspace(0, 1, 13), np.linspace(0, 1, 9), indexing="ij"
    )
    expected = np.stack(
        ((material_column - 0.05) / 0.9, (material_row - 0.07) / 0.8), -1
    )
    np.testing.assert_allclose(first["xy_unit"], expected, rtol=0, atol=2e-4)
    np.testing.assert_array_equal(first["xy_unit"], second["xy_unit"])
    assert first["diagnostics"]["excluded_out_of_material_domain"] == 1
    assert (first["paper_uv"] >= 0).all()
    assert first["diagnostics"]["annotation_inputs"] is False
    assert (
        first["diagnostics"]["raw_mapping_direction"]
        == "source-image XY to material UV"
    )


def test_forward_checkpoint_type_factory_and_native_inference(tmp_path):
    path = tmp_path / "forward.pt"
    model = small_model().eval()
    save_dense_checkpoint(path, model, {"training_sources": ["doc3d", "uvdoc-raw"]})
    restored, metadata = load_dense_checkpoint(path)
    initialized = small_model()
    initialize_geometry(initialized, path)
    assert isinstance(restored, DenseForwardUNet)
    assert metadata["training_sources"] == ["doc3d", "uvdoc-raw"]

    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)
        torch.testing.assert_close(initialized.state_dict()[key], value, rtol=0, atol=0)

    assert isinstance(
        create_geometry_model("unet-forward", input_size=128), DenseForwardUNet
    )

    with pytest.raises(ValueError, match="matching configuration"):
        initialize_geometry(
            create_geometry_model("unet", input_size=128, dense_channels=16), path
        )

    photo = np.full((260, 380, 3), 0.7, dtype=np.float32)
    mask = np.zeros(photo.shape[:2], dtype=bool)
    mask[20:240, 32:350] = True
    prediction = DenseGridPredictor(path).predict(photo, {"mask": mask}, 1.2)
    assert prediction["xy"].shape == (13, 9, 2)
    assert prediction["image_query_xy"].shape[-1] == 2
    assert prediction["predicted_paper_uv"].shape == prediction["image_query_xy"].shape
    assert prediction["diagnostics"]["classical_inversion_used"]
    assert (
        prediction["diagnostics"]["mapping_direction"] == "paper UV to source-photo XY"
    )
    assert not prediction["diagnostics"]["learned_rgb_output"]


def test_nonzero_forward_field_onnx_matches_native_outputs(tmp_path):
    onnx = pytest.importorskip("onnx")
    runtime = pytest.importorskip("onnxruntime")
    model = small_model().eval()
    torch.nn.init.normal_(model.field[0].weight, std=0.003)
    image = torch.rand(1, 3, 128, 128)
    mask = torch.ones(1, 1, 128, 128)
    path = tmp_path / "forward.onnx"
    torch.onnx.export(
        model,
        (image, mask),
        str(path),
        opset_version=17,
        input_names=["rgb", "mask"],
        output_names=["paper_uv", "relative_xyz"],
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(path))
    session = runtime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"rgb": image.numpy(), "mask": mask.numpy()})

    with torch.no_grad():
        expected = model(image, mask)

    for exported, native in zip(actual, expected):
        np.testing.assert_allclose(exported, native.numpy(), rtol=3e-6, atol=3e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_forward_loss_cuda_gradients_are_finite_and_deterministic():
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        model = small_model().cuda().train()
        torch.nn.init.normal_(model.field[0].weight, std=0.003)
        batch, _ = supervision_fixture()
        batch = {key: value.cuda() for key, value in batch.items()}
        image = torch.rand(1, 3, 128, 128, device="cuda")
        mask = torch.ones(1, 1, 128, 128, device="cuda")
        results = []

        for _ in range(2):
            model.zero_grad(set_to_none=True)
            loss, _ = forward_mapping_loss(
                model.training_predictions(image, mask), batch
            )
            loss.backward()
            results.append(
                [parameter.grad.detach().clone() for parameter in model.parameters()]
            )

        for first, second in zip(*results):
            assert torch.isfinite(first).all()
            torch.testing.assert_close(first, second, rtol=0, atol=0)
    finally:
        torch.use_deterministic_algorithms(previous)
