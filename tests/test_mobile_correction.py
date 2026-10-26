from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oneshotscan.deployment.runtime import StageInputs, export_stage, model_resources
from oneshotscan.lighting.illumination_model import to_srgb
from oneshotscan.lighting.mobile_correction import (
    MobileCorrectionConfig,
    MobileCorrectionNet,
    load_mobile_checkpoint,
    save_mobile_checkpoint,
)
from oneshotscan.lighting.mobile_correction_training import rotate_batch


def inputs(height=32, width=40, device="cpu"):
    generator = torch.Generator().manual_seed(193)
    image = torch.rand(1, 3, height, width, generator=generator).to(device)
    prior = torch.full_like(image, 0.35)
    support = torch.ones(1, 1, height, width, device=device)
    geometry = torch.zeros(1, 8, height, width, device=device)
    geometry[:, 2] = 1
    coefficients = torch.zeros(1, 3, 9, device=device)
    coefficients[:, :, 0] = 1.8
    return image, prior, support, geometry, coefficients


def model():
    return MobileCorrectionNet(MobileCorrectionConfig(width=8, detail_width=4))


@pytest.mark.parametrize("shape", [(32, 40), (41, 33)])
def test_initial_field_is_the_prior_without_generated_texture(shape):
    network = model().eval()
    values = inputs(*shape)
    output = network(*values)

    assert output.shape == values[0].shape
    torch.testing.assert_close(output, to_srgb(values[1]), rtol=0, atol=0)
    assert torch.isfinite(output).all()

    with pytest.raises(ValueError, match="geometry and RGB SH"):
        network(*values[:-1], torch.zeros(1, 9))


def test_geometry_and_lighting_condition_the_field_after_head_initialization():
    torch.manual_seed(193)
    network = model().eval()

    with torch.no_grad():
        network.coarse_head.weight.fill_(0.001)
        network.detail_head.weight.fill_(0.001)

    values = list(inputs())
    values[3].requires_grad_()
    values[4].requires_grad_()
    network(*values).mean().backward()

    assert values[3].grad.abs().sum() > 0
    assert values[4].grad.abs().sum() > 0
    assert network.detail_head.weight.grad.abs().sum() > 0
    assert network.coarse_head.weight.grad.abs().sum() > 0


def test_checkpoint_and_configuration_are_explicit_and_strict(tmp_path):
    network = model().eval()
    path = tmp_path / "mobile.pt"
    save_mobile_checkpoint(path, network, {"role": "numerical checkpoint fixture"})
    recovered, metadata = load_mobile_checkpoint(path)
    values = inputs()
    torch.testing.assert_close(network(*values), recovered(*values), rtol=0, atol=0)

    assert metadata["role"] == "numerical checkpoint fixture"
    assert not path.with_suffix(".tmp").exists()

    for changed in ({"width": True}, {"width": 12}, {"detail_width": 0}):
        with pytest.raises(ValueError, match="Invalid mobile"):
            replace(network.config, **changed)

    torch.save({"schema": "another-model"}, path)

    with pytest.raises(ValueError, match="mobile geometry/SH"):
        load_mobile_checkpoint(path)


def test_joint_quarter_turns_preserve_material_frame_components_and_alignment():
    image = torch.arange(24).reshape(1, 1, 4, 6)
    geometry = torch.cat((image, image + 100), dim=1)
    batch = {"image": image, "valid": image[:, 0] > 4, "geometry": geometry}
    rotated = rotate_batch(batch, 1)

    torch.testing.assert_close(rotated["image"], torch.rot90(image, 1, (-2, -1)))
    torch.testing.assert_close(rotated["geometry"][:, :1], rotated["image"])
    torch.testing.assert_close(rotated["geometry"][:, 1:], rotated["image"] + 100)
    assert torch.equal(rotated["valid"], rotated["image"][:, 0] > 4)
    assert rotate_batch(batch, 0) is batch
    assert torch.equal(batch["image"], image)


def test_native_detail_work_has_a_bounded_arithmetic_cost():
    network = MobileCorrectionNet().eval()
    report = model_resources(
        StageInputs("mobile", network, inputs(1200, 848), (), ("field",))
    )

    assert report["parameters"] < 150_000
    assert report["conv_linear_macs"] < 1_000_000_000
    assert report["output_shapes"] == [[1, 3, 1200, 848]]


@pytest.mark.parametrize("shape", [(32, 40), (40, 32)])
def test_continuous_field_exports_in_both_orientations(tmp_path, shape):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    network = model().eval()

    with torch.no_grad():
        network.coarse_head.weight.fill_(0.001)
        network.detail_head.weight.fill_(0.001)

    stage = StageInputs(
        "mobile",
        network,
        inputs(*shape),
        ("image", "prior", "support", "geometry", "coefficients"),
        ("field",),
    )
    report = export_stage(stage, tmp_path / "mobile.onnx")

    assert report["parity"]["result"] == "pass"
    assert not report["phone_delegate_validated"]


def test_cuda_backward_preserves_deterministic_training_contract():
    if not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")

    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        torch.manual_seed(193)
        network = model().cuda()
        output = network(*inputs(device="cuda"))
        loss = (output - 0.7).square().mean()
        loss.backward()

        assert torch.isfinite(loss)
        assert torch.isfinite(network.detail_head.weight.grad).all()
        assert network.detail_head.weight.grad.abs().sum() > 0
    finally:
        torch.use_deterministic_algorithms(previous)
