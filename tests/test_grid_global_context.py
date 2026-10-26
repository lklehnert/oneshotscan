from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from oneshotscan.geometry.compact_grid import (
    CompactGridConfig,
    CompactGridNet,
    GlobalGridHead,
    GRID_HW,
    SCHEMA,
    compact_grid_loss,
    load_compact_grid,
)


def config():
    return CompactGridConfig(width=8, detail=True, global_context=True)


def test_global_context_starts_with_exactly_the_existing_local_prediction():
    torch.manual_seed(131)
    local = CompactGridNet(replace(config(), global_context=False)).eval()
    global_model = CompactGridNet(config()).eval()
    result = global_model.load_state_dict(local.state_dict(), strict=False)
    image = torch.rand(2, 4, 256, 256)

    assert set(result.missing_keys) == {
        "global_head.hidden.weight",
        "global_head.hidden.bias",
        "global_head.output.weight",
        "global_head.output.bias",
    }
    assert result.unexpected_keys == []

    with torch.no_grad():
        for first, second in zip(local(image), global_model(image), strict=True):
            torch.testing.assert_close(first, second, rtol=0, atol=0)

    assert global_model.global_head.pool.kernel_size == 4
    assert CompactGridNet().global_head is None
    assert (
        sum(
            parameter.numel()
            for parameter in CompactGridNet(
                CompactGridConfig(width=48, detail=True, global_context=True)
            ).parameters()
        )
        < 1_000_000
    )


def test_a_single_context_bin_can_change_distant_grid_locations():
    head = GlobalGridHead(1, 256).eval()

    with torch.no_grad():
        head.hidden.weight.zero_()
        head.hidden.bias.zero_()
        head.hidden.weight[0, 0] = 1
        head.output.weight.zero_()
        head.output.bias.zero_()
        head.output.weight[:, 0] = 1

    blank = torch.zeros(1, 1, 16, 16)
    marked = blank.clone()
    marked[:, :, :4, :4] = 1
    baseline = head(blank)
    changed = head(marked)

    assert baseline.shape == (1, 5, *GRID_HW)
    torch.testing.assert_close(baseline, torch.zeros_like(baseline), rtol=0, atol=0)
    # Bilinear interpolation can round a constant field by one float32 ULP.
    torch.testing.assert_close(changed, torch.ones_like(changed), rtol=0, atol=2e-7)


def loss_backward(device):
    torch.manual_seed(37)
    model = CompactGridNet(config()).to(device)
    image = torch.rand(2, 4, 256, 256, device=device)
    target_xy = model.nominal.expand(2, -1, -1, -1) + 0.02
    target_shape = torch.full((2, 3, *GRID_HW), 0.1, device=device)
    prediction = model(image)
    loss, _ = compact_grid_loss(prediction, target_xy, target_shape)
    loss.backward()

    assert torch.isfinite(loss)
    assert torch.isfinite(model.global_head.output.weight.grad).all()
    assert model.global_head.output.weight.grad.abs().sum() > 0
    assert model.xy_head.weight.grad.abs().sum() > 0

    # After the zero-initialized output learns, gradients must reach the
    # global hidden layer and the shared image encoder as well.
    model.zero_grad(set_to_none=True)

    with torch.no_grad():
        model.global_head.output.weight.fill_(0.001)

    loss, _ = compact_grid_loss(model(image), target_xy, target_shape)
    loss.backward()

    assert model.global_head.hidden.weight.grad.abs().sum() > 0
    assert torch.isfinite(model.stem[0].weight.grad).all()
    assert model.stem[0].weight.grad.abs().sum() > 0


def test_both_local_and_global_paths_receive_loss_gradients():
    loss_backward("cpu")


def test_global_context_backward_is_deterministic_on_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")

    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        loss_backward("cuda")
    finally:
        torch.use_deterministic_algorithms(previous)


def test_global_context_configuration_round_trips_and_old_fields_are_optional(tmp_path):
    for enabled in (False, True):
        model_config = replace(config(), global_context=enabled)
        model = CompactGridNet(model_config).eval()
        payload = {
            "schema": SCHEMA,
            "config": model_config.to_dict(),
            "state_dict": model.state_dict(),
            "metadata": {"role": "numerical checkpoint contract"},
        }

        if not enabled:
            payload["config"].pop("global_context")

        path = tmp_path / f"global-{enabled}.pt"
        torch.save(payload, path)
        recovered, _ = load_compact_grid(path)
        assert recovered.config == model_config
        image = torch.rand(1, 4, 256, 256)

        with torch.no_grad():
            for actual, expected in zip(recovered(image), model(image), strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    with pytest.raises(ValueError, match="boolean"):
        replace(config(), global_context=1)

    with pytest.raises(ValueError, match="divisible by 64"):
        replace(config(), input_size=144)

    assert CompactGridConfig(input_size=144).input_size == 144


def test_global_context_onnx_preserves_nonzero_local_and_global_predictions(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    from oneshotscan.deployment.runtime import StageInputs, export_stage

    model = CompactGridNet(config()).eval()

    with torch.no_grad():
        model.global_head.output.weight.normal_(0, 0.01)
        model.xy_head.weight.normal_(0, 0.01)
        model.shape_head.weight.normal_(0, 0.01)

    stage = StageInputs(
        "global-context-grid",
        model,
        (torch.rand(1, 4, 256, 256),),
        ("page_rgb_mask",),
        ("xy", "shape"),
    )
    report = export_stage(stage, tmp_path / "global-grid.onnx")

    assert report["parity"]["result"] == "pass"
    assert report["parity"]["atol"] == 2e-4
    assert "AveragePool" in report["operators"]
    assert "Gemm" in report["operators"]
