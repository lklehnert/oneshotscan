import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flatscan.losses import detector_loss, make_targets
from flatscan.model import (
    DetectorConfig,
    TinyGridDetector,
    decode_torch,
    load_checkpoint,
    model_resources,
    save_checkpoint,
)


def small_config(**kwargs):
    return DetectorConfig(
        rows=2,
        cols=2,
        image_size=64,
        feature_channels=8,
        context_dilations=(1, 2),
        **kwargs,
    )


def test_default_detector_budget_and_output_shapes():
    model = TinyGridDetector()
    resources = model_resources(model)

    assert resources["parameters"] < 1_000_000
    assert resources["output_shapes"][0] == [1, 63, 64, 64]
    assert resources["float32_output_bytes"] < 4 * 1024**2
    assert resources["conv_linear_macs"] > 0


def test_subpixel_targets_decode_to_exact_integer_center_convention():
    config = small_config()
    xy = torch.tensor([[[0.0, 0.0], [60.0, 1.0], [1.0, 60.0], [60.0, 60.0]]])
    target = make_targets(xy, torch.ones(1, 4, dtype=torch.bool), config)
    heatmap = torch.full((1, 4, 64), -20.0)
    heatmap.scatter_(-1, target["flat_index"].unsqueeze(-1), 20.0)
    offsets = torch.zeros(1, 4, 2, 64)
    index = target["flat_index"][:, :, None, None].expand(-1, -1, 2, 1)
    offsets.scatter_(-1, index, target["offset"].unsqueeze(-1))
    output = (
        heatmap.reshape(1, 4, 8, 8),
        offsets.reshape(1, 8, 8, 8),
        torch.zeros(1, 4),
        torch.zeros(1, 4, 4),
    )
    decoded = decode_torch(output, config)

    torch.testing.assert_close(decoded["xy"], xy)
    torch.testing.assert_close(decoded["confidence"], torch.full((1, 4), 0.5))


@pytest.mark.parametrize(
    "use_offsets,use_topology", [(True, True), (False, True), (True, False)]
)
def test_loss_is_finite_and_backpropagates_with_ablations(use_offsets, use_topology):
    config = small_config(use_offsets=use_offsets, use_topology=use_topology)
    model = TinyGridDetector(config)
    xy = torch.tensor([[[12.0, 12.0], [48.0, 12.0], [12.0, 48.0], [48.0, 48.0]]])
    target = make_targets(xy, torch.ones(1, 4, dtype=torch.bool), config)
    output = model(torch.rand(1, 3, 64, 64))
    loss, components = detector_loss(output, target, config)
    loss.backward()

    assert torch.isfinite(loss)
    assert all(np.isfinite(value) for value in components.values())
    assert model.heatmap_head.weight.grad is not None
    assert torch.isfinite(model.heatmap_head.weight.grad).all()


def test_fully_missing_targets_do_not_produce_nan_loss():
    config = small_config()
    model = TinyGridDetector(config)
    target = make_targets(
        torch.full((1, 4, 2), float("nan")), torch.zeros(1, 4, dtype=torch.bool), config
    )
    loss, _ = detector_loss(model(torch.zeros(1, 3, 64, 64)), target, config)

    assert torch.isfinite(loss)


def test_checkpoint_round_trip_uses_restricted_weights_loader(tmp_path):
    config = small_config()
    model = TinyGridDetector(config).eval()
    image = torch.rand(1, 3, 64, 64)
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, {"kind": "unit_test"})
    recovered, metadata = load_checkpoint(path)

    assert metadata["kind"] == "unit_test"

    for actual, expected in zip(recovered(image), model(image), strict=True):
        torch.testing.assert_close(actual, expected)


def test_short_optimization_reduces_training_loss():
    torch.manual_seed(4)
    config = small_config()
    model = TinyGridDetector(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    image = torch.rand(2, 3, 64, 64)
    xy = torch.tensor(
        [[[12.0, 12.0], [48.0, 12.0], [12.0, 48.0], [48.0, 48.0]]]
    ).repeat(2, 1, 1)
    target = make_targets(xy, torch.ones(2, 4, dtype=torch.bool), config)
    losses = []

    for _ in range(12):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = detector_loss(model(image), target, config)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))

    assert losses[-1] < losses[0]
