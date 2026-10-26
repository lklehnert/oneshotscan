import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oneshotscan.geometry.compact_grid import (
    CompactGridConfig,
    CompactGridNet,
    GRID_HW,
    canonical_shape,
    compact_grid_loss,
    prepare_page,
    load_compact_grid,
    SCHEMA,
    transform_points,
)
from oneshotscan.geometry.compact_grid_training import canonical_labels, resize_label


def test_corner_warp_and_identity_head_preserve_pixel_coordinates():
    image = np.zeros((180, 220, 3), dtype=np.float32)
    corners = np.array([[30, 20], [190, 35], [185, 155], [20, 150]], np.float32)
    prepared, homography = prepare_page(
        image, {"mask": np.ones((180, 220), dtype=bool), "corners_xy": corners}
    )
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    mapped = transform_points(unit, homography)
    recovered = transform_points(mapped, np.linalg.inv(homography))

    np.testing.assert_allclose(mapped, corners, atol=1e-6)
    np.testing.assert_allclose(recovered, unit, atol=1e-6)
    assert prepared.shape == (256, 256, 4)
    model = CompactGridNet().eval()

    with torch.no_grad():
        xy, xyz = model(torch.from_numpy(prepared.transpose(2, 0, 1).copy())[None])

    torch.testing.assert_close(xy, model.nominal, rtol=0, atol=0)
    assert xyz.shape == (1, 3, *GRID_HW)
    assert sum(parameter.numel() for parameter in model.parameters()) < 250_000


def test_geometry_labels_are_canonical_and_keep_material_endpoints():
    row, column = np.meshgrid(
        np.linspace(20, 160, 89), np.linspace(20, 200, 61), indexing="ij"
    )
    xy = np.stack((column, row), axis=-1)
    xyz = np.stack((column / 1000, row / 1000, np.zeros_like(row)), axis=-1)
    canonical_xy, canonical_xyz = canonical_labels(xy, xyz)
    target = resize_label(canonical_xy).numpy().transpose(1, 2, 0)

    np.testing.assert_allclose(target[[0, -1], [0, -1]], [[20, 20], [200, 160]])
    np.testing.assert_allclose(canonical_xyz.mean(axis=(0, 1)), 0, atol=1e-6)
    assert np.max(np.abs(canonical_shape(xyz))) <= 0.51


def test_actual_loss_backpropagates_without_rgb_generation():
    model = CompactGridNet()
    xy, shape = model(torch.rand(2, 4, 256, 256))
    target_xy = model.nominal.expand(2, -1, -1, -1) + 0.02
    target_shape = torch.ones_like(shape) * 0.1
    loss, metrics = compact_grid_loss((xy, shape), target_xy, target_shape)
    loss.backward()

    assert torch.isfinite(loss)
    assert model.xy_head.weight.grad.abs().sum() > 0
    assert model.shape_head.weight.grad.abs().sum() > 0
    assert all(np.isfinite(value) for value in metrics.values())


def test_degenerate_corner_warp_is_rejected_before_inference():
    with pytest.raises(ValueError, match="nondegenerate"):
        prepare_page(
            np.zeros((32, 32, 3), np.float32),
            {"mask": np.ones((32, 32), bool), "corners_xy": np.zeros((4, 2))},
        )


def test_width_configuration_round_trip_and_legacy_checkpoint(tmp_path):
    for width in (24, 48):
        config = CompactGridConfig(width=width)
        model = CompactGridNet(config).eval()
        payload = {
            "schema": SCHEMA,
            "config": config.to_dict(),
            "state_dict": model.state_dict(),
            "metadata": {"purpose": "checkpoint contract; no training"},
        }
        if width == 24:
            payload.pop("config")

        path = tmp_path / f"width-{width}.pt"
        torch.save(payload, path)
        recovered, metadata = load_compact_grid(path)
        image = torch.rand(1, 4, 256, 256)

        with torch.no_grad():
            expected, actual = model(image), recovered(image)

        assert recovered.config.width == width
        assert metadata["purpose"] == "checkpoint contract; no training"
        assert sum(p.numel() for p in model.parameters()) < 300_000

        for first, second in zip(actual, expected, strict=True):
            torch.testing.assert_close(first, second, rtol=0, atol=0)


@pytest.mark.parametrize("width", [0, 7, 25, 104, 24.0, True])
def test_invalid_grid_width_fails_before_model_allocation(width):
    with pytest.raises(ValueError, match="multiple of eight"):
        CompactGridConfig(width=width)


def test_detail_grid_keeps_stride_four_information_and_dilated_context():
    config = CompactGridConfig(width=48, detail=True)
    model = CompactGridNet(config)
    tensor = torch.rand(2, 4, 256, 256)
    sizes = []
    hook = model.fusion.register_forward_pre_hook(
        lambda module, values: sizes.append(tuple(values[0].shape))
    )
    prediction = model(tensor)
    hook.remove()
    target_xy = model.nominal.expand(2, -1, -1, -1) + 0.02
    target_shape = torch.ones_like(prediction[1]) * 0.1
    loss, _ = compact_grid_loss(prediction, target_xy, target_shape)
    loss.backward()

    assert sizes == [(2, 242, 64, 64)]
    assert [block.layers[0].dilation[0] for block in model.context] == [1, 2, 4, 8]
    assert model.xy_head.weight.grad.abs().sum() > 0
    assert model.shape_head.weight.grad.abs().sum() > 0
    assert model.detail_coordinates.shape == (1, 2, 64, 64)
    assert sum(p.numel() for p in model.parameters()) < 300_000

    with pytest.raises(ValueError, match="boolean"):
        CompactGridConfig(detail=1)
