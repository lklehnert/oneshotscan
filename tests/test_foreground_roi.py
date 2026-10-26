import numpy as np
import pytest
import torch

from oneshotscan.data.foreground import foreground_supervision
from oneshotscan.geometry.foreground import isolate_foreground
from oneshotscan.roi.model import (
    ForegroundROINet,
    ROIConfig,
    load_roi_checkpoint,
    save_roi_checkpoint,
)
from oneshotscan.roi.sampling import sample_image_queries
from oneshotscan.roi.supervision import importance_target, roi_loss


def fixture_page():
    rgb = np.random.default_rng(17).random((80, 100, 3), dtype=np.float32)
    mask = np.zeros((80, 100), dtype=bool)
    mask[8:72, 12:88] = True
    row, column = np.meshgrid(np.arange(80), np.arange(100), indexing="ij")
    uv = np.stack(((column - 12) / 75, (row - 8) / 63), axis=-1).astype(np.float32)
    xy = np.array([[[12, 8], [87, 8]], [[12, 71], [87, 71]]], dtype=np.float32)
    return rgb, mask, uv, xy


def test_foreground_inputs_are_independent_of_annotation_targets_and_background():
    rgb, mask, uv, xy = fixture_page()
    first = foreground_supervision(
        rgb, {"mask": mask}, uv, mask, xy, np.zeros((2, 2, 3))
    )
    changed = rgb.copy()
    changed[~mask] = 1 - changed[~mask]
    second = foreground_supervision(
        changed, {"mask": mask}, 1 - uv, mask, xy, np.ones((2, 2, 3))
    )

    torch.testing.assert_close(first["image"], second["image"], rtol=0, atol=0)
    torch.testing.assert_close(first["mask"], second["mask"], rtol=0, atol=0)
    assert not torch.equal(first["material_uv"], second["material_uv"])
    assert not torch.equal(first["raw_photo"], second["raw_photo"])
    assert first["label_support"].sum() > 100
    assert first["photo_hw"].tolist() == [80, 100]


def test_full_mask_bounds_and_projected_heatmap_support():
    rgb, mask, _, _ = fixture_page()
    mask[3:9, 40:60] = True
    prepared = isolate_foreground(rgb, {"mask": mask}, input_size=128)
    projected = prepared.heatmap_to_photo(np.ones((128, 128), np.float32), mask)

    assert prepared.unit_to_photo[1, 2] == 1
    assert (prepared.rgb[~prepared.mask] == 0).all()
    assert (projected[~mask] == 0).all()
    assert (projected[mask] > 0).all()


@pytest.mark.parametrize("scale", [1, 2, 6])
@pytest.mark.parametrize("landscape", [False, True])
def test_native_foreground_keeps_training_frame_padding(scale, landscape):
    height, width = 320 * scale, 180 * scale
    mask = np.zeros((height, width), dtype=bool)
    mask[80 * scale : 240 * scale, 40 * scale : 140 * scale] = True
    photo = np.full((height, width, 3), 0.7, dtype=np.float32)

    if landscape:
        photo = np.rot90(photo).copy()
        mask = np.rot90(mask).copy()

    foreground = isolate_foreground(photo, {"mask": mask}, input_size=256)
    rows, columns = np.nonzero(mask)
    expected_margin = 2 * scale
    assert columns.min() - foreground.unit_to_photo[0, 2] == expected_margin
    assert rows.min() - foreground.unit_to_photo[1, 2] == expected_margin
    expected_extent = np.array([np.ptp(columns), np.ptp(rows)]) + 2 * expected_margin
    np.testing.assert_array_equal(
        np.diag(foreground.unit_to_photo)[:2], expected_extent
    )
    np.testing.assert_array_equal(foreground.rgb[~foreground.mask], 0)
    projected = foreground.heatmap_to_photo(np.ones((256, 256), np.float32), mask)
    assert (projected[mask] > 0).all()
    assert (projected[~mask] == 0).all()


def test_roi_is_smooth_positive_inside_exactly_zero_outside_and_ignores_background(
    tmp_path,
):
    torch.manual_seed(19)
    model = ForegroundROINet(ROIConfig(input_size=128, width=8)).eval()
    image = torch.rand(2, 3, 128, 128)
    mask = torch.zeros(2, 1, 128, 128, dtype=torch.bool)
    mask[:, :, 12:110, 21:116] = True
    changed = torch.where(mask, image, 1 - image)

    with torch.no_grad():
        prediction = model(image, mask)
        other = model(changed, mask)

    torch.testing.assert_close(prediction, other, rtol=0, atol=0)
    assert (prediction[~mask] == 0).all()
    assert (prediction[mask] >= model.config.positive_floor).all()
    assert torch.diff(prediction[:, :, 30:90, 30:90], dim=2).abs().max() < 0.01
    path = tmp_path / "roi.pt"
    save_roi_checkpoint(path, model, {"purpose": "contract test"})
    recovered, metadata = load_roi_checkpoint(path)

    with torch.no_grad():
        torch.testing.assert_close(prediction, recovered(image, mask), rtol=0, atol=0)

    assert metadata["purpose"] == "contract test"


def test_importance_labels_exclude_silhouette_and_emphasize_fold():
    rows, cols = np.meshgrid(
        np.linspace(0, 1, 64), np.linspace(0, 1, 64), indexing="ij"
    )
    uv = np.stack((cols + 0.2 * np.abs(rows - 0.5), rows), axis=-1)
    mask = np.ones((64, 64), dtype=bool)
    mask[:5] = False
    uv[~mask] = 0
    target, valid = importance_target(uv, mask, mask)

    assert not valid[:7].any()
    assert (target[~mask] == 0).all()
    assert (target[mask] > 0).all()
    assert target[30:34, 10:54].mean() > 3 * target[15:20, 10:54].mean()
    prediction = torch.from_numpy(target)[None, None].requires_grad_()
    loss, values = roi_loss(
        prediction, prediction.detach(), torch.from_numpy(valid)[None, None]
    )
    loss.backward()

    assert float(loss) == pytest.approx(0, abs=1e-6)
    assert float(values["kl"].max()) < 1e-6
    assert torch.isfinite(prediction.grad).all()


def test_sampling_is_reproducible_inside_foreground_and_retains_cold_regions():
    mask = torch.zeros(64, 64, dtype=torch.bool)
    mask[5:59, 7:57] = True
    heatmap = mask.float() * 1e-4
    heatmap[25:35, 25:35] = 1

    def sample():
        return sample_image_queries(
            heatmap, mask, 20000, generator=torch.Generator().manual_seed(27)
        )

    first, second = sample(), sample()
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    pixels = (first[0] * 63).round().long()
    assert mask[pixels[:, 1], pixels[:, 0]].all()
    hot = ((pixels >= 25) & (pixels < 35)).all(1)
    assert 0.72 < float(hot.float().mean()) < 0.80
    assert (~hot).sum() > 4000

    with pytest.raises(ValueError, match="zero outside"):
        sample_image_queries(torch.ones_like(heatmap), mask, 3)

    with pytest.raises(ValueError, match="positive foreground"):
        sample_image_queries(torch.zeros_like(heatmap), mask, 3)


def test_mixed_portrait_and_landscape_targets_batch_without_changing_input_frame():
    from oneshotscan.data.foreground import collate_foregrounds

    rgb, mask, uv, xy = fixture_page()
    xyz = np.concatenate((xy / 100, np.zeros((2, 2, 1))), axis=-1)
    first = foreground_supervision(rgb, {"mask": mask}, uv, mask, xy, xyz)
    turned_xy = np.stack((xy[..., 1], 99 - xy[..., 0]), axis=-1)
    second = foreground_supervision(
        np.rot90(rgb).copy(),
        {"mask": np.rot90(mask).copy()},
        np.rot90(uv).copy(),
        np.rot90(mask).copy(),
        turned_xy,
        xyz,
    )
    batch, rejected = collate_foregrounds(
        [
            {**first, "rejected": False, "id": "portrait"},
            {**second, "rejected": False, "id": "landscape"},
            {"id": "bad", "rejected": True, "reason": "invalid boundary"},
        ]
    )

    assert batch["canonical_xy"].shape == (2, 89, 61, 2)
    assert batch["canonical_xyz"].shape == (2, 89, 61, 3)
    assert batch["image"].shape == (2, 3, 256, 256)
    assert rejected == [{"id": "bad", "rejected": True, "reason": "invalid boundary"}]
    assert (batch["canonical_xyz"].abs() <= 1).all()
