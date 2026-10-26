"""ROI training and inference share an explicitly configured foreground frame."""

import pytest
import torch

from oneshotscan.roi.model import (
    ForegroundROINet,
    ROIConfig,
    load_roi_checkpoint,
    save_roi_checkpoint,
)
from oneshotscan.roi.training import train_roi


@pytest.mark.parametrize("input_size", [128, 384, 512])
def test_roi_checkpoint_retains_detail_frame_and_strict_foreground_support(
    tmp_path, input_size
):
    torch.manual_seed(827)
    model = ForegroundROINet(
        ROIConfig(input_size=input_size, width=8, smoothing_kernel=3)
    ).eval()
    image = torch.rand(1, 3, input_size, input_size)
    mask = torch.zeros(1, 1, input_size, input_size, dtype=torch.bool)
    mask[:, :, 12:-12, 17:-17] = True
    changed = torch.where(mask, image, 1 - image)

    with torch.inference_mode():
        expected = model(image, mask)
        other_background = model(changed, mask)

    assert expected.shape == mask.shape
    assert (expected[~mask] == 0).all()
    assert (expected[mask] >= model.config.positive_floor).all()
    torch.testing.assert_close(expected, other_background, rtol=0, atol=0)
    path = tmp_path / "roi.pt"
    save_roi_checkpoint(path, model, {"input_size": input_size})
    recovered, metadata = load_roi_checkpoint(path)

    with torch.inference_mode():
        actual = recovered(image, mask)

    assert recovered.config.input_size == input_size
    assert metadata["input_size"] == input_size
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("input_size", [True, 256.0, 320, 0])
def test_roi_training_rejects_invalid_frame_before_cuda_or_file_access(
    tmp_path, monkeypatch, input_size
):
    output = tmp_path / "invalid"

    def unexpected_cuda_probe():
        raise AssertionError("Frame validation must precede GPU access")

    monkeypatch.setattr(torch.cuda, "is_available", unexpected_cuda_probe)

    with pytest.raises(ValueError, match="input size"):
        train_roi("unused", "unused", output, input_size=input_size)

    assert not output.exists()
