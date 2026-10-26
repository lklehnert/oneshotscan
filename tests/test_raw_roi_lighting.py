import hashlib
import inspect

import cv2
import numpy as np
import pytest
import torch

from oneshotscan.lighting.mobile_correction import (
    MobileCorrectionConfig,
    MobileCorrectionNet,
)
from oneshotscan.lighting.raw_sh import (
    RawRGBLightingNet,
    RawSHConfig,
    load_raw_sh_checkpoint,
    save_raw_sh_checkpoint,
)
from oneshotscan.lighting.roi_correction import (
    ROICorrectionNet,
    RawLightingStages,
    load_roi_correction_checkpoint,
    save_roi_correction_checkpoint,
)
from test_five_stage import plane_grid
from test_mobile_correction import inputs


def test_raw_lighting_signature_and_checkpoint_are_rgb_only(tmp_path):
    torch.manual_seed(17)
    model = RawRGBLightingNet(RawSHConfig(input_size=128, width=8)).eval()
    image = torch.rand(2, 3, 91, 123)
    coefficients = model(image)

    assert list(inspect.signature(model.forward).parameters) == ["original_rgb"]
    assert coefficients.shape == (2, 3, 9)
    assert torch.isfinite(coefficients).all()
    assert (coefficients[:, :, 0] > 0).all()
    normals = torch.zeros(2, 3, 32, 24)
    normals[:, 2] = 1
    loss = (model.field(coefficients, normals) - 0.4).square().mean()
    loss.backward()
    assert model.head.weight.grad.abs().sum() > 0
    path = tmp_path / "raw-sh.pt"
    save_raw_sh_checkpoint(path, model, {"purpose": "numerical RGB-only contract"})
    recovered, metadata = load_raw_sh_checkpoint(path)

    with torch.no_grad():
        torch.testing.assert_close(recovered(image), coefficients, rtol=0, atol=0)

    assert "RGB-only" in metadata["purpose"]
    torch.save({"schema": "oneshotscan-diffuse-sh-v1"}, path)

    with pytest.raises(ValueError, match="legacy inputs differ"):
        load_raw_sh_checkpoint(path)


def test_roi_correction_initializes_from_base_and_uses_geometry_sh_and_heatmap(
    tmp_path,
):
    torch.manual_seed(37)
    base = MobileCorrectionNet(MobileCorrectionConfig(width=8, detail_width=4))
    model = ROICorrectionNet(base).eval()
    values = list(inputs(32, 40))
    roi = torch.rand_like(values[2])

    with torch.no_grad():
        torch.testing.assert_close(model(*values, roi), base(*values), rtol=0, atol=0)
        model.roi_head.weight.fill_(0.001)

    values[3].requires_grad_()
    values[4].requires_grad_()
    roi.requires_grad_()
    output = model(*values, roi)
    output.mean().backward()
    assert roi.grad.abs().sum() > 0
    assert values[3].grad.abs().sum() > 0
    assert values[4].grad.abs().sum() > 0
    assert model.roi_head.weight.grad.abs().sum() > 0
    path = tmp_path / "roi-correction.pt"
    save_roi_correction_checkpoint(path, model, {"purpose": "numerical contract"})
    recovered, _ = load_roi_correction_checkpoint(path)

    with torch.no_grad():
        torch.testing.assert_close(recovered(*values, roi), output, rtol=0, atol=0)

    with pytest.raises(ValueError, match="aligned B1HW"):
        model(*values, roi[:, :, :-1])


@pytest.mark.parametrize("shape", [(33, 49), (49, 33)])
def test_raw_lighting_pixel_gain_replay_invalid_pixels_and_exact_stage_inputs(
    tmp_path, shape
):
    sh_path = tmp_path / "raw-sh.pt"
    correction_path = tmp_path / "correction.pt"
    metadata = {"training_sources": ["uvdoc-raw"], "purpose": "numerical contract"}
    save_raw_sh_checkpoint(
        sh_path, RawRGBLightingNet(RawSHConfig(input_size=128, width=8)), metadata
    )
    model = ROICorrectionNet(config=MobileCorrectionConfig(width=8, detail_width=4))
    save_roi_correction_checkpoint(
        correction_path,
        model,
        {
            **metadata,
            "sh_checkpoint_sha256": hashlib.sha256(sh_path.read_bytes()).hexdigest(),
        },
    )
    stages = RawLightingStages(sh_path, correction_path)
    original = np.random.default_rng(19).random((71, 95, 3), dtype=np.float32)
    scan = np.random.default_rng(23).uniform(0.05, 0.8, (*shape, 3)).astype(np.float32)
    source_copy = scan.copy()
    valid = np.ones(shape, dtype=bool)
    valid[0] = False
    roi = np.full(shape, 0.5, dtype=np.float32)
    received = []
    handle = stages.sh.register_forward_pre_hook(
        lambda module, values: received.append(values)
    )
    result, coefficients = stages.correct(original, scan, valid, plane_grid(), roi)
    handle.remove()

    assert len(received) == 1
    assert len(received[0]) == 1
    expected_raw = cv2.resize(original, (128, 128), interpolation=cv2.INTER_LINEAR)
    np.testing.assert_array_equal(
        received[0][0][0].numpy().transpose(1, 2, 0), expected_raw
    )
    np.testing.assert_array_equal(scan, source_copy)
    np.testing.assert_array_equal(result.image, np.clip(scan * result.gain, 0, 1))
    np.testing.assert_array_equal(result.gain[~valid], 1)
    np.testing.assert_array_equal(result.image[~valid], scan[~valid])
    assert coefficients.shape == (3, 9)
    assert result.diagnostics["sh_inputs"] == ["original unmarked RGB photograph"]
    assert "ROI heatmap" in result.diagnostics["correction_inputs"]
    assert not result.diagnostics["content_generation"]
    assert not result.diagnostics["geometry_changed"]

    from oneshotscan.lighting.illumination_shadow_inference import (
        save_shadow_correction,
    )

    saved = tmp_path / "photometric"
    save_shadow_correction(saved, result)

    with np.load(saved / "illumination.npz", allow_pickle=False) as arrays:
        assert arrays["field_space"].item() == "encoded"
        np.testing.assert_array_equal(arrays["illumination_field_rgb"], result.field)
        np.testing.assert_array_equal(arrays["gain_rgb"], result.gain)
        np.testing.assert_array_equal(arrays["valid"], valid)

    for filename in ("corrected.png", "illumination.png", "illumination.json"):
        assert (saved / filename).is_file()
