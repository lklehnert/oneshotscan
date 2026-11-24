import numpy as np
import pytest
import torch

from oneshotscan.data.io import read_rgb
from oneshotscan.lighting.illumination import srgb_to_linear
from research.raw_v4_methods.intrinsic import (
    calibrate_relative,
    infer_field,
    project_field,
    render_field,
    uses_context,
)
from research.raw_v4_methods.intrinsic_model import (
    MAX_LOG_GAIN,
    IntrinsicNet,
    training_objective,
    with_context,
)
from research.raw_v4_methods.intrinsic_scenes import intrinsic_scene
from scripts.scan_raw_v4_pipeline import save_illumination


def test_gain_export_reconstructs_input_excluding_clipping_and_obeys_support():
    raw = np.float32(
        [[[0.14, 0.26, 0.33], [0.88, 0.78, 0.79]], [[0.76, 0.52, 0.34], [1, 1, 1]]]
    )
    supported = np.array([[True, True], [False, True]])
    field = np.full_like(raw, np.log(3))
    result = render_field(raw, supported, field)

    np.testing.assert_array_equal(result.corrected[~supported], raw[~supported])
    np.testing.assert_array_equal(result.applied_gain[~supported], np.ones((1, 3)))
    np.testing.assert_allclose(
        srgb_to_linear(result.corrected) / result.applied_gain,
        srgb_to_linear(raw),
        atol=5e-7,
    )
    assert round(float(result.corrected[0, 1].max()) * 255) < 255
    assert result.requested_log_gain[0, 1, 0] > np.log(result.applied_gain[0, 1, 0])
    assert np.all(result.applied_gain[-1, -1] == 1)

    with pytest.raises(ValueError, match="finite"):
        render_field(raw, supported, np.full_like(field, np.nan))


def test_same_raster_pullback_and_small_gain_identity():
    rng = np.random.default_rng(22)
    field = rng.random((12, 16, 3), dtype=np.float32)
    grid = np.float32([[[0, 0], [15, 0]], [[0, 11], [15, 11]]])
    np.testing.assert_allclose(
        project_field(field, grid, (12, 16), (12, 16)), field, atol=1e-7
    )
    assert not calibrate_relative(np.full_like(field, 0.028)).any()


def test_export_separates_requested_and_effective_transmission(tmp_path):
    raw = np.float32([[[0.92, 0.52, 0.34], [0.61, 0.59, 0.57]]])
    support = np.array([[True, False]])
    rendered = render_field(raw, support, np.full_like(raw, np.log(4)))
    save_illumination(tmp_path, rendered, support)

    with np.load(tmp_path / "illumination.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["support"], support)
        requested = archive["requested_transmission"]
        applied = archive["applied_transmission"]
        np.testing.assert_allclose(requested[support], 0.25)
        np.testing.assert_array_equal(applied[~support], 1)
        assert (applied[support] > requested[support]).all()
        np.testing.assert_allclose(
            srgb_to_linear(rendered.corrected) * applied,
            srgb_to_linear(raw),
            atol=5e-7,
        )

    preview = read_rgb(tmp_path / "illumination.png")
    np.testing.assert_array_equal(preview[~support], [[1, 0, 1]])
    assert uses_context("context") and uses_context("paired")
    assert not uses_context("masked")
    with pytest.raises(ValueError, match="Unknown model mode"):
        uses_context("custom")


def test_clean_pair_and_one_forward_backward_pass():
    observe, paper, gain, target, _ = intrinsic_scene(
        0, edge=64, seed=324703, kind="clean"
    )
    assert not gain.any()
    assert paper.any() and (~paper).any()
    assert observe.shape == target.shape

    observe, paper, gain, target, _ = intrinsic_scene(
        4, edge=64, seed=324703, kind="mixed"
    )
    assert gain.max() <= MAX_LOG_GAIN + 2e-7
    assert gain[paper].mean() > 0.1
    x, m, l, r = (
        torch.from_numpy(a.transpose(2, 0, 1)[None].copy()).float()
        for a in (observe, paper[..., None], gain, target)
    )
    withheld = with_context(x, m, enabled=False)
    torch.testing.assert_close(
        withheld[m.expand_as(x).bool()], x[m.expand_as(x).bool()]
    )
    assert torch.all(withheld[~m.expand_as(x).bool()] == 0.5)

    with torch.backends.mkldnn.flags(enabled=False):
        model = IntrinsicNet(8)
        predicted = model(withheld, m)
        loss = training_objective(predicted, l, x, r, m)
        loss.backward()

    assert predicted.shape == x.shape and torch.isfinite(loss)
    assert torch.isfinite(model.gain.weight.grad).all()


def test_cpu_field_inference_keeps_backend_state():
    model = IntrinsicNet(8).eval()
    photo = np.full((42, 64, 3), 0.7, dtype=np.float32)
    paper = np.ones(photo.shape[:2], dtype=bool)
    before = torch.backends.mkldnn.enabled

    field = infer_field(model, photo, paper, 48, context=True)

    assert field.shape == (48, 48, 3) and np.isfinite(field).all()
    assert torch.backends.mkldnn.enabled == before
