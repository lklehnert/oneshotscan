import numpy as np
import torch

from research.raw_v4_methods.intrinsic import infer_field, load_intrinsic
from research.raw_v4_methods.intrinsic_detail import DetailHead, RefinedIntrinsic
from research.raw_v4_methods.intrinsic_model import MAX_LOG_GAIN, IntrinsicNet


def test_detail_is_initialized_as_identity_and_bounded():
    detail = DetailHead(width=8)
    image = torch.rand(2, 3, 28, 24)
    paper = torch.ones(2, 1, 28, 24)
    prior = torch.rand_like(image) * MAX_LOG_GAIN
    with torch.backends.mkldnn.flags(enabled=False):
        torch.testing.assert_close(detail(image, paper, prior), prior, rtol=0, atol=0)

        with torch.no_grad():
            detail.gain.bias.fill_(2)

        field = detail(image, paper, prior)

    assert torch.all((field >= 0) & (field <= MAX_LOG_GAIN))
    assert torch.any(field > prior)


def test_detail_checkpoint_uses_same_source_field_inference(tmp_path):
    edge = 64
    base_edge = 32
    base = IntrinsicNet(width=4)
    wrapped = RefinedIntrinsic(base, base_edge, DetailHead(width=8)).eval()
    checkpoint = tmp_path / "refined.pt"
    torch.save(
        {
            "width": 4,
            "detail_width": 8,
            "edge": edge,
            "base_edge": base_edge,
            "mode": "paired",
            "weights": wrapped.state_dict(),
        },
        checkpoint,
    )

    model, actual_edge, mode = load_intrinsic(checkpoint, "cpu")
    assert (actual_edge, mode) == (edge, "paired")
    photo = np.full((73, 91, 3), 0.6, np.float32)
    mask = np.ones(photo.shape[:2], dtype=bool)
    field = infer_field(model, photo, mask, actual_edge, context=True)
    assert field.shape == (edge, edge, 3)
    assert np.all(np.isfinite(field))
    np.testing.assert_array_equal(
        field, infer_field(wrapped, photo, mask, edge, context=True)
    )
