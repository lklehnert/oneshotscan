"""Compose source-only learned residual maps and apply bounded light gains."""

import cv2
import numpy as np
import torch

from oneshotscan.lighting.illumination import linear_to_srgb, srgb_to_linear
from oneshotscan.pipeline.raw_scan import check_grid, sample_grid
from research.raw_v4_followup.interior import lattice
from research.raw_v4_geometry.predictor import cell_areas
from research.raw_v4_methods.models import CoordinateField, GainField
from research.raw_v4_methods.synthetic import ANALYSIS_HW, MAX_GAIN

GEOMETRY_ARMS = ("v4", "learned-direct", "learned-consensus-half")


def load_models(geometry, light, device):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    models = []
    for model, path in ((CoordinateField(), geometry), (GainField(), light)):
        model.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True), strict=True
        )
        models.append(model.to(device).eval())

    return tuple(models)


def _analysis(image):
    scaled = cv2.resize(image, ANALYSIS_HW[::-1], interpolation=cv2.INTER_AREA)
    return np.clip(scaled.astype(np.float32), 0, 1)


@torch.inference_mode()
def predict_geometry(model, scan):
    analysis = _analysis(scan)
    flips = ((), (0,), (1,), (0, 1))
    views = np.stack([np.flip(analysis, axis=axes) for axes in flips])
    x = torch.from_numpy(views.transpose(0, 3, 1, 2)).to(
        next(model.parameters()).device
    )
    predicted = model(x).cpu().numpy().transpose(0, 2, 3, 1)
    for i, axes in enumerate(flips):
        corrected = np.flip(predicted[i], axis=axes).copy()
        for axis in axes:
            corrected[..., 1 - axis] *= -1
        predicted[i] = corrected

    return {
        "learned-direct": predicted[0],
        "learned-consensus-half": 0.5 * predicted.mean(axis=0),
    }


def compose(anchor, residual, source_hw):
    """Reparameterize only within v4; guard orientation, displacement and support."""
    check_grid(anchor)
    if (
        not np.isfinite(residual).all()
        or np.linalg.norm(residual, axis=-1).max() > 0.040
    ):
        return anchor, "material trust region"

    if not np.any(residual):
        return anchor, None

    uv = lattice(anchor.shape[:2])
    query = uv + sample_grid(residual, uv)
    if (query < 0).any() or (query > 1).any():
        return anchor, "composition leaves material chart"

    proposal = sample_grid(anchor, query)
    proposal[[0, -1]] = anchor[[0, -1]]
    proposal[:, [0, -1]] = anchor[:, [0, -1]]
    try:
        check_grid(proposal)
    except ValueError as exc:
        return anchor, str(exc)

    relative = cell_areas(proposal) / cell_areas(anchor)
    if (relative < 0.25).any() or (relative > 4).any():
        return anchor, "unsafe cell Jacobian ratio"

    sampled = lattice((65, 65))
    limit = np.asarray(source_hw[::-1]) - 1

    def supported(field):
        xy = sample_grid(field, sampled)
        return ((xy >= 0) & (xy <= limit)).all(axis=-1)

    if np.mean(supported(anchor) & ~supported(proposal)) > 0.005:
        return anchor, "loss of photo support"

    return proposal, None


@torch.inference_mode()
def predict_log_gain(model, scan, valid):
    analysis = _analysis(scan)
    support = (
        cv2.resize(np.float32(valid), ANALYSIS_HW[::-1], interpolation=cv2.INTER_AREA)
        >= 0.98
    )
    device = next(model.parameters()).device
    x = torch.from_numpy(analysis.transpose(2, 0, 1)[None]).to(device)
    mask = torch.from_numpy(np.float32(support)[None, None]).to(device)
    small = model(x, mask)[0].cpu().numpy().transpose(1, 2, 0)
    return cv2.resize(small, scan.shape[:2][::-1], interpolation=cv2.INTER_LINEAR)


def apply_log_gain(image, valid, log_gain, *, neutral=False):
    """Apply predicted gains to original samples, not the downsampled RGB."""
    if not valid.any():
        return image.copy()

    if neutral:
        log_gain = log_gain.mean(axis=-1, keepdims=True)

    linear = srgb_to_linear(image)
    proposed = np.clip(np.exp(log_gain), 1, MAX_GAIN)
    ceiling = srgb_to_linear(np.float32([[254.49 / 255]]))[0, 0]
    increase = (proposed - 1) * linear
    # Scale the complete correction vector near clipping, not each channel independently.
    headroom = np.maximum(ceiling - linear, 0)
    blend = np.minimum(
        1,
        np.divide(
            headroom, increase, out=np.ones_like(linear), where=increase > 1e-9
        ).min(axis=-1),
    )
    corrected = linear_to_srgb(np.clip(linear + blend[..., None] * increase, 0, 1))
    unchanged = ~valid | (blend == 0) | (increase.max(axis=-1) == 0)
    corrected[unchanged] = image[unchanged]
    return corrected
