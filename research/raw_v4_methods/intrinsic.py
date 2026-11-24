"""Pull back learned illumination and apply it to the untouched v4 RGB."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from oneshotscan.geometry.resample import bilinear_samples
from oneshotscan.lighting.illumination import linear_to_srgb, srgb_to_linear
from oneshotscan.pipeline.raw_scan import sample_grid
from research.raw_v4_methods.intrinsic_detail import DetailHead, RefinedIntrinsic
from research.raw_v4_methods.intrinsic_model import (
    MAX_LOG_GAIN,
    IntrinsicNet,
    with_context,
)


@dataclass(frozen=True)
class FieldResult:
    corrected: np.ndarray
    requested_log_gain: np.ndarray
    applied_gain: np.ndarray


def uses_context(mode):
    if mode not in {"context", "masked", "paired"}:
        raise ValueError(f"Unknown model mode: {mode}")

    return mode != "masked"


def load_intrinsic(path, device):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    model = IntrinsicNet(int(checkpoint["width"]))
    if "detail_width" not in checkpoint:
        model.load_state_dict(checkpoint["weights"], strict=True)
    else:
        model = RefinedIntrinsic(
            model,
            int(checkpoint["base_edge"]),
            DetailHead(int(checkpoint["detail_width"])),
        )
        model.load_state_dict(checkpoint["weights"], strict=True)

    return model.to(device).eval(), int(checkpoint["edge"]), checkpoint["mode"]


@torch.inference_mode()
def infer_field(model, photo, paper, edge, *, context):
    # Pixel centres here match OpenCV's image resize, not the geometry grid.
    data = np.clip(cv2.resize(photo, (edge, edge), interpolation=cv2.INTER_AREA), 0, 1)
    mask = cv2.resize(np.float32(paper), (edge, edge), interpolation=cv2.INTER_AREA)
    device = next(model.parameters()).device
    x = torch.from_numpy(np.ascontiguousarray(data.transpose(2, 0, 1)[None])).to(device)
    m = torch.from_numpy(mask[None, None]).to(device)
    inputs = with_context(x, m, enabled=context)

    # In a CPU VM without AVX, oneDNN may be built and enabled but cannot
    # construct these convolution primitives. Keep the ATen fallback scoped
    # to the field predictor so it cannot change any geometry computation.
    no_avx = (
        device.type == "cpu" and torch.backends.cpu.get_cpu_capability() == "NO AVX"
    )
    if no_avx and torch.backends.mkldnn.enabled:
        with torch.backends.mkldnn.flags(enabled=False):
            y = model(inputs, m)
    else:
        y = model(inputs, m)

    return y[0].cpu().numpy().transpose(1, 2, 0)


def project_field(field, xy, source_hw, output_hw):
    """Resample the predicted light, not a second rasterized version of the text."""
    height, width = output_hw
    limit = np.asarray(field.shape[1::-1]) - 1
    scale = (limit + 1) / np.asarray(source_hw[::-1])
    values = np.empty((*output_hw, *field.shape[2:]), dtype=np.float32)
    u = np.linspace(0, 1, width)
    for start in range(0, height, 128):
        stop = min(start + 128, height)
        v = np.arange(start, stop) / (height - 1)
        points = sample_grid(xy, np.stack(np.meshgrid(u, v), axis=-1))
        locations = np.clip((points + 0.5) * scale - 0.5, 0, limit)
        values[start:stop], _ = bilinear_samples(field, locations)

    return values


def calibrate_relative(field):
    """Suppress sub-JPEG-sized residual gains, fixed without reference images."""
    amplitude = field.mean(axis=-1, keepdims=True)
    weight = np.clip((amplitude - 0.035) / 0.075, 0, 1)
    return field * weight**2 * (3 - 2 * weight)


def render_field(raw, support, log_gain):
    if raw.shape != log_gain.shape or support.shape != raw.shape[:2]:
        raise ValueError("Light field, scan and support must share their raster")

    if not np.isfinite(log_gain).all():
        raise ValueError("Log gain must be finite")

    requested = np.where(support[..., None], np.clip(log_gain, 0, MAX_LOG_GAIN), 0)
    linear = srgb_to_linear(raw)
    fractional = np.expm1(requested)
    change = fractional * linear
    limit = float(srgb_to_linear(np.float32([[254.49 / 255]]))[0, 0])
    room = np.maximum(limit - linear, 0)
    scale = np.minimum(
        1,
        np.divide(room, change, where=change > 1e-9, out=np.ones_like(linear)).min(
            axis=-1
        ),
    )
    gain = 1 + scale[..., None] * fractional
    corrected = linear_to_srgb(np.clip(linear * gain, 0, 1))
    unchanged = np.all(gain == 1, axis=-1) | ~support
    corrected[unchanged] = raw[unchanged]
    return FieldResult(corrected, requested.astype(np.float32), gain.astype(np.float32))


def white_exposure(raw, corrected, support, log_gain):
    """Optional exposure convention; not part of the relative light estimate."""
    if not support.any():
        return render_field(raw, support, log_gain)

    # Exclude highly chromatic highlights from a white-paper exposure proposal.
    seed = support & (np.ptp(corrected, axis=-1) < 0.16)
    if seed.sum() < 0.18 * support.sum():
        return render_field(raw, support, log_gain)

    level = float(np.percentile(srgb_to_linear(corrected[seed]).mean(axis=-1), 88))
    desired = float(srgb_to_linear(np.float32([[0.97]]))[0, 0])
    correction = np.clip(np.log(desired / max(0.03, level)), 0, np.log(2))
    return render_field(raw, support, log_gain + np.float32(correction))
