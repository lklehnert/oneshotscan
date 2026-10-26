"""Apply a learned illumination field while keeping scan sampling unchanged."""

from dataclasses import asdict
import time

import cv2
import numpy as np
import torch

from oneshotscan.lighting.illumination import (
    IlluminationConfig,
    IlluminationResult,
    linear_to_srgb,
    normalize_illumination,
    srgb_to_linear,
)
from oneshotscan.geometry.resample import as_float_image


INFERENCE_HW = (320, 224)
PROFILE = "unet-residual-envelope-linear-rgb-v1"


def normalize_with_unet(image, valid, model, *, max_gain=None):
    """Resize only the predicted field; multiply the original-resolution pixels.

    The residual model refines a paper-envelope estimate derived from the same
    observed scan. Its inputs contain neither reference textures nor labels.
    Unsupported and geometrically invalid pixels retain their input values.
    """
    started = time.perf_counter()
    image = as_float_image(image)
    config = model.config
    gain_limit = config.max_gain if max_gain is None else max_gain
    settings = IlluminationConfig(paper_white=config.paper_white, max_gain=gain_limit)
    baseline = normalize_illumination(image, valid, settings)
    white = float(srgb_to_linear(np.array([[config.paper_white]]))[0, 0])
    effective_light = white / baseline.gain
    size = INFERENCE_HW[::-1]
    prepared = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    prior = cv2.resize(effective_light, size, interpolation=cv2.INTER_AREA)
    support = cv2.resize(baseline.confidence, size, interpolation=cv2.INTER_AREA)
    device = next(model.parameters()).device

    def rgb_tensor(values):
        return torch.from_numpy(np.ascontiguousarray(values.transpose(2, 0, 1)))[
            None
        ].to(device)

    image_tensor, prior_tensor = rgb_tensor(prepared), rgb_tensor(prior)
    model.eval()

    with torch.no_grad():
        if config.architecture == "residual-envelope":
            support_tensor = torch.from_numpy(support.copy())[None, None].to(device)
            field = model(image_tensor, prior_tensor, support_tensor)
            residual = torch.log(field / prior_tensor.clamp_min(1e-6))
            residual = residual[0].cpu().numpy().transpose(1, 2, 0)
            residual = cv2.resize(
                residual, image.shape[1::-1], interpolation=cv2.INTER_LINEAR
            )
            light = effective_light * np.exp(residual)
        else:
            field = model(image_tensor)[0].cpu().numpy().transpose(1, 2, 0)
            light = cv2.resize(
                field, image.shape[1::-1], interpolation=cv2.INTER_LINEAR
            )

    if not np.isfinite(light).all() or np.any(light <= 0):
        raise FloatingPointError("The lighting U-Net produced an invalid field")

    requested = white / light
    gain = np.minimum(requested, gain_limit).astype(np.float32)
    unchanged = ~baseline.valid | (baseline.confidence == 0)
    gain[unchanged] = 1.0
    data = srgb_to_linear(image)
    corrected = linear_to_srgb(data * gain)
    corrected[unchanged] = image[unchanged]
    capped = baseline.valid & np.any(requested > gain_limit, axis=-1)
    limited = baseline.valid & (
        (baseline.confidence < 0.5) | capped | baseline.sensor_clipping
    )
    count = max(1, int(baseline.valid.sum()))
    diagnostics = {
        **baseline.diagnostics,
        "profile": (
            PROFILE if config.architecture == "residual-envelope" else "unet-direct"
        ),
        "backend": "unet",
        "model_config": asdict(config),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "inference_hw": list(INFERENCE_HW),
        "field_resize": "bilinear; image texture stays at original scan resolution",
        "settings": asdict(settings),
        "processing_ms": 1000 * (time.perf_counter() - started),
        "maximum_applied_gain_linear": float(gain.max()),
        "requested_gain_limited_fraction": float(capped.sum() / count),
        "limited_fraction": float(limited.sum() / count),
        "output_channel_clipping_fraction": float(
            ((data * gain > 1) & baseline.valid[..., None]).sum() / (3 * count)
        ),
        "network_output": "illumination field; no RGB content decoder",
    }
    return IlluminationResult(
        corrected,
        light.astype(np.float32),
        gain,
        baseline.confidence,
        baseline.paper_support,
        limited,
        baseline.sensor_clipping,
        baseline.valid,
        diagnostics,
    )
