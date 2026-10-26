"""Bounded field correction conditioned on predicted geometry, raw-RGB SH and ROI."""

from dataclasses import asdict
import hashlib
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.resample import as_float_image
from oneshotscan.lighting.illumination_model import to_srgb
from oneshotscan.lighting.illumination_shadow import shadow_prior
from oneshotscan.lighting.illumination_shadow_inference import ShadowCorrectionResult
from oneshotscan.lighting.mobile_correction import (
    MobileCorrectionConfig,
    MobileCorrectionNet,
)
from oneshotscan.lighting.raw_sh import load_raw_sh_checkpoint
from oneshotscan.lighting.spherical_lighting import (
    BASIS_NAMES,
    geometry_context,
    render_irradiance,
)


SCHEMA = "oneshotscan-geometry-raw-sh-roi-correction-v1"
MAX_CORRECTION_EDGE = 1200


def lighting_work_size(image_hw):
    if len(image_hw) != 2 or min(image_hw) < 2:
        raise ValueError("Lighting needs two positive image dimensions")

    scale = min(1.0, MAX_CORRECTION_EDGE / max(image_hw))
    return tuple(max(16, round(side * scale)) for side in image_hw)


class ROICorrectionNet(nn.Module):
    """Keep the mobile gain-field base and add a small ROI-conditioned residual."""

    SCHEMA = SCHEMA

    def __init__(self, base=None, *, config=None):
        super().__init__()
        self.base = (
            base
            if base is not None
            else MobileCorrectionNet(config or MobileCorrectionConfig())
        )
        self.config = self.base.config
        self.roi_context = nn.Sequential(
            nn.Conv2d(19, 16, 3, stride=2, padding=1),
            nn.ReLU6(),
            nn.Conv2d(16, 16, 3, padding=2, dilation=2, groups=16),
            nn.ReLU6(),
            nn.Conv2d(16, 16, 1),
            nn.ReLU6(),
            nn.Conv2d(16, 16, 3, padding=4, dilation=4, groups=16),
            nn.ReLU6(),
            nn.Conv2d(16, 16, 1),
            nn.ReLU6(),
        )
        self.roi_head = nn.Conv2d(16, 3, 1)
        nn.init.zeros_(self.roi_head.weight)
        nn.init.zeros_(self.roi_head.bias)

    def forward(self, image, prior, support, geometry, coefficients, roi):
        if not torch.jit.is_tracing() and (
            roi.shape != support.shape
            or not torch.isfinite(roi).all()
            or ((roi < 0) | (roi > 1)).any()
        ):
            raise ValueError(
                "ROI correction requires a finite, aligned B1HW heatmap in [0, 1]"
            )

        base = self.base(image, prior, support, geometry, coefficients)
        diffuse = to_srgb(
            render_irradiance(coefficients, geometry[:, :3]).clamp(0.005, 1)
        )
        feature = torch.cat((image, base, support, geometry, diffuse, roi), 1)
        work_hw = (224, 320) if image.shape[-1] > image.shape[-2] else (320, 224)
        feature = F.interpolate(feature, work_hw, mode="bilinear", align_corners=False)
        delta = np.log(2.0) * torch.tanh(self.roi_head(self.roi_context(feature)))
        delta = F.interpolate(
            delta, image.shape[2:], mode="bilinear", align_corners=False
        )
        return (base * torch.exp(delta)).clamp(self.config.minimum_field, 1)


def save_roi_correction_checkpoint(path, model, metadata):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "schema": SCHEMA,
            "config": asdict(model.config),
            "state_dict": model.state_dict(),
            "metadata": metadata,
        },
        temporary,
    )
    temporary.replace(path)


def load_roi_correction_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if checkpoint.get("schema") != SCHEMA:
        raise ValueError("Expected geometry/raw-SH/ROI correction checkpoint")

    model = ROICorrectionNet(config=MobileCorrectionConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint["metadata"]


class RawLightingStages:
    """Predict SH from the initial photo, then correct resampled original pixels."""

    def __init__(self, sh_checkpoint, correction_checkpoint, *, device="cpu"):
        self.sh, sh_metadata = load_raw_sh_checkpoint(sh_checkpoint)
        self.correction, correction_metadata = load_roi_correction_checkpoint(
            correction_checkpoint
        )
        self.device = torch.device(device)
        self.sh.to(self.device).eval()
        self.correction.to(self.device).eval()
        self.hashes = {
            "raw_rgb_sh": hashlib.sha256(Path(sh_checkpoint).read_bytes()).hexdigest(),
            "roi_correction": hashlib.sha256(
                Path(correction_checkpoint).read_bytes()
            ).hexdigest(),
        }

        for metadata in (sh_metadata, correction_metadata):
            sources = set(metadata.get("training_sources", []))

            if not sources or not sources <= {"doc3d", "uvdoc", "uvdoc-raw"}:
                raise ValueError("Lighting weights require Doc3D/UVDoc-only provenance")

        if correction_metadata.get("sh_checkpoint_sha256") != self.hashes["raw_rgb_sh"]:
            raise ValueError(
                "Correction weights need their matching original-RGB SH predictor"
            )

    def correct(self, original_photo, scan_rgb, valid, grid_prediction, rectified_roi):
        original_photo = as_float_image(original_photo, copy=False)
        image = as_float_image(scan_rgb, copy=False)
        valid = np.asarray(valid)
        roi = np.asarray(rectified_roi, dtype=np.float32)

        if (
            original_photo.ndim != 3
            or original_photo.shape[-1] != 3
            or image.ndim != 3
            or image.shape[-1] != 3
            or valid.shape != image.shape[:2]
            or valid.dtype != np.bool_
            or roi.shape != valid.shape
            or not np.isfinite(roi).all()
            or ((roi < 0) | (roi > 1)).any()
        ):
            raise ValueError(
                "Lighting needs original/scan RGB, boolean validity and aligned ROI"
            )

        started = time.perf_counter()
        work_hw = lighting_work_size(image.shape[:2])
        context, geometry_diagnostics = geometry_context(grid_prediction, work_hw)
        work_rgb = cv2.resize(image, work_hw[::-1], interpolation=cv2.INTER_AREA)
        work_valid = (
            cv2.resize(
                valid.astype(np.float32), work_hw[::-1], interpolation=cv2.INTER_AREA
            )
            >= 1 - 1e-6
        )
        work_roi = cv2.resize(roi, work_hw[::-1], interpolation=cv2.INTER_LINEAR)
        raw_hw = (self.sh.config.input_size, self.sh.config.input_size)
        raw_rgb = cv2.resize(
            original_photo, raw_hw[::-1], interpolation=cv2.INTER_LINEAR
        )

        def rgb_tensor(array):
            return torch.from_numpy(array.transpose(2, 0, 1).copy())[None].to(
                self.device
            )

        scan_tensor = rgb_tensor(work_rgb)
        present = torch.from_numpy(work_valid.copy())[None].to(self.device)

        with torch.inference_mode():
            prior, support = shadow_prior(scan_tensor, present)
            coefficients = self.sh(rgb_tensor(raw_rgb))
            field = (
                self.correction(
                    scan_tensor,
                    prior,
                    support,
                    rgb_tensor(context),
                    coefficients,
                    torch.from_numpy(work_roi * work_valid)[None, None].to(self.device),
                )[0]
                .cpu()
                .numpy()
                .transpose(1, 2, 0)
            )

        field = cv2.resize(
            field, image.shape[1::-1], interpolation=cv2.INTER_LINEAR
        ).astype(np.float32)
        confidence = cv2.resize(
            support[0, 0].cpu().numpy(),
            image.shape[1::-1],
            interpolation=cv2.INTER_LINEAR,
        )
        confidence[~valid] = 0

        config = self.correction.config
        gain = np.clip(
            config.paper_white / np.maximum(field, config.minimum_field),
            1 / config.max_gain,
            config.max_gain,
        )
        gain[~valid] = 1
        corrected = np.clip(image * gain, 0, 1)
        corrected[~valid] = image[~valid]
        field[~valid] = 1
        diagnostics = {
            **geometry_diagnostics,
            "total_ms": 1000 * (time.perf_counter() - started),
            "sh_inputs": ["original unmarked RGB photograph"],
            "correction_inputs": [
                "rectified RGB",
                "predicted geometry",
                "predicted SH",
                "ROI heatmap",
            ],
            "spherical_harmonic_basis": list(BASIS_NAMES),
            "field_space": config.correction_space,
            "correction_space": config.correction_space,
            "content_generation": False,
            "geometry_changed": False,
            "model_sha256": self.hashes,
            "mobile_latency_measured": False,
            "field_network_hw": list(work_hw),
            "maximum_field_network_edge": MAX_CORRECTION_EDGE,
            "raw_photo_network_hw": list(raw_hw),
            "gain_application_hw": list(image.shape[:2]),
            "field_upsampling": "bilinear to native scan resolution",
        }
        limited = valid & (
            (config.paper_white / np.maximum(field, config.minimum_field)).max(axis=-1)
            > config.max_gain
        )
        result = ShadowCorrectionResult(
            image=corrected.astype(np.float32),
            field=field,
            gain=gain.astype(np.float32),
            confidence=confidence.astype(np.float32),
            valid=valid.copy(),
            limited=limited,
            diagnostics=diagnostics,
        )
        return result, coefficients[0].cpu().numpy()
