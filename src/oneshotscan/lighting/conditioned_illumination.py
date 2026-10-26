"""Model 5: bounded lighting correction conditioned on geometry and SH."""

from dataclasses import asdict
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.lighting.illumination_paper import (
    PaperAwareShadowUNet,
    PaperShadowConfig,
)
from oneshotscan.lighting.illumination_shadow import shadow_prior
from oneshotscan.lighting.illumination_shadow_inference import ShadowCorrectionResult
from oneshotscan.lighting.illumination_model import to_srgb
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.lighting.spherical_lighting import (
    BASIS_NAMES,
    geometry_context,
    load_sh_checkpoint,
    render_irradiance,
)


SCHEMA = "oneshotscan-geometry-sh-correction-v1"


class ConditionedCorrectionNet(nn.Module):
    """Retain the selected paper model and learn a small conditional residual."""

    def __init__(self, paper_model=None, *, paper_config=None):
        super().__init__()
        self.paper = (
            paper_model
            if paper_model is not None
            else PaperAwareShadowUNet(paper_config or PaperShadowConfig())
        )
        self.paper.requires_grad_(False)
        self.config = self.paper.config
        self.input = nn.Conv2d(18, 16, 1)
        self.residual = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1, groups=16),
            nn.ReLU6(),
            nn.Conv2d(16, 16, 1),
            nn.ReLU6(),
            nn.Conv2d(16, 16, 3, padding=1, groups=16),
            nn.ReLU6(),
            nn.Conv2d(16, 16, 1),
            nn.ReLU6(),
        )
        self.head = nn.Conv2d(16, 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def train(self, mode=True):
        super().train(mode)
        self.paper.eval()
        return self

    def forward(self, image, prior, support, geometry, coefficients):
        if (
            image.ndim != 4
            or image.shape[1] != 3
            or prior.shape != image.shape
            or support.shape != (image.shape[0], 1, *image.shape[2:])
            or geometry.shape != (image.shape[0], 8, *image.shape[2:])
            or coefficients.shape != (image.shape[0], 3, 9)
        ):
            raise ValueError(
                "Conditional correction needs RGB/prior, support, geometry and RGB SH"
            )

        with torch.no_grad():
            base = self.paper(image, prior, support)

        diffuse_linear = render_irradiance(coefficients, geometry[:, :3]).clamp(
            0.005, 1
        )
        diffuse = to_srgb(diffuse_linear)
        features = torch.cat((image, base, geometry, diffuse, support), dim=1)
        feature = self.residual(F.relu6(self.input(features)))
        delta = np.log(1.5) * torch.tanh(self.head(feature))
        return (base * torch.exp(delta)).clamp(self.config.minimum_field, 1)


def save_conditioned_checkpoint(path, model, metadata):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "schema": SCHEMA,
            "paper_config": asdict(model.config),
            "state_dict": model.state_dict(),
            "metadata": metadata,
        },
        temporary,
    )
    temporary.replace(path)


def load_conditioned_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if checkpoint.get("schema") != SCHEMA:
        raise ValueError("Expected a geometry/SH-conditioned correction checkpoint")

    model = ConditionedCorrectionNet(
        paper_config=PaperShadowConfig(**checkpoint["paper_config"])
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint["metadata"]


def load_correction_checkpoint(path):
    """Load one of the explicitly supported, field-only correction schemas."""
    from oneshotscan.lighting.mobile_correction import (
        SCHEMA as MOBILE_SCHEMA,
        MobileCorrectionConfig,
        MobileCorrectionNet,
    )

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    schema = checkpoint.get("schema")

    if schema == MOBILE_SCHEMA:
        model = MobileCorrectionNet(MobileCorrectionConfig(**checkpoint["config"]))
    elif schema == SCHEMA:
        model = ConditionedCorrectionNet(
            paper_config=PaperShadowConfig(**checkpoint["paper_config"])
        )
    else:
        raise ValueError("Expected a supported geometry/SH correction checkpoint")

    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint["metadata"]


class LightingStages:
    """Run models 4 and 5 after geometric resampling, with no reference images."""

    def __init__(self, sh_checkpoint, correction_checkpoint, *, device="cpu"):
        self.sh, self.sh_metadata = load_sh_checkpoint(sh_checkpoint)
        self.correction, self.correction_metadata = load_correction_checkpoint(
            correction_checkpoint
        )
        self.device = torch.device(device)
        self.sh.to(self.device).eval()
        self.correction.to(self.device).eval()
        self.hashes = {
            "spherical_lighting": hashlib.sha256(
                Path(sh_checkpoint).read_bytes()
            ).hexdigest(),
            "conditioned_correction": hashlib.sha256(
                Path(correction_checkpoint).read_bytes()
            ).hexdigest(),
        }

        for metadata in (self.sh_metadata, self.correction_metadata):
            sources = set(metadata.get("training_sources", []))

            if not sources or not sources <= {"doc3d", "uvdoc", "uvdoc-raw"}:
                raise ValueError("Lighting assets need Doc3D/UVDoc-only provenance")

        if (
            self.correction_metadata.get("sh_checkpoint_sha256")
            != self.hashes["spherical_lighting"]
        ):
            raise ValueError(
                "Correction weights were not trained with this SH predictor"
            )

    def correct(self, scan_rgb, valid, grid_prediction):
        image = as_float_image(scan_rgb)
        valid = np.asarray(valid, dtype=bool)

        if image.ndim != 3 or image.shape[-1] != 3 or valid.shape != image.shape[:2]:
            raise ValueError("Lighting correction needs scan RGB and matching validity")

        start = time.perf_counter()
        geometry, geometry_diagnostics = geometry_context(
            grid_prediction, image.shape[:2]
        )
        tensor = torch.from_numpy(image.transpose(2, 0, 1).copy())[None].to(self.device)
        present = torch.from_numpy(valid.copy())[None, None].to(self.device)
        context = torch.from_numpy(geometry.transpose(2, 0, 1).copy())[None].to(
            self.device
        )
        height, width = image.shape[:2]
        padding = (0, (-width) % 8, 0, (-height) % 8)
        padded = F.pad(tensor, padding, mode="replicate")
        supported = F.pad(present.float(), padding)
        context = F.pad(context, padding, mode="replicate")

        with torch.no_grad():
            prior, support = shadow_prior(padded, supported[:, 0].bool())
            coefficients = self.sh(padded, context[:, :3], supported)
            field = self.correction(padded, prior, support, context, coefficients)

        field = field[0, :, :height, :width].cpu().numpy().transpose(1, 2, 0)
        confidence = support[0, 0, :height, :width].cpu().numpy()
        gain = np.minimum(
            self.correction.config.paper_white / np.maximum(field, 0.001),
            self.correction.config.max_gain,
        )
        corrected = np.clip(image * gain, 0, 1).astype(np.float32)
        corrected[~valid] = image[~valid]
        gain[~valid] = 1
        limited = (
            self.correction.config.paper_white / np.maximum(field, 0.001)
            > self.correction.config.max_gain
        ).any(axis=-1) & valid
        values = coefficients[0].cpu().numpy()
        from oneshotscan.lighting.mobile_correction import MobileCorrectionNet

        mobile = isinstance(self.correction, MobileCorrectionNet)
        diagnostics = {
            "backend": (
                "mobile continuous geometry/SH-conditioned field"
                if mobile
                else "geometry/SH-conditioned paper-aware correction"
            ),
            "correction_architecture": type(self.correction).__name__,
            "correction_space": "encoded",
            "model_sha256": self.hashes,
            "spherical_harmonic_basis": list(BASIS_NAMES),
            "diffuse_irradiance_coefficients_rgb": values.tolist(),
            "coefficient_space": "linear RGB irradiance in the predicted material frame",
            "illumination_field_space": "encoded RGB multiplicative field",
            "sh_limit": "low-frequency diffuse component; local residual handles other shading",
            "unobservable_lighting": "absolute intensity/albedo and world-space directions remain ambiguous",
            "geometry": geometry_diagnostics,
            "geometry_changed": False,
            "content_generation": False,
            "parameters": sum(p.numel() for p in self.sh.parameters())
            + sum(p.numel() for p in self.correction.parameters()),
            "total_ms": 1000 * (time.perf_counter() - start),
            "mobile_latency_measured": False,
        }
        result = ShadowCorrectionResult(
            corrected,
            field,
            gain.astype(np.float32),
            confidence,
            valid,
            limited,
            diagnostics,
        )
        return result, values
