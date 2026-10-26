"""Inspectable, white-paper illumination normalization after geometric resampling."""

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from oneshotscan.data.io import read_rgb, write_json, write_rgb
from oneshotscan.geometry.resample import as_float_image


PROFILE = "white-paper-linear-rgb-envelope-v1"


@dataclass(frozen=True)
class IlluminationConfig:
    paper_white: float = 0.97
    max_gain: float = 8.0
    window_fraction: float = 0.018
    chroma_tolerance: float = 0.45
    minimum_background: float = 0.025

    def __post_init__(self) -> None:
        values = np.asarray(list(asdict(self).values()), dtype=float)

        if not np.isfinite(values).all():
            raise ValueError("Illumination settings must be finite")

        if (
            not 0.5 <= self.paper_white <= 0.99
            or not 1.0 <= self.max_gain <= 32.0
            or not 0.005 <= self.window_fraction <= 0.1
            or not 0.05 <= self.chroma_tolerance <= 1.0
            or not 0.001 <= self.minimum_background <= 0.2
        ):
            raise ValueError("Illumination settings are outside the supported range")


@dataclass(frozen=True)
class IlluminationResult:
    image: np.ndarray
    illumination: np.ndarray
    gain: np.ndarray
    confidence: np.ndarray
    paper_support: np.ndarray
    limited: np.ndarray
    sensor_clipping: np.ndarray
    valid: np.ndarray
    diagnostics: dict


def srgb_to_linear(image: np.ndarray) -> np.ndarray:
    image = as_float_image(image)
    return np.where(
        image <= 0.04045,
        image / 12.92,
        ((image + 0.055) / 1.055) ** 2.4,
    ).astype(np.float32)


def linear_to_srgb(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)

    if not np.isfinite(image).all() or np.any(image < 0):
        raise ValueError("Linear RGB values must be finite and nonnegative")

    image = np.minimum(image, 1.0)
    return np.clip(
        np.where(
            image <= 0.0031308,
            12.92 * image,
            1.055 * image ** (1.0 / 2.4) - 0.055,
        ),
        0.0,
        1.0,
    ).astype(np.float32)


def normalize_illumination(
    image: np.ndarray,
    valid: np.ndarray | None = None,
    config: IlluminationConfig = IlluminationConfig(),
) -> IlluminationResult:
    """Estimate relative paper illumination and apply a bounded RGB gain.

    A local upper envelope removes narrow ink strokes from the lighting estimate.
    Median filtering retains sharp shadow boundaries. Colored regions and dark
    blocks do not supply paper estimates; nearby paper supports their correction.
    Support fades beyond two window widths and vanishes beyond four. This is an
    uncalibrated support heuristic, not a probability of correct intrinsic albedo.
    """
    started = time.perf_counter()
    image = as_float_image(image)

    if image.ndim != 3 or image.shape[-1] != 3 or min(image.shape[:2]) < 5:
        raise ValueError("Illumination normalization requires RGB of at least 5x5")

    if valid is None:
        valid = np.ones(image.shape[:2], dtype=bool)
    else:
        valid = np.asarray(valid)

        if valid.shape != image.shape[:2] or not np.isin(valid, (0, 1)).all():
            raise ValueError("Validity must be an image-sized binary mask")

        valid = valid.astype(bool, copy=True)

    data = srgb_to_linear(image)
    window = max(7, round(min(image.shape[:2]) * config.window_fraction)) | 1
    illumination = np.ones_like(data)
    gain = np.ones_like(data)
    confidence = np.zeros(image.shape[:2], dtype=np.float32)
    paper = np.zeros(image.shape[:2], dtype=bool)
    sensor_clipping = valid & np.any((image <= 0.0) | (image >= 1.0), axis=-1)
    status = "insufficient_paper_support"
    gain_capped = np.zeros(image.shape[:2], dtype=bool)

    if valid.any():
        # Invalid white fill cannot become evidence for paper brightness.
        nearest = distance_transform_edt(
            ~valid, return_distances=False, return_indices=True
        )
        filled = data[tuple(nearest)]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (window, window))
        envelope = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, kernel)
        envelope = cv2.medianBlur(envelope, 5)
        chroma = np.log(np.maximum(envelope, 0.003))
        chroma -= chroma.mean(axis=-1, keepdims=True)
        eligible = valid & (envelope.min(axis=-1) >= config.minimum_background)

        if eligible.sum() >= max(16, int(0.01 * valid.sum())):
            center = np.median(chroma[eligible], axis=0)
            paper = eligible & (
                np.max(np.abs(chroma - center), axis=-1) <= config.chroma_tolerance
            )
            paper &= np.min(data / np.maximum(envelope, 0.003), axis=-1) >= 0.8

        if paper.sum() >= max(16, int(0.01 * valid.sum())):
            distance, nearest = distance_transform_edt(~paper, return_indices=True)
            illumination = envelope[tuple(nearest)]
            confidence = np.clip((4 * window - distance) / (2 * window), 0, 1)
            confidence = (confidence * valid).astype(np.float32)
            target = float(srgb_to_linear(np.full((1, 1), config.paper_white))[0, 0])
            requested_gain = target / np.maximum(illumination, 1e-6)
            gain_capped = valid & np.any(requested_gain > config.max_gain, axis=-1)
            bounded_gain = np.minimum(requested_gain, config.max_gain)
            gain = 1 + (bounded_gain - 1) * confidence[..., None]
            status = "corrected"

    corrected = linear_to_srgb(data * gain)
    unchanged = (confidence == 0) | ~valid
    corrected[unchanged] = image[unchanged]
    limited = valid & ((confidence < 0.5) | gain_capped | sensor_clipping)
    count = max(1, int(valid.sum()))
    diagnostics = {
        "profile": PROFILE,
        "status": status,
        "settings": asdict(config),
        "window_px": window,
        "processing_ms": 1000 * (time.perf_counter() - started),
        "valid_pixels": int(valid.sum()),
        "paper_support_fraction": float(paper.sum() / count),
        "supported_fraction": float(((confidence >= 0.5) & valid).sum() / count),
        "limited_fraction": float(limited.sum() / count),
        "input_sensor_clipping_fraction": float(sensor_clipping.sum() / count),
        "maximum_applied_gain_linear": float(gain.max()),
        "requested_gain_limited_fraction": float(gain_capped.sum() / count),
        "output_channel_clipping_fraction": float(
            ((data * gain > 1) & valid[..., None]).sum() / (3 * count)
        ),
        "confidence_kind": "uncalibrated distance to observed paper support",
        "assumption": "predominantly neutral paper; sRGB transfer function",
        "illumination_units": "estimated paper RGB in linear-light units",
        "albedo_status": "relative reflectance estimate; absolute albedo is unidentifiable",
        "content_generation": False,
        "geometry_changed": False,
        "input_mutated": False,
        "limits": (
            "Large graphics, colored paper, clipped highlights and deep shadows "
            "can remain unresolved"
        ),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    return IlluminationResult(
        corrected,
        illumination.astype(np.float32),
        gain.astype(np.float32),
        confidence,
        paper,
        limited,
        sensor_clipping,
        valid,
        diagnostics,
    )


def normalize_scan_file(
    input_path: str | Path,
    output_directory: str | Path,
    *,
    valid_path: str | Path | None = None,
    config: IlluminationConfig = IlluminationConfig(),
    checkpoint_path: str | Path | None = None,
) -> dict:
    """Write a separate correction bundle without overwriting a geometric scan."""
    input_path = Path(input_path)
    output = Path(output_directory)

    if output.is_symlink() or (output.exists() and any(output.iterdir())):
        raise FileExistsError("Illumination output must be new or verified empty")

    image = read_rgb(input_path)
    valid = None

    if valid_path is not None:
        from PIL import Image

        with Image.open(valid_path) as mask:
            values = np.asarray(mask.convert("L"))

        if not np.isin(values, (0, 255)).all():
            raise ValueError("Validity PNG must contain only 0 and 255")

        valid = values == 255

    learned = {}

    if checkpoint_path is None:
        result = normalize_illumination(image, valid, config)
    else:
        import torch

        from oneshotscan.lighting.illumination_shadow import SCHEMA as SHADOW_SCHEMA
        from oneshotscan.lighting.illumination_native import SCHEMA as NATIVE_SCHEMA
        from oneshotscan.lighting.illumination_paper import SCHEMA as PAPER_SCHEMA

        schema = torch.load(checkpoint_path, map_location="cpu", weights_only=True).get(
            "schema"
        )

        if schema in {SHADOW_SCHEMA, NATIVE_SCHEMA, PAPER_SCHEMA}:
            from dataclasses import replace

            from oneshotscan.lighting.illumination_shadow import load_shadow_checkpoint
            from oneshotscan.lighting.illumination_shadow_inference import (
                normalize_with_shadow,
                save_shadow_correction,
            )

            if schema == PAPER_SCHEMA:
                from oneshotscan.lighting.illumination_paper import (
                    load_paper_checkpoint,
                )

                model, metadata = load_paper_checkpoint(checkpoint_path)
            elif schema == NATIVE_SCHEMA:
                from oneshotscan.lighting.illumination_native import (
                    load_native_checkpoint,
                )

                model, metadata = load_native_checkpoint(checkpoint_path)
            else:
                model, metadata = load_shadow_checkpoint(checkpoint_path)

            model.config = replace(
                model.config, max_gain=min(config.max_gain, model.config.max_gain)
            )
            mask = np.ones(image.shape[:2], dtype=bool) if valid is None else valid
            result = normalize_with_shadow(image, mask, model)
            result.diagnostics.update(
                backend=(
                    "paper-aware-native-unet"
                    if schema == PAPER_SCHEMA
                    else (
                        "native-detail-unet"
                        if schema == NATIVE_SCHEMA
                        else "two-scale-unet"
                    )
                ),
                checkpoint_path=str(checkpoint_path),
                checkpoint_sha256=hashlib.sha256(
                    Path(checkpoint_path).read_bytes()
                ).hexdigest(),
                training_sources=metadata.get("training_sources"),
                training_manifest_sha256=metadata.get("manifest_sha256"),
                input_path=str(input_path),
                input_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
                validity_sha256=(
                    hashlib.sha256(Path(valid_path).read_bytes()).hexdigest()
                    if valid_path is not None
                    else None
                ),
            )
            save_shadow_correction(output, result)
            return result.diagnostics

        from oneshotscan.lighting.illumination_inference import normalize_with_unet
        from oneshotscan.lighting.illumination_model import load_lighting_checkpoint

        model, metadata = load_lighting_checkpoint(checkpoint_path)
        result = normalize_with_unet(image, valid, model, max_gain=config.max_gain)
        learned = {
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": hashlib.sha256(
                Path(checkpoint_path).read_bytes()
            ).hexdigest(),
            "training_sources": metadata.get("training_sources"),
            "training_manifest_sha256": metadata.get("manifest_sha256"),
        }

    diagnostics = {
        **learned,
        **result.diagnostics,
        "input_path": str(input_path),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "validity_sha256": (
            hashlib.sha256(Path(valid_path).read_bytes()).hexdigest()
            if valid_path is not None
            else None
        ),
    }
    output.mkdir(parents=True, exist_ok=True)
    write_rgb(output / "corrected.png", result.image)
    write_rgb(output / "illumination.png", linear_to_srgb(result.illumination))
    write_rgb(output / "confidence.png", result.confidence)
    write_rgb(output / "paper-support.png", result.paper_support.astype(np.float32))
    write_rgb(output / "correction-limited.png", result.limited.astype(np.float32))
    write_rgb(output / "sensor-clipping.png", result.sensor_clipping.astype(np.float32))
    np.savez_compressed(
        output / "illumination.npz",
        illumination_linear_rgb=result.illumination,
        gain_linear_rgb=result.gain,
        confidence=result.confidence,
        paper_support=result.paper_support,
        limited=result.limited,
        sensor_clipping=result.sensor_clipping,
        valid=result.valid,
    )
    diagnostics["corrected_sha256"] = hashlib.sha256(
        (output / "corrected.png").read_bytes()
    ).hexdigest()
    write_json(output / "illumination.json", diagnostics)
    return diagnostics
