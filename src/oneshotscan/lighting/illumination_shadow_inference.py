"""Apply a two-scale lighting field without changing source pixels or geometry."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch

from oneshotscan.data.io import read_rgb, write_json, write_rgb
from oneshotscan.lighting.illumination import linear_to_srgb, srgb_to_linear
from oneshotscan.lighting.illumination_shadow import (
    load_shadow_checkpoint,
    shadow_prior,
)
from oneshotscan.geometry.resample import as_float_image


WORK_HW = (640, 448)


@dataclass
class ShadowCorrectionResult:
    image: np.ndarray
    field: np.ndarray
    gain: np.ndarray
    confidence: np.ndarray
    valid: np.ndarray
    limited: np.ndarray
    diagnostics: dict
    paper_probability: np.ndarray | None = None
    paper_selected: np.ndarray | None = None


def normalize_with_shadow(image, valid, model):
    started = time.perf_counter()
    image = as_float_image(image)
    valid = np.asarray(valid, dtype=bool)

    if image.ndim != 3 or image.shape[-1] != 3 or valid.shape != image.shape[:2]:
        raise ValueError("Shadow correction needs RGB and a same-size HW validity mask")

    if not valid.any():
        raise ValueError("Shadow correction needs visible valid pixels")

    from oneshotscan.lighting.illumination_native import NativeShadowUNet

    from oneshotscan.lighting.illumination_paper import PaperAwareShadowUNet

    paper_aware = isinstance(model, PaperAwareShadowUNet)
    native_detail = isinstance(model, (NativeShadowUNet, PaperAwareShadowUNet))

    if native_detail:
        height, width = image.shape[:2]
        bottom, right = (-height) % 8, (-width) % 8
        prepared = cv2.copyMakeBorder(image, 0, bottom, 0, right, cv2.BORDER_REPLICATE)
        prepared_valid = np.pad(valid, ((0, bottom), (0, right)), constant_values=False)
    else:
        prepared = np.clip(
            cv2.resize(image, WORK_HW[::-1], interpolation=cv2.INTER_AREA), 0, 1
        )
        prepared_valid = (
            cv2.resize(
                valid.astype(np.uint8), WORK_HW[::-1], interpolation=cv2.INTER_NEAREST
            )
            > 0
        )
    tensor = torch.from_numpy(np.ascontiguousarray(prepared.transpose(2, 0, 1)))[None]
    present = torch.from_numpy(prepared_valid)[None]
    device = next(model.parameters()).device
    tensor, present = tensor.to(device), present.to(device)
    previous = model.training
    model.eval()

    paper_probability = None
    paper_selected = None

    with torch.no_grad():
        prior, support = shadow_prior(tensor, present)

        if paper_aware:
            field_tensor, paper_logits, paper_mask = model.predict_fields(
                tensor, prior, support
            )
            paper_probability = torch.sigmoid(paper_logits)[0, 0].cpu().numpy()
            paper_selected = paper_mask[0, 0].cpu().numpy()
        else:
            field_tensor = model(tensor, prior, support)

        field = field_tensor[0].cpu().numpy().transpose(1, 2, 0)
        confidence = support[0, 0].cpu().numpy()

    model.train(previous)

    if native_detail:
        field = field[:height, :width]
        confidence = confidence[:height, :width]

        if paper_aware:
            paper_probability = paper_probability[:height, :width]
            paper_selected = paper_selected[:height, :width] & valid

    else:
        field = cv2.resize(field, image.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        confidence = cv2.resize(
            confidence, image.shape[1::-1], interpolation=cv2.INTER_LINEAR
        )
    config = model.config
    encoded = config.correction_space == "encoded"
    white = (
        config.paper_white if encoded else ((config.paper_white + 0.055) / 1.055) ** 2.4
    )
    requested = white / np.maximum(field, config.minimum_field)
    gain = np.minimum(requested, config.max_gain).astype(np.float32)
    gain[~valid] = 1.0
    values = image if encoded else srgb_to_linear(image)
    corrected = (
        np.clip(values * gain, 0, 1) if encoded else linear_to_srgb(values * gain)
    )
    corrected[~valid] = image[~valid]
    confidence[~valid] = 0.0
    limited = valid & (requested.max(axis=-1) > config.max_gain)
    diagnostics = {
        "method": (
            "paper-aware-native-unet-shadow-field"
            if paper_aware
            else (
                "native-detail-unet-shadow-field"
                if native_detail
                else "two-scale-unet-shadow-field"
            )
        ),
        "correction_space": config.correction_space,
        "config": asdict(config),
        "field_resolution_hw": list(prepared.shape[:2]),
        "native_detail": native_detail,
        "source_rescaled": not native_detail,
        "paper_aware": paper_aware,
        "selected_paper_fraction": (
            float(paper_selected[valid].mean()) if paper_aware else None
        ),
        "paper_probability_kind": (
            "uncalibrated learned white-paper probability" if paper_aware else None
        ),
        "global_context_hw": [320, 224],
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "confidence_kind": "uncalibrated observed-envelope support; not a correction gate",
        "gain_limited_fraction": float(limited[valid].mean()),
        "geometry_changed": False,
        "content_generation": False,
        "total_ms": 1000 * (time.perf_counter() - started),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    return ShadowCorrectionResult(
        corrected,
        field,
        gain,
        confidence,
        valid,
        limited,
        diagnostics,
        paper_probability,
        paper_selected,
    )


def save_shadow_correction(output, result):
    output = Path(output)

    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Shadow correction output must be new or verified empty")

    output.mkdir(parents=True, exist_ok=True)
    write_rgb(output / "corrected.png", result.image)
    encoded = result.diagnostics["correction_space"] == "encoded"
    display = result.field if encoded else linear_to_srgb(result.field)
    write_rgb(output / "illumination.png", display)
    write_rgb(output / "confidence.png", result.confidence)
    write_rgb(output / "correction-limited.png", result.limited.astype(np.float32))
    paper_arrays = {}

    if result.paper_probability is not None:
        write_rgb(output / "paper-probability.png", result.paper_probability)
        write_rgb(
            output / "selected-paper.png", result.paper_selected.astype(np.float32)
        )
        paper_arrays = {
            "paper_probability": result.paper_probability,
            "paper_selected": result.paper_selected,
        }

    np.savez_compressed(
        output / "illumination.npz",
        illumination_field_rgb=result.field,
        gain_rgb=result.gain,
        field_space=np.array(result.diagnostics["correction_space"]),
        confidence=result.confidence,
        valid=result.valid,
        limited=result.limited,
        **paper_arrays,
    )
    write_json(output / "illumination.json", result.diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--valid", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    arguments = parser.parse_args()
    output = Path(arguments.output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Shadow experiment inference requires a fresh directory")

    if arguments.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA inference requested but unavailable")

    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    from oneshotscan.lighting.illumination_native import (
        SCHEMA as NATIVE_SCHEMA,
        load_native_checkpoint,
    )

    schema = torch.load(
        arguments.checkpoint, map_location="cpu", weights_only=True
    ).get("schema")
    from oneshotscan.lighting.illumination_paper import (
        SCHEMA as PAPER_SCHEMA,
        load_paper_checkpoint,
    )

    loader = {
        NATIVE_SCHEMA: load_native_checkpoint,
        PAPER_SCHEMA: load_paper_checkpoint,
    }.get(schema, load_shadow_checkpoint)
    model, metadata = loader(arguments.checkpoint)

    if metadata.get("training_sources") != ["uvdoc-raw"]:
        raise ValueError("Shadow initialization must retain UVDoc-only provenance")

    model.to(arguments.device)
    image_path = Path(arguments.image)
    image = read_rgb(image_path)
    valid = np.asarray(Image.open(arguments.valid).convert("L")) > 0
    result = normalize_with_shadow(image, valid, model)
    result.diagnostics.update(
        {
            "input_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
            "checkpoint_sha256": hashlib.sha256(
                Path(arguments.checkpoint).read_bytes()
            ).hexdigest(),
            "training_manifest_sha256": metadata["manifest_sha256"],
            "training_sources": metadata["training_sources"],
        }
    )
    save_shadow_correction(output, result)


if __name__ == "__main__":
    main()
