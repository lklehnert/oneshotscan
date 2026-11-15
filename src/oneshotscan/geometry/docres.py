"""Published DocRes DEWARPING coordinates only, with its RGB-only mask prompt.

No restoration RGB channel, thresholded text or corrected lighting is rendered.
The public weights and all architecture notices are pinned and retained.
"""

from contextlib import nullcontext
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.resample import as_float_image


DOCRES_SHA256 = "1d6a89d754fe1e58ffd1865eab0ef3f03344798d39197b2d9a77ce4fbc8c02fd"
MASK_SHA256 = "7c2dc15a6b0e613adf7c3a794891f44caef544b92c5898ac610ae689e9cd9085"


def verified_state(path, expected):
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Pinned geometry checkpoint hash differs: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = payload["model_state"]
    return {key.removeprefix("module."): value for key, value in state.items()}


class ForegroundMask(nn.Module):
    """Single-image DeepLab path; exact official state names, no network loader."""

    def __init__(self):
        super().__init__()
        from oneshotscan._vendor.docres.aspp import ASPP
        from oneshotscan._vendor.docres.decoder import Decoder
        from oneshotscan._vendor.docres.resnet import ResNet101

        self.backbone = ResNet101(16, nn.BatchNorm2d, pretrained=False)
        self.aspp = ASPP("resnet", 16, nn.BatchNorm2d)
        self.decoder = Decoder(1, "resnet", nn.BatchNorm2d)

    def forward(self, image):
        high, low = self.backbone(image)
        prediction = self.decoder(self.aspp(high), low)
        return F.interpolate(
            prediction, size=image.shape[-2:], mode="bilinear", align_corners=True
        )


def base_coordinates(size=256):
    """Official index/size convention, NOT linspace endpoints or a displacement."""
    x, y = np.meshgrid(np.arange(size), np.arange(size))
    return np.stack([x, y], axis=-1).astype(np.float32) / size


class PaperMaskPredictor:
    """Reusable pinned foreground model, independent of either geometry model."""

    checkpoint_sha256 = MASK_SHA256

    def __init__(self, checkpoint, *, device="cpu"):
        if device not in {"cpu", "cuda"}:
            raise ValueError("Mask device must be cpu or cuda")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA mask requested but unavailable")
        self.device = torch.device(device)
        # Materialize the pinned tensors directly, not a second randomly
        # initialized 237 MB parameter copy. Important on small CPU guests.
        with torch.device("meta"):
            self.model = ForegroundMask()
        self.model.load_state_dict(
            verified_state(checkpoint, MASK_SHA256), strict=True, assign=True
        )
        self.model.to(device).eval()

    def predict(self, photo):
        photo = as_float_image(photo)
        if photo.ndim != 3 or photo.shape[-1] != 3 or min(photo.shape[:2]) < 2:
            raise ValueError("Foreground inference requires RGB at least2x2")
        return self.predict_rgb8(np.rint(photo * 255).astype(np.uint8))

    def predict_rgb8(self, rgb8):
        h, w = rgb8.shape[:2]
        analysis = cv2.GaussianBlur(cv2.resize(rgb8, (448, 448)), (15, 15), 0)
        tensor = (
            torch.from_numpy(analysis.transpose(2, 0, 1).copy())[None].float() / 255
        )
        portable = (
            torch.backends.mkldnn.flags(enabled=False)
            if self.device.type == "cpu"
            else nullcontext()
        )
        nnpack = (
            torch.backends.nnpack.flags(enabled=False)
            if self.device.type == "cpu"
            else nullcontext()
        )
        with torch.inference_mode(), portable, nnpack:
            probability = self.model(tensor.to(self.device))[:, :1]
            probability = (
                F.interpolate(probability, (h, w), mode="nearest")[0, 0].cpu().numpy()
            )
        mask = (probability * 255).astype(np.uint8)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.erode(cv2.dilate(mask, kernel, iterations=3), kernel, iterations=3)
        mask[mask > 100] = 255
        mask[mask < 100] = 0
        return mask


def smooth_coordinates(normalized, iterations=15):
    """Official geometry smoothing, never smoothing source RGB."""
    for _ in range(iterations):
        normalized = cv2.blur(normalized, (3, 3), borderType=cv2.BORDER_REPLICATE)
    return normalized


class DocResPredictor:
    backend = "published-docres-geometry-raw-v2"

    def __init__(self, checkpoint, mask_checkpoint, *, device="cpu", foreground=None):
        if device not in {"cpu", "cuda"}:
            raise ValueError("Geometry device must be cpu or cuda")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        from oneshotscan._vendor.docres.restormer import Restormer

        self.device = torch.device(device)
        self.foreground = foreground or PaperMaskPredictor(
            mask_checkpoint, device=device
        )
        self.model = Restormer(
            inp_channels=6,
            out_channels=3,
            dim=48,
            num_blocks=[2, 3, 3, 4],
            num_refinement_blocks=4,
            heads=[1, 2, 4, 8],
            ffn_expansion_factor=2.66,
            bias=False,
            LayerNorm_type="WithBias",
            dual_pixel_task=True,
        )
        self.model.load_state_dict(
            verified_state(checkpoint, DOCRES_SHA256), strict=True
        )
        self.model.to(device).eval()
        self.checkpoint_sha256 = DOCRES_SHA256

    def _foreground(self, rgb8):
        return self.foreground.predict_rgb8(rgb8)

    def predict_frame(self, photo):
        photo = as_float_image(photo)
        if photo.ndim != 3 or photo.shape[-1] != 3 or min(photo.shape[:2]) < 2:
            raise ValueError("DocRes needs RGB at least2x2")
        h, w = photo.shape[:2]
        rgb8 = np.rint(photo * 255).astype(np.uint8)
        portable = (
            torch.backends.mkldnn.flags(enabled=False)
            if self.device.type == "cpu"
            else nullcontext()
        )
        nnpack = (
            torch.backends.nnpack.flags(enabled=False)
            if self.device.type == "cpu"
            else nullcontext()
        )
        with torch.inference_mode(), portable, nnpack:
            mask = self._foreground(rgb8)
            # DocRes's restoration backbone was trained with BGR, unlike its mask net.
            bgr = rgb8[..., ::-1].copy()
            bgr[mask == 0] = 0
            image = cv2.resize(bgr, (256, 256)).astype(np.float32) / 255
            prompt = np.concatenate(
                [base_coordinates(), cv2.resize(mask, (256, 256))[..., None] / 255],
                axis=-1,
            )
            analysis = np.concatenate([image, prompt], axis=-1).astype(np.float32)
            tensor = torch.from_numpy(analysis.transpose(2, 0, 1).copy())[None]
            # Discard third channel; it is never interpreted as captured texture.
            displacement = (
                self.model(tensor.to(self.device))[0, :2]
                .cpu()
                .numpy()
                .transpose(1, 2, 0)
            )
        normalized = smooth_coordinates(displacement + base_coordinates())
        xy = normalized.astype(np.float64) * [w, h]
        if not np.isfinite(xy).all():
            raise ValueError("DocRes returned nonfinite geometry")
        return {
            "xy": xy,
            "grid_alignment": "opencv",
            "foreground_mask": mask > 0,
            "geometry_diagnostics": {
                "mask_checkpoint_sha256": MASK_SHA256,
                "foreground_fraction": float(np.mean(mask > 0)),
                "coordinate_convention": "official index/256 + displacement; x*W,y*H;15 geometry blurs",
            },
        }
