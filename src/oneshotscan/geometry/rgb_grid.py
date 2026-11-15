"""Model 3: licensed RGB grid inference, independent of marker channels."""

import hashlib
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch

from oneshotscan._vendor.uvdoc import UVDocnet
from oneshotscan.geometry.resample import as_float_image


UPSTREAM_CHECKPOINT_SHA256 = (
    "7e90861b8a516eb4bc51f84bd889cb77275743d2d1d3ca8091951ec9f2b7da23"
)
UPSTREAM_INPUT_HW = (712, 488)


class RGBGridPredictor:
    """Run published Doc3D/UVDoc-trained weights on a predicted page RGB crop.

    The 3D output is an auxiliary learned shape in the upstream normalized frame.
    It is not camera-frame depth and is never used to infer absolute paper size.
    """

    def __init__(self, checkpoint, *, device="cpu"):
        path = Path(checkpoint)
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()

        if actual_hash != UPSTREAM_CHECKPOINT_SHA256:
            raise ValueError("The pinned RGB grid checkpoint has changed")

        payload = torch.load(path, map_location="cpu", weights_only=True)

        if set(payload) != {"model_state"}:
            raise ValueError("Unexpected upstream RGB checkpoint structure")

        if device not in {"cpu", "cuda"}:
            raise ValueError("Grid execution device must be cpu or cuda")

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA grid inference was requested but is unavailable")

        self.model = UVDocnet(num_filter=32, kernel_size=5)
        self.model.load_state_dict(payload["model_state"], strict=True)
        self.model.to(device).eval()
        self.checkpoint_sha256 = actual_hash
        self.device = torch.device(device)

    def predict_frame(self, photo):
        """Published full-frame inference, without a learned crop or boundary.

        Return integer-centered coordinates in the *original* image. Only the
        geometry input is resized; output texture is never taken from it.
        """
        photo = as_float_image(photo)
        if photo.ndim != 3 or photo.shape[-1] != 3 or min(photo.shape[:2]) < 2:
            raise ValueError("Grid inference needs an RGB image at least 2 x 2")
        resized = cv2.resize(
            photo, UPSTREAM_INPUT_HW[::-1], interpolation=cv2.INTER_LINEAR
        )
        tensor = torch.from_numpy(resized.transpose(2, 0, 1).copy())[None]
        # Minimal VM CPUs may not expose the ISA needed by oneDNN/NNPACK.
        # Scope portable CPU kernels to this forward; do not mutate global flags
        # permanently or change CUDA selection on a requested GPU run.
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
            normalized, auxiliary = self.model(tensor.to(self.device))
        grid = normalized[0].cpu().numpy().transpose(1, 2, 0)
        shape = auxiliary[0].cpu().numpy().transpose(1, 2, 0)
        height, width = photo.shape[:2]
        grid = (grid.astype(np.float64) + 1) * [width - 1, height - 1] / 2
        if not np.isfinite(grid).all() or not np.isfinite(shape).all():
            raise ValueError("The RGB grid model returned nonfinite geometry")
        return {"xy": grid, "shape_normalized": shape}

    def predict(self, photo, boundary, aspect_ratio):
        photo = as_float_image(photo)
        mask = np.asarray(boundary["mask"], dtype=bool)

        if (
            photo.ndim != 3
            or photo.shape[-1] != 3
            or mask.shape != photo.shape[:2]
            or not np.isfinite(aspect_ratio)
            or aspect_ratio <= 0
        ):
            raise ValueError(
                "RGB grid inference needs a page boundary and positive ratio"
            )

        y, x = np.nonzero(mask)

        if not len(x):
            raise ValueError("The RGB page boundary is empty")

        height, width = photo.shape[:2]
        margin = max(4, round(max(np.ptp(x), np.ptp(y)) * 0.03))
        left, right = max(0, int(x.min()) - margin), min(
            width, int(x.max()) + margin + 1
        )
        top, bottom = max(0, int(y.min()) - margin), min(
            height, int(y.max()) + margin + 1
        )
        crop = photo[top:bottom, left:right]
        crop_height, crop_width = crop.shape[:2]
        landscape = aspect_ratio > 1
        oriented = np.rot90(crop).copy() if landscape else crop
        resized = cv2.resize(
            oriented, UPSTREAM_INPUT_HW[::-1], interpolation=cv2.INTER_LINEAR
        )
        tensor = torch.from_numpy(resized.transpose(2, 0, 1).copy())[None].to(
            self.device
        )

        with torch.no_grad():
            normalized, auxiliary = self.model(tensor)

        grid = normalized[0].cpu().numpy().transpose(1, 2, 0)
        shape = auxiliary[0].cpu().numpy().transpose(1, 2, 0)
        oriented_height, oriented_width = oriented.shape[:2]
        grid = (grid + 1) * np.array([oriented_width - 1, oriented_height - 1]) / 2

        if landscape:
            grid = np.stack((crop_width - 1 - grid[..., 1], grid[..., 0]), axis=-1)
            grid = np.rot90(grid, -1).copy()
            shape = np.rot90(shape, -1).copy()

        grid += np.array([left, top])

        if not np.isfinite(grid).all() or not np.isfinite(shape).all():
            raise ValueError("The RGB grid model returned nonfinite geometry")

        return {
            "xy": grid,
            "shape_normalized": shape,
            "crop_xyxy": [left, top, right, bottom],
            "landscape": bool(landscape),
            "checkpoint_sha256": self.checkpoint_sha256,
            "inference_inputs": ["ordinary RGB crop", "predicted aspect orientation"],
            "source": "published UVDoc RGB grid baseline",
        }

    def resources(self):
        """Report device-independent Conv/Linear work for one page, not latency."""
        operations, handles = 0, []

        def count(module, inputs, output):
            nonlocal operations

            if isinstance(module, torch.nn.Conv2d):
                kernel = module.kernel_size[0] * module.kernel_size[1]
                operations += (
                    output.numel() * module.in_channels // module.groups * kernel
                )

            elif isinstance(module, torch.nn.Linear):
                operations += output.numel() * module.in_features

        for module in self.model.modules():
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                handles.append(module.register_forward_hook(count))

        try:
            with torch.no_grad():
                self.model(torch.zeros(1, 3, *UPSTREAM_INPUT_HW, device=self.device))

        finally:
            for handle in handles:
                handle.remove()

        return {
            "parameters": sum(
                parameter.numel() for parameter in self.model.parameters()
            ),
            "conv_linear_macs": operations,
            "input_hw": list(UPSTREAM_INPUT_HW),
            "scope": "one RGB grid forward; excludes activations and other models",
            "mobile_gpu_latency_measured": False,
        }
