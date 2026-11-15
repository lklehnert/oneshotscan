"""Native labels and consistent RGB/map augmentations for the pinned corpus."""

import numpy as np
import torch
from torch.nn import functional as F

from oneshotscan.data.io import load_mat_array
from research.raw_v3_learning.data import INPUT_HW, TrainingCorpus, reflect_batch
from research.raw_v3_residual.model import guard_proposal, pixel_maps, resize_map


class NativeTrainingCorpus(TrainingCorpus):
    def native_target(self, record):
        path = self.verified_path(f"grid2d/{record['geom_name']}.mat")
        native = np.asarray(load_mat_array(path, "grid2d"), dtype=np.float32)
        if native.shape != (89, 61, 2) or not np.isfinite(native).all():
            raise ValueError("Expected actual finite native89x61 grid2d labels")

        normalized = 2 * native / np.array([487, 711], dtype=np.float32) - 1
        return torch.from_numpy(normalized.transpose(2, 0, 1).copy())


def augment_training(images, anchors, targets):
    """No target-informed acceptance: synthetic anchor noise uses only geometry."""
    batch, device = len(images), images.device
    horizontal, vertical = torch.rand(2, batch, device=device) < 0.5
    reflected, targets = reflect_batch(images, targets, horizontal, vertical)
    _, anchors = reflect_batch(images, anchors, horizontal, vertical)
    images = reflected

    brightness = 0.8 + 0.4 * torch.rand(batch, 1, 1, 1, device=device)
    contrast = 0.85 + 0.3 * torch.rand(batch, 1, 1, 1, device=device)
    saturation = 0.8 + 0.4 * torch.rand(batch, 1, 1, 1, device=device)
    mean = images.mean(dim=(-2, -1), keepdim=True)
    images = (images - mean) * contrast + mean
    grey = images.mean(dim=1, keepdim=True)
    images = ((grey + saturation * (images - grey)) * brightness).clamp(0, 1)

    anchors = resize_map(anchors, targets.shape[-2:]).clone()
    perturb = torch.rand(batch, device=device) < 0.5
    noise = (torch.rand(batch, 2, 3, 3, device=device) * 2 - 1) * 6
    noise = F.interpolate(
        noise, size=targets.shape[-2:], mode="bilinear", align_corners=True
    )
    noise *= anchors.new_tensor([2 / 487, 2 / 711])[None, :, None, None]
    for index in torch.nonzero(perturb).flatten().tolist():
        proposal = anchors[index] + noise[index]
        try:
            _, failure = guard_proposal(
                pixel_maps(anchors[index], INPUT_HW),
                pixel_maps(proposal, INPUT_HW),
                INPUT_HW,
            )
        except ValueError:
            failure = "invalid-original-anchor"

        if failure is None:
            anchors[index] = proposal
    return images, anchors, targets
