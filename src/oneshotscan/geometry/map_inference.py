"""Shared photo-only input and source-frame conversion for learned sampling maps."""

import numpy as np
import torch

from oneshotscan.geometry.compact_grid import transform_points
from oneshotscan.geometry.foreground import isolate_foreground


@torch.no_grad()
def predict_backward_map(model, photo, boundary):
    prepared = isolate_foreground(photo, boundary, input_size=model.config.input_size)
    device = next(model.parameters()).device
    rgb = torch.from_numpy(prepared.rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
    mask = torch.from_numpy(prepared.mask[None, None].astype(np.float32)).to(device)
    unit_xy, relative_shape = model(rgb, mask)
    unit_xy = unit_xy[0].permute(1, 2, 0).cpu().numpy()
    relative_shape = relative_shape[0].permute(1, 2, 0).cpu().numpy()
    source_xy = transform_points(unit_xy, prepared.unit_to_photo)

    if not np.isfinite(source_xy).all() or not np.isfinite(relative_shape).all():
        raise ValueError("The learned sampling map produced nonfinite geometry")

    diagnostics = {
        **model.describe_mapping(),
        "input_contract": "ordinary unmarked RGB and its predicted boundary",
        "mapping_direction": "paper UV to source-photo XY",
        "grid_hw": list(model.config.grid_hw),
        "encoder_input_hw": [model.config.input_size, model.config.input_size],
        "learned_roi_sampling_used": False,
        "learned_rgb_output": False,
        "shape_scope": "relative shape prediction; absolute physical depth is unidentifiable",
    }
    return {
        "xy": source_xy,
        "shape_canonical": relative_shape,
        "source_xy_unit": unit_xy,
        "paper_lattice_uv": model.material[0].permute(1, 2, 0).cpu().numpy(),
        "diagnostics": diagnostics,
    }


class DenseGridPredictor:
    def __init__(self, checkpoint, *, device="cpu"):
        if device not in {"cpu", "cuda"}:
            raise ValueError("Direct sampling-map prediction requires CPU or CUDA")

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA sampling-map prediction requested but unavailable")

        from oneshotscan.geometry.dense_map import load_dense_checkpoint

        self.model, self.metadata = load_dense_checkpoint(checkpoint)
        self.model.to(device).eval()

    def predict(self, photo, boundary, aspect):
        return predict_backward_map(self.model, photo, boundary)
