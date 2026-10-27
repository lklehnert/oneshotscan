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
    from oneshotscan.geometry.dense_map import DenseForwardUNet

    forward_samples = {}
    inversion_diagnostics = {}

    if isinstance(model, DenseForwardUNet):
        inverted = invert_dense_uv(
            unit_xy, relative_shape, prepared.mask, model.config.grid_hw
        )
        unit_xy = inverted["xy_unit"]
        relative_shape = inverted["shape_canonical"]
        forward_samples = {
            "image_query_xy": transform_points(
                inverted["image_xy_unit"], prepared.unit_to_photo
            ),
            "predicted_paper_uv": inverted["paper_uv"],
        }
        inversion_diagnostics = inverted["diagnostics"]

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
        **inversion_diagnostics,
    }
    return {
        "xy": source_xy,
        "shape_canonical": relative_shape,
        "source_xy_unit": unit_xy,
        "paper_lattice_uv": model.material[0].permute(1, 2, 0).cpu().numpy(),
        "diagnostics": diagnostics,
        **forward_samples,
    }


def invert_dense_uv(paper_uv, relative_shape, mask, grid_hw, *, maximum_points=8192):
    """Invert visible, predicted UV observations with a classical smooth fit.

    Samples are deterministic image-space foreground observations. Predictions
    outside the material domain are recorded and excluded, never clipped into
    apparent boundary measurements. The rectifier independently checks page
    coverage and map topology after fitting.
    """
    import cv2

    from oneshotscan.geometry.cloud import regularize_cloud

    uv = np.asarray(paper_uv)
    shape = np.asarray(relative_shape)
    mask = np.asarray(mask)

    if (
        uv.shape != (*mask.shape, 2)
        or shape.shape != (*mask.shape, 3)
        or mask.ndim != 2
        or mask.dtype != np.bool_
        or type(maximum_points) is not int
        or maximum_points < 16
        or not np.isfinite(uv).all()
        or not np.isfinite(shape).all()
    ):
        raise ValueError(
            "Dense inversion requires finite, matched UV/shape fields and a mask"
        )

    inside = mask & ((uv >= 0) & (uv <= 1)).all(axis=-1)
    foreground_indices = np.flatnonzero(inside)

    if len(foreground_indices) < 16:
        raise ValueError("Dense UV prediction has insufficient material-domain support")

    rng = np.random.default_rng(743)
    selected = rng.choice(
        foreground_indices,
        size=min(maximum_points, len(foreground_indices)),
        replace=False,
    )
    edge = inside & ~cv2.erode(
        inside.astype(np.uint8), np.ones((3, 3), np.uint8)
    ).astype(bool)
    edge_indices = np.flatnonzero(edge)

    if len(edge_indices) > 1024:
        edge_indices = edge_indices[
            np.linspace(0, len(edge_indices) - 1, 1024).astype(int)
        ]

    selected = np.unique(np.concatenate((selected, edge_indices)))
    rows, columns = np.unravel_index(selected, mask.shape)
    image_xy = np.stack(
        (columns / (mask.shape[1] - 1), rows / (mask.shape[0] - 1)), axis=-1
    )
    predicted_uv = uv[rows, columns]
    result = regularize_cloud(
        image_xy, predicted_uv, shape[rows, columns], grid_hw=grid_hw, smoothing=0.2
    )
    result.update(image_xy_unit=image_xy, paper_uv=predicted_uv)
    result["diagnostics"].update(
        sampling="deterministic uniform foreground observations plus foreground-edge observations",
        dense_field_hw=list(mask.shape),
        predicted_foreground_pixels=int(mask.sum()),
        excluded_out_of_material_domain=int((mask & ~inside).sum()),
        raw_mapping_direction="source-image XY to material UV",
        learned_roi_sampling_used=False,
    )
    return result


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
