"""Foreground ROI sampling and classical inversion of image-to-paper queries."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

from oneshotscan.geometry.cloud import regularize_cloud
from oneshotscan.geometry.compact_grid import transform_points
from oneshotscan.geometry.forward_query import load_forward_checkpoint
from oneshotscan.roi.model import load_roi_checkpoint
from oneshotscan.roi.sampling import sample_image_queries


ALLOWED_SOURCES = {"doc3d", "uvdoc", "uvdoc-raw"}


def boundary_queries(mask, count=256):
    """Sample the predicted contour independently of ROI values and annotations."""
    mask = np.asarray(mask)

    if mask.ndim != 2 or mask.dtype != np.bool_ or type(count) is not int or count < 4:
        raise ValueError(
            "Boundary queries need a boolean mask and at least four points"
        )

    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )

    if not contours:
        raise ValueError("The predicted foreground has no boundary")

    contour = max(contours, key=cv2.contourArea)[:, 0]
    positions = np.linspace(0, len(contour), count, endpoint=False).astype(int)
    points = contour[positions].astype(np.float32)
    return points / (np.asarray(mask.shape[::-1], dtype=np.float32) - 1)


class ForwardQueryPredictor:
    """Encode both inputs once; use the learned heatmap only for IMAGE sampling."""

    def __init__(
        self,
        query_checkpoint,
        roi_checkpoint,
        *,
        device="cpu",
        query_count=4096,
        contour_count=256,
        uniform_fraction=0.25,
        smoothing=0.2,
        grid_hw=(65, 49),
    ):
        self.model, self.metadata = load_forward_checkpoint(query_checkpoint)
        self.roi, self.roi_metadata = load_roi_checkpoint(roi_checkpoint)

        for metadata in (self.metadata, self.roi_metadata):
            sources = set(metadata.get("training_sources", []))

            if not sources or not sources <= ALLOWED_SOURCES:
                raise ValueError(
                    "Forward/ROI assets require Doc3D/UVDoc-only provenance"
                )

        if (
            self.model.config.input_size != self.roi.config.input_size
            or not self.metadata.get("manifest_sha256")
            or self.metadata["manifest_sha256"]
            != self.roi_metadata.get("manifest_sha256")
        ):
            raise ValueError(
                "Forward and ROI models need matching input frames and corpus"
            )

        if type(query_count) is not int or query_count < 64:
            raise ValueError("Forward inference needs at least 64 interior queries")

        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.roi.to(self.device).eval()
        self.query_count = query_count
        self.contour_count = contour_count
        self.uniform_fraction = uniform_fraction
        self.smoothing = smoothing
        self.grid_hw = grid_hw
        self.hashes = {
            "forward_query": hashlib.sha256(
                Path(query_checkpoint).read_bytes()
            ).hexdigest(),
            "roi": hashlib.sha256(Path(roi_checkpoint).read_bytes()).hexdigest(),
        }

    def predict(self, photo, boundary, *, seed=131, roi_prediction=None):
        if roi_prediction is None:
            from oneshotscan.roi.model import predict_roi

            roi_prediction = predict_roi(self.roi, photo, boundary)

        prepared = roi_prediction["foreground"]
        rgb = torch.from_numpy(prepared.rgb.transpose(2, 0, 1).copy())[None].to(
            self.device
        )
        mask = torch.from_numpy(prepared.mask.copy())[None, None].to(self.device)
        heatmap = torch.from_numpy(roi_prediction["foreground_heatmap"])

        with torch.inference_mode():
            samples = sample_image_queries(
                heatmap,
                prepared.mask,
                self.query_count,
                uniform_fraction=self.uniform_fraction,
                generator=torch.Generator().manual_seed(seed),
            )
            anchors = torch.from_numpy(
                boundary_queries(prepared.mask, self.contour_count)
            )[None]
            image_xy = torch.cat((samples, anchors), 1).to(self.device)
            paper_uv, shape = self.model.query_chunks(rgb, mask, image_xy)

        fitted = regularize_cloud(
            image_xy[0].cpu().numpy(),
            paper_uv[0].cpu().numpy(),
            shape[0].cpu().numpy(),
            grid_hw=self.grid_hw,
            smoothing=self.smoothing,
        )
        grid_xy = transform_points(fitted["xy_unit"], prepared.unit_to_photo)
        native_heatmap = roi_prediction["heatmap"]
        return {
            "xy": grid_xy,
            "shape_canonical": fitted["shape_canonical"],
            "roi_heatmap": native_heatmap,
            "image_query_xy": transform_points(
                image_xy[0].cpu().numpy(), prepared.unit_to_photo
            ),
            "predicted_paper_uv": paper_uv[0].cpu().numpy(),
            "source": "ordinary RGB image-to-paper queries with learned foreground ROI",
            "inference_inputs": ["ordinary RGB", "predicted RGB boundary"],
            "shape_frame": "learned relative material axes; not metric camera XYZ",
            "diagnostics": {
                **fitted["diagnostics"],
                "query_direction": "IMAGE xy to PAPER uv",
                "interior_queries": self.query_count,
                "boundary_queries": self.contour_count,
                "uniform_sampling_fraction": self.uniform_fraction,
                "roi_sampling_fraction": 1 - self.uniform_fraction,
                "sampling_seed": seed,
                "sampling_method": "probability-mixture draws with replacement and subpixel jitter",
                "query_coordinates": "predictions.npz:image_query_xy",
                "paper_predictions": "predictions.npz:predicted_paper_uv",
                "fitted_lattice_role": "classical backward-map regularization and resampling",
                "foreground_roi_outside_zero": bool(
                    (native_heatmap[~boundary["mask"]] == 0).all()
                ),
                "foreground_roi_inside_positive": bool(
                    (native_heatmap[boundary["mask"]] > 0).all()
                ),
                "encoders_evaluated_once": True,
                "model_sha256": self.hashes,
                "ground_truth_used": False,
                "marker_channel_used": False,
            },
        }
