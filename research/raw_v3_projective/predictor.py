"""Remove predicted global perspective before asking UVDoc for local geometry."""

import cv2
import numpy as np

from oneshotscan.geometry.framed_grid import FramedGridPredictor
from oneshotscan.pipeline.raw_scan import check_grid


ANALYSIS_HW = (712, 488)


def mask_quadrilateral(mask):
    """One fixed contour policy, without references or a per-capture search."""
    mask = np.asarray(mask, dtype=np.uint8)
    if mask.ndim != 2 or min(mask.shape) < 2:
        raise ValueError("Expected a two-dimensional foreground mask")

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Empty predicted foreground")

    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if area < 0.1 * mask.size:
        raise ValueError("Predicted foreground occupies less than 10% of photo")

    hull = cv2.convexHull(contour)
    quad = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
    if len(quad) != 4 or not cv2.isContourConvex(quad):
        raise ValueError("Predicted hull is not a four-corner outline")

    if area / cv2.contourArea(quad) < 0.8:
        raise ValueError("Four-corner outline poorly explains predicted foreground")

    quad = quad[:, 0].astype(np.float64)
    center = quad.mean(axis=0)
    angle = np.arctan2(quad[:, 1] - center[1], quad[:, 0] - center[0])
    quad = quad[np.argsort(angle)]
    # Source-image convention only. This is not inferred reading orientation.
    start = np.lexsort((quad[:, 1], quad[:, 0] + quad[:, 1]))[0]
    quad = np.roll(quad, -int(start), axis=0)
    if np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1).min() < 0.1 * min(
        mask.shape
    ):
        raise ValueError("Predicted quadrilateral has a very short side")

    return quad


def apply_homography(points, matrix):
    points = np.asarray(points, dtype=np.float64)
    homogeneous = np.concatenate([points, np.ones((*points.shape[:-1], 1))], -1)
    mapped = homogeneous @ np.asarray(matrix, dtype=np.float64).T
    denominator = mapped[..., 2:]
    if not np.isfinite(mapped).all() or np.any(np.abs(denominator) < 1e-8):
        raise ValueError("Projective coordinates cross or approach infinity")

    if np.any(denominator > 0) and np.any(denominator < 0):
        raise ValueError("Projective domain crosses the horizon")

    return mapped[..., :2] / denominator


def analysis_homography(quad):
    height, width = ANALYSIS_HW
    destination = np.array([[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]])
    destination *= [width - 1, height - 1]
    matrix = cv2.getPerspectiveTransform(
        np.asarray(quad, dtype=np.float32), destination.astype(np.float32)
    )
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
        raise ValueError("Degenerate predicted projective transform")

    inverse = np.linalg.inv(matrix)
    canvas = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
    )
    apply_homography(canvas, inverse)
    return matrix, inverse


class ProjectiveGridPredictor:
    """Analysis RGB may be warped; returned coordinates always address original RGB."""

    def __init__(self, predictor, foreground, *, multiple_views=True):
        self.foreground = foreground
        self.analysis_predictor = FramedGridPredictor(
            predictor, multiple_views=multiple_views, safe_fallback=True
        )
        self.fallback = FramedGridPredictor(
            predictor, foreground=foreground, safe_fallback=True
        )
        self.checkpoint_sha256 = predictor.checkpoint_sha256

    def predict_frame(self, photo):
        photo = np.asarray(photo)
        try:
            mask = self.foreground.predict(photo) > 0
            if mask.shape != photo.shape[:2]:
                raise ValueError("Predicted foreground dimensions differ from photo")

            quad = mask_quadrilateral(mask)
            forward, inverse = analysis_homography(quad)
            analysis = cv2.warpPerspective(
                photo,
                forward,
                ANALYSIS_HW[::-1],
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
            result = self.analysis_predictor.predict_frame(analysis)
            xy = apply_homography(result["xy"], inverse)
            check_grid(xy)
        except ValueError as exc:
            result = self.fallback.predict_frame(photo)
            result["geometry_diagnostics"]["projective_fallback"] = str(exc)
            result["geometry_diagnostics"]["projective_used"] = False
            return result

        return {
            "xy": xy,
            "geometry_diagnostics": {
                "projective_used": True,
                "predicted_source_corners": quad.tolist(),
                "source_to_analysis": forward.tolist(),
                "analysis_to_source": inverse.tolist(),
                "analysis_hw": list(ANALYSIS_HW),
                "local_geometry": result["geometry_diagnostics"],
                "metric_aspect_recovered": False,
            },
        }
