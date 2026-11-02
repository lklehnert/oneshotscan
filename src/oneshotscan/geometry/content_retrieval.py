"""Training-content retrieval with fixed SIFT features and template registration.

The library contains training pages only. Query inference has no annotation or
validation-template input. Unknown page content can cause complete rejection.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator

from oneshotscan.data.rgb_data import file_hash
from oneshotscan.geometry.resample import as_float_image


@dataclass(frozen=True)
class ContentRegistration:
    mapping: np.ndarray
    aspect: float
    template_id: str
    inlier_source_xy: np.ndarray
    inlier_material_uv: np.ndarray
    material_hull_area: float
    homography_residual_source_px: float


def sift_features(photo, *, maximum_edge=768, maximum_features=1200):
    """Extract fixed descriptors and return keypoints in native pixel centers."""
    source = as_float_image(photo, copy=False)

    if source.ndim != 3 or source.shape[-1] != 3:
        raise ValueError("Content retrieval requires ordinary RGB")

    if (
        type(maximum_edge) is not int
        or not 128 <= maximum_edge <= 2048
        or type(maximum_features) is not int
        or not 32 <= maximum_features <= 4096
    ):
        raise ValueError("SIFT requires bounded image and feature budgets")

    source_hw = np.asarray(source.shape[:2])
    scale = min(1.0, maximum_edge / float(source_hw.max()))
    overview_hw = np.maximum(2, np.rint(source_hw * scale).astype(int))
    overview = cv2.resize(
        source, tuple(overview_hw[::-1]), interpolation=cv2.INTER_AREA
    )
    gray = cv2.cvtColor(np.rint(overview * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    detector = cv2.SIFT_create(nfeatures=maximum_features)
    keypoints, descriptors = detector.detectAndCompute(gray, None)

    if descriptors is None:
        return np.empty((0, 2)), np.empty((0, 128), dtype=np.float32)

    xy = np.asarray([point.pt for point in keypoints], dtype=float)
    native_xy = (xy + 0.5) * (source_hw[::-1] / overview_hw[::-1]) - 0.5
    return native_xy, descriptors


def fit_content_registration(
    material_uv,
    source_xy,
    source_hw,
    aspect,
    *,
    template_id,
    grid_hw=(89, 61),
    minimum_inliers=24,
):
    """Verify broad matches, then interpolate the complete page's source map.

    A homography selects a conservative consistent subset before the nonrigid
    fit. This can reject severely folded known pages. Extrapolated margins are
    predictions and remain subject to the full native evaluation penalties.
    """
    material_uv = np.asarray(material_uv, dtype=float)
    source_xy = np.asarray(source_xy, dtype=float)
    source_hw = np.asarray(source_hw)

    if (
        material_uv.ndim != 2
        or material_uv.shape[1:] != (2,)
        or source_xy.shape != material_uv.shape
        or not np.isfinite(material_uv).all()
        or not np.isfinite(source_xy).all()
        or source_hw.shape != (2,)
        or not np.isfinite(source_hw).all()
        or (source_hw < 2).any()
        or not np.isfinite(aspect)
        or not 0.05 < aspect < 20
        or len(grid_hw) != 2
        or any(type(size) is not int or not 5 <= size <= 257 for size in grid_hw)
        or type(minimum_inliers) is not int
        or minimum_inliers < 8
    ):
        raise ValueError("Registration needs finite, paired material and source points")

    if len(material_uv) < minimum_inliers:
        raise ValueError("Too few content correspondences")

    if (material_uv < 0).any() or (material_uv > 1).any():
        raise ValueError("Library features must lie inside the material page")

    _, unique = np.unique(np.round(material_uv, 6), axis=0, return_index=True)
    material_uv, source_xy = material_uv[unique], source_xy[unique]

    if len(material_uv) < minimum_inliers:
        raise ValueError("Too few distinct content correspondences")

    threshold = 2.5 * max(1.0, float(source_hw.max()) / 768)
    cv2.setRNGSeed(4171)
    homography, selected = cv2.findHomography(
        material_uv,
        source_xy,
        cv2.RANSAC,
        threshold,
        maxIters=3000,
        confidence=0.999,
    )

    if homography is None or selected is None:
        raise ValueError("Content matches do not define a stable initial registration")

    inside = selected.ravel().astype(bool)
    material_uv, source_xy = material_uv[inside], source_xy[inside]

    if len(material_uv) < minimum_inliers:
        raise ValueError("Insufficient geometrically consistent content matches")

    span = np.ptp(material_uv, axis=0)
    hull = cv2.convexHull(material_uv.astype(np.float32))
    area = float(cv2.contourArea(hull))

    if (span < 0.6).any() or area < 0.35:
        raise ValueError("Content matches do not cover enough of the page")

    homogeneous = np.column_stack((material_uv, np.ones(len(material_uv))))
    projected = homogeneous @ homography.T
    projected = projected[:, :2] / projected[:, 2:]
    residual = float(np.sqrt(np.mean(np.sum((projected - source_xy) ** 2, axis=-1))))
    extent = source_hw[::-1] - 1

    try:
        interpolator = RBFInterpolator(
            material_uv,
            source_xy / extent,
            kernel="thin_plate_spline",
            degree=1,
            smoothing=1e-6,
        )
        v, u = np.meshgrid(
            np.linspace(0, 1, grid_hw[0]),
            np.linspace(0, 1, grid_hw[1]),
            indexing="ij",
        )
        queries = np.stack((u, v), axis=-1)
        mapping = interpolator(queries.reshape(-1, 2)).reshape(*grid_hw, 2) * extent
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "Content matches do not define a stable nonrigid fit"
        ) from error

    if not np.isfinite(mapping).all():
        raise ValueError("Content registration produced nonfinite source positions")

    return ContentRegistration(
        mapping,
        float(aspect),
        str(template_id),
        source_xy,
        material_uv,
        area,
        residual,
    )


class TrainingContentLibrary:
    """Retrieve an internal training template; never accept a supplied query template."""

    def __init__(self, directory):
        import json

        directory = Path(directory)
        self.report_path = directory / "library.json"
        self.report = json.loads(self.report_path.read_text())
        feature_path = directory / "features.npz"

        if (
            self.report.get("schema") != "oneshotscan-training-content-library-v1"
            or self.report.get("validation_templates_indexed") != 0
            or self.report.get("complete") is not True
            or file_hash(feature_path) != self.report.get("features_sha256")
        ):
            raise ValueError("Training-content library identity or split differs")

        with np.load(feature_path, allow_pickle=False) as arrays:
            self.descriptors = arrays["descriptors"].astype(np.float32)
            self.material_uv = arrays["material_uv"].astype(np.float64)
            self.template_index = arrays["template_index"].astype(np.int32)

        self.templates = self.report["templates"]

        if (
            self.descriptors.ndim != 2
            or self.descriptors.shape[1] != 128
            or len(self.descriptors) < 2
            or self.material_uv.shape != (len(self.descriptors), 2)
            or self.template_index.shape != (len(self.descriptors),)
            or not np.isfinite(self.descriptors).all()
            or not np.isfinite(self.material_uv).all()
            or (self.material_uv < 0).any()
            or (self.material_uv > 1).any()
            or (self.template_index < 0).any()
            or (self.template_index >= len(self.templates)).any()
            or len({row["id"] for row in self.templates}) != len(self.templates)
            or any(row["split"] != "train" for row in self.templates)
        ):
            raise ValueError("Training-content feature arrays are malformed")

        cv2.setRNGSeed(4171)
        self.search = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))
        self.search.add([self.descriptors])
        self.search.train()

    def register(self, photo, *, maximum_candidates=12):
        if type(maximum_candidates) is not int or not 1 <= maximum_candidates <= 32:
            raise ValueError("Candidate count must lie between one and 32")

        source = as_float_image(photo, copy=False)
        source_xy, descriptors = sift_features(source)

        if len(descriptors) < 24:
            raise ValueError("The photograph has too few fixed content features")

        matches = self.search.knnMatch(descriptors, k=1)
        votes = np.zeros(len(self.templates), dtype=int)

        for neighbors in matches:
            if neighbors and neighbors[0].distance < 230:
                votes[self.template_index[neighbors[0].trainIdx]] += 1

        candidates = np.argsort(votes)[::-1][:maximum_candidates]
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        registrations = []

        for candidate in candidates:
            rows = np.flatnonzero(self.template_index == candidate)

            if votes[candidate] == 0 or len(rows) < 24:
                continue

            local = self.descriptors[rows]
            forward = matcher.knnMatch(descriptors, local, k=2)
            reverse = matcher.match(local, descriptors)
            reverse_best = {match.queryIdx: match.trainIdx for match in reverse}
            selected = []

            for neighbors in forward:
                if len(neighbors) != 2:
                    continue

                best, runner_up = neighbors

                if (
                    best.distance < 0.7 * runner_up.distance
                    and reverse_best.get(best.trainIdx) == best.queryIdx
                ):
                    selected.append(best)

            if len(selected) < 24:
                continue

            query_indices = [match.queryIdx for match in selected]
            library_indices = rows[[match.trainIdx for match in selected]]
            template = self.templates[int(candidate)]

            try:
                registration = fit_content_registration(
                    self.material_uv[library_indices],
                    source_xy[query_indices],
                    source.shape[:2],
                    float(np.exp(template["log_aspect"])),
                    template_id=template["id"],
                )
            except ValueError:
                continue

            registrations.append(registration)

        if not registrations:
            raise ValueError("No training-content template passed registration gates")

        return max(
            registrations,
            key=lambda item: len(item.inlier_source_xy) * item.material_hull_area,
        )
