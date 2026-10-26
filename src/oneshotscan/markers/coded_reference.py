"""Pixel-decoded absolute references for a coded UVDoc-derived material grid."""

from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from oneshotscan.geometry.resample import as_float_image


PROFILE_ID = "uvdoc-aruco-4x4-v1"
CODE_CENTERS_RC = ((8, 6), (8, 54), (80, 54), (80, 6))
CODE_HALF_SIZE = 2.0
QUIET_HALF_SIZE = CODE_HALF_SIZE * 4.0 / 3.0


@dataclass(frozen=True)
class CodedAnchor:
    identifier: int
    corners_xy: np.ndarray

    def __post_init__(self) -> None:
        corners = np.asarray(self.corners_xy, dtype=float)

        if not 0 <= self.identifier < len(CODE_CENTERS_RC):
            raise ValueError("Unknown coded-reference identifier")

        if corners.shape != (4, 2) or not np.isfinite(corners).all():
            raise ValueError("Coded references need four finite image corners")

        polygon = corners.astype(np.float32)

        if not cv2.isContourConvex(polygon) or cv2.contourArea(polygon) < 4.0:
            raise ValueError("Coded-reference corners must form a nondegenerate quad")

        object.__setattr__(self, "corners_xy", corners.copy())

    @property
    def nominal_corners_xy(self) -> np.ndarray:
        row, column = CODE_CENTERS_RC[self.identifier]
        offsets = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
        return np.array([column, row]) + CODE_HALF_SIZE * offsets

    def homography(self) -> np.ndarray:
        matrix = cv2.getPerspectiveTransform(
            self.nominal_corners_xy.astype(np.float32),
            self.corners_xy.astype(np.float32),
        )

        if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
            raise ValueError("Coded-reference homography is singular")

        return matrix


def detect_coded_references(image: np.ndarray) -> list[CodedAnchor]:
    """Decode known IDs from RGB pixels using exact dictionary bits."""
    image = as_float_image(image)

    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("Coded-reference detection requires RGB input")

    if not hasattr(cv2, "aruco"):
        raise RuntimeError("This OpenCV build does not provide ArUco support")

    encoded = np.rint(image * 255.0).astype(np.uint8)
    gray = cv2.cvtColor(encoded, cv2.COLOR_RGB2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    parameters = cv2.aruco.DetectorParameters()
    parameters.errorCorrectionRate = 0.0
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    parameters.cornerRefinementWinSize = 3
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)
    corners, identifiers, _ = detector.detectMarkers(gray)

    if identifiers is None:
        return []

    result = []
    seen = set()

    for identifier, quad in zip(identifiers.ravel(), corners, strict=True):
        identifier = int(identifier)

        if identifier >= len(CODE_CENTERS_RC):
            continue

        if identifier in seen:
            raise ValueError("A coded-reference ID appears more than once")

        seen.add(identifier)
        result.append(CodedAnchor(identifier, quad.reshape(4, 2)))

    return sorted(result, key=lambda anchor: anchor.identifier)


def outside_reference_regions(
    points: np.ndarray,
    anchors: list[CodedAnchor],
) -> np.ndarray:
    """Exclude code bits, quiet zones, and their sub-pitch raster fringe."""
    points = np.asarray(points, dtype=float)

    if points.ndim != 2 or points.shape[1:] != (2,) or not np.isfinite(points).all():
        raise ValueError("Marker candidates must be finite image xy coordinates")

    keep = np.ones(len(points), dtype=bool)

    if not len(points):
        return keep

    for anchor in anchors:
        inverse = np.linalg.inv(anchor.homography())
        nominal = cv2.perspectiveTransform(points[None].astype(np.float32), inverse)[0]
        row, column = CODE_CENTERS_RC[anchor.identifier]
        delta = np.abs(nominal - np.array([column, row]))
        keep &= np.max(delta, axis=-1) > QUIET_HALF_SIZE + 0.25

    return keep


@dataclass(frozen=True)
class ReferenceProbeMatches:
    identifier: int
    marker_indices: np.ndarray
    nominal_rc: np.ndarray


def match_reference_probes(
    markers: np.ndarray,
    anchors: list[CodedAnchor],
    dense_shape: tuple[int, int],
) -> list[ReferenceProbeMatches]:
    """Observe the same eight outside dots used by absolute-origin verification."""
    markers = np.asarray(markers, dtype=float)

    if (
        markers.ndim != 2
        or markers.shape[1:] != (2,)
        or not np.isfinite(markers).all()
        or len(dense_shape) != 2
        or min(dense_shape) < 3
    ):
        raise ValueError(
            "Reference probes require finite xy markers and grid dimensions"
        )

    if len({anchor.identifier for anchor in anchors}) != len(anchors):
        raise ValueError("Coded-reference IDs must be unique")

    if not len(markers):
        return []

    offsets = np.array(
        [[-4, -4], [-4, 0], [-4, 4], [0, -4], [0, 4], [4, -4], [4, 0], [4, 4]],
        dtype=float,
    )
    tree = cKDTree(markers)
    result = []

    for anchor in anchors:
        row, column = CODE_CENTERS_RC[anchor.identifier]
        nominal = np.array([column, row]) + offsets
        inside = (
            (nominal[:, 0] >= 1)
            & (nominal[:, 0] < dense_shape[1] - 1)
            & (nominal[:, 1] >= 1)
            & (nominal[:, 1] < dense_shape[0] - 1)
        )
        nominal = nominal[inside]
        matrix = anchor.homography()
        projected = cv2.perspectiveTransform(nominal[None].astype(np.float32), matrix)[
            0
        ]
        column_step = cv2.perspectiveTransform(
            (nominal + [1, 0])[None].astype(np.float32), matrix
        )[0]
        row_step = cv2.perspectiveTransform(
            (nominal + [0, 1])[None].astype(np.float32), matrix
        )[0]
        pitch = np.minimum(
            np.linalg.norm(column_step - projected, axis=-1),
            np.linalg.norm(row_step - projected, axis=-1),
        )
        distance, marker_indices = tree.query(projected)
        matched = (pitch > 1e-6) & (distance <= 0.35 * pitch)
        result.append(
            ReferenceProbeMatches(
                anchor.identifier,
                marker_indices[matched],
                nominal[matched, ::-1].astype(int),
            )
        )

    return result


def coded_reference_origin(
    markers: np.ndarray,
    relative: np.ndarray,
    anchors: list[CodedAnchor],
    dense_shape: tuple[int, int],
) -> tuple[tuple[int, int] | None, dict]:
    """Match outside-dot probes from at least two independently decoded IDs.

    Each code supplies its material coordinates through its ID and orientation.
    A code votes only when several observed dots agree on one integer origin.
    Conflicting eligible codes leave the absolute origin unverified.
    """
    markers = np.asarray(markers, dtype=float)
    relative = np.asarray(relative)

    if (
        markers.ndim != 2
        or markers.shape[1:] != (2,)
        or relative.shape != markers.shape
        or not np.isfinite(markers).all()
        or not np.issubdtype(relative.dtype, np.integer)
    ):
        raise ValueError("Coded association needs finite markers and integer indices")

    if len({anchor.identifier for anchor in anchors}) != len(anchors):
        raise ValueError("Coded-reference IDs must be unique")

    report = {
        "profile": PROFILE_ID,
        "decoded_reference_ids": [anchor.identifier for anchor in anchors],
        "eligible_reference_ids": [],
        "ambiguous_reference_ids": [],
        "reference_source": "pixel-decoded ArUco IDs and observed outside-dot probes",
        "codes": [],
        "verified": False,
    }

    if not len(markers) or len(anchors) < 2:
        return None, report

    votes = []

    for probes in match_reference_probes(markers, anchors, dense_shape):
        matched_indices = probes.marker_indices
        code_report = {
            "id": probes.identifier,
            "matched_probes": len(matched_indices),
            "eligible": False,
        }

        if len(np.unique(matched_indices)) != len(matched_indices):
            code_report["reason"] = "multiple probes matched the same observed dot"
            report["codes"].append(code_report)
            continue

        origins = Counter(
            tuple(map(int, origin))
            for origin in (probes.nominal_rc - relative[matched_indices])
        )
        ordered = sorted(origins.items(), key=lambda item: (-item[1], item[0]))

        if not ordered:
            report["codes"].append(code_report)
            continue

        origin, support = ordered[0]
        tied = len(ordered) > 1 and ordered[1][1] == support
        eligible = support >= 3 and support >= 0.75 * len(matched_indices) and not tied
        code_report.update(
            {"origin": list(origin), "support": support, "eligible": bool(eligible)}
        )
        report["codes"].append(code_report)

        if len(matched_indices) >= 3 and not eligible:
            report["ambiguous_reference_ids"].append(probes.identifier)

        if eligible:
            votes.append(origin)
            report["eligible_reference_ids"].append(probes.identifier)

    if report["ambiguous_reference_ids"]:
        report["reason"] = "observed code probes contradict a single component origin"
        return None, report

    if len(votes) < 2 or len(set(votes)) != 1:
        return None, report

    report["verified"] = True
    report["origin"] = list(votes[0])
    return votes[0], report
