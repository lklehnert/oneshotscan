"""Indexed grids, explicit coordinate conventions, and reference validation."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class GridSpec:
    rows: int = 9
    cols: int = 7

    def __post_init__(self) -> None:
        if not all(isinstance(value, Integral) for value in (self.rows, self.cols)):
            raise ValueError("Grid dimensions must be integers")

        if self.rows < 2 or self.cols < 2:
            raise ValueError("A grid needs at least two rows and two columns")

    @property
    def count(self) -> int:
        return self.rows * self.cols

    def uv(self) -> FloatArray:
        u, v = np.meshgrid(
            np.linspace(0.0, 1.0, self.cols),
            np.linspace(0.0, 1.0, self.rows),
        )
        return np.stack((u, v), axis=-1).reshape(-1, 2)

    def edges(self, diagonals: bool = False) -> NDArray[np.int64]:
        indices = np.arange(self.count).reshape(self.rows, self.cols)
        pairs = [
            np.stack((indices[:, :-1], indices[:, 1:]), axis=-1).reshape(-1, 2),
            np.stack((indices[:-1], indices[1:]), axis=-1).reshape(-1, 2),
        ]

        if diagonals:
            pairs.extend(
                [
                    np.stack((indices[:-1, :-1], indices[1:, 1:]), axis=-1).reshape(
                        -1, 2
                    ),
                    np.stack((indices[:-1, 1:], indices[1:, :-1]), axis=-1).reshape(
                        -1, 2
                    ),
                ]
            )

        return np.concatenate(pairs)

    def triangles(self) -> NDArray[np.int64]:
        indices = np.arange(self.count).reshape(self.rows, self.cols)
        top_left = indices[:-1, :-1].ravel()
        top_right = indices[:-1, 1:].ravel()
        bottom_left = indices[1:, :-1].ravel()
        bottom_right = indices[1:, 1:].ravel()
        return np.concatenate(
            (
                np.stack((top_left, top_right, bottom_right), axis=-1),
                np.stack((top_left, bottom_right, bottom_left), axis=-1),
            )
        )


@dataclass(frozen=True)
class Observation:
    spec: GridSpec
    xy: NDArray
    confidence: NDArray
    index_verified: bool = False

    def __post_init__(self) -> None:
        xy = np.array(self.xy, dtype=np.float64, copy=True)
        confidence = np.array(self.confidence, dtype=np.float64, copy=True)

        if xy.shape != (self.spec.count, 2):
            raise ValueError("xy must have shape (rows * cols, 2), in x,y order")

        if confidence.shape != (self.spec.count,):
            raise ValueError("confidence must have one entry per nominal index")

        if not np.all(np.isfinite(confidence)):
            raise ValueError("Confidence must be finite")

        if np.any((confidence < 0.0) | (confidence > 1.0)):
            raise ValueError("Confidence must lie in [0, 1]")

        measured = confidence > 0.0

        if not np.all(np.isfinite(xy[measured])):
            raise ValueError("Positive-confidence observations must be finite")

        xy.setflags(write=False)
        confidence.setflags(write=False)
        object.__setattr__(self, "xy", xy)
        object.__setattr__(self, "confidence", confidence)


def resize_points(
    xy: NDArray,
    source_hw: tuple[int, int],
    target_hw: tuple[int, int],
) -> FloatArray:
    """Transform integer pixel centers using OpenCV's half-pixel resize rule."""
    if min(*source_hw, *target_hw) <= 0:
        raise ValueError("Image dimensions must be positive")

    scale = np.array(target_hw[::-1], dtype=float) / source_hw[::-1]
    return (np.asarray(xy, dtype=float) + 0.5) * scale - 0.5


def verify_anchors(
    observation: Observation,
    indices: NDArray,
    anchor_xy: NDArray,
    tolerance_px: float = 5.0,
) -> Observation:
    """Check externally identified, noncollinear reference points.

    This validates supplied anchor evidence. It does not identify codes in an
    image, prove all interior indices, or resolve an unmarked periodic grid.
    """
    indices = np.asarray(indices)

    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Anchor indices must be integers")

    indices = indices.astype(np.int64)
    anchor_xy = np.asarray(anchor_xy, dtype=np.float64)

    if tolerance_px <= 0.0 or not np.isfinite(tolerance_px):
        raise ValueError("Anchor tolerance must be positive and finite")

    if indices.ndim != 1 or len(indices) < 3:
        raise ValueError("At least three independently identified anchors are needed")

    if len(np.unique(indices)) != len(indices):
        raise ValueError("Anchor indices must be unique")

    if np.any((indices < 0) | (indices >= observation.spec.count)):
        raise ValueError("Anchor index outside the nominal grid")

    if anchor_xy.shape != (len(indices), 2) or not np.isfinite(anchor_xy).all():
        raise ValueError("Anchor coordinates must be finite (anchor_count, 2)")

    if np.linalg.matrix_rank(np.c_[anchor_xy, np.ones(len(indices))]) < 3:
        raise ValueError("Image anchor coordinates must not be collinear")

    nominal = observation.spec.uv()[indices]

    if np.linalg.matrix_rank(np.c_[nominal, np.ones(len(indices))]) < 3:
        raise ValueError("Anchor nominal coordinates must not be collinear")

    predicted = observation.xy[indices]
    errors = np.linalg.norm(predicted - anchor_xy, axis=-1)

    if not np.isfinite(errors).all() or np.any(errors > tolerance_px):
        raise ValueError("Predicted indices disagree with external anchors")

    if np.any(observation.confidence[indices] <= 0.0):
        raise ValueError("An unobserved anchor cannot verify index assignment")

    return Observation(
        observation.spec,
        observation.xy,
        observation.confidence,
        index_verified=True,
    )
