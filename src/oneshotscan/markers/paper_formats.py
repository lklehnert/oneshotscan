"""Declared material-page formats and lossless quarter-turn capture handling."""

from dataclasses import dataclass
import math

import numpy as np

from oneshotscan.geometry.interpolation import BackwardMap
from oneshotscan.pipeline.restoration import Restoration
from oneshotscan.geometry.resample import resample


PAPER_MM = {
    "a0": (841.0, 1189.0),
    "a1": (594.0, 841.0),
    "a2": (420.0, 594.0),
    "a3": (297.0, 420.0),
    "a4": (210.0, 297.0),
    "a5": (148.0, 210.0),
    "a6": (105.0, 148.0),
    "b0": (1000.0, 1414.0),
    "b1": (707.0, 1000.0),
    "b2": (500.0, 707.0),
    "b3": (353.0, 500.0),
    "b4": (250.0, 353.0),
    "b5": (176.0, 250.0),
    "b6": (125.0, 176.0),
    "letter": (215.9, 279.4),
    "legal": (215.9, 355.6),
    "tabloid": (279.4, 431.8),
    "ledger": (431.8, 279.4),
}
MAX_OUTPUT_PIXELS = 24_000_000


@dataclass(frozen=True)
class PageOutput:
    output_hw: tuple[int, int]
    paper: str | None
    size_mm: tuple[float, float] | None
    dpi: float | None
    orientation: str

    def receipt(self):
        return {
            "output_hw": list(self.output_hw),
            "paper_format": self.paper,
            "paper_size_mm_wh": list(self.size_mm) if self.size_mm else None,
            "requested_dpi": self.dpi,
            "page_orientation": self.orientation,
            "dimensions_source": "declared format; not inferred from monocular pixels",
            "physical_contract": "material grid spans the declared complete sheet",
        }


def page_output(
    *,
    paper=None,
    width_mm=None,
    height_mm=None,
    dpi=None,
    orientation=None,
    width=None,
    height=None,
):
    """Keep the historic pixel default, or size a declared sheet at a chosen DPI."""
    if orientation not in {None, "portrait", "landscape"}:
        raise ValueError("Page orientation must be portrait or landscape")

    if paper is not None:
        paper = paper.lower()

        if paper not in PAPER_MM:
            raise ValueError("Unknown paper preset")

    custom = width_mm is not None or height_mm is not None
    physical = paper is not None or custom

    if paper is not None and custom:
        raise ValueError("Choose a paper preset or custom dimensions, not both")

    if custom and (width_mm is None or height_mm is None):
        raise ValueError("Custom paper requires both width-mm and height-mm")

    if physical and (width is not None or height is not None):
        raise ValueError(
            "Physical paper/DPI cannot be combined with pixel width/height"
        )

    if not physical:
        if dpi is not None:
            raise ValueError("DPI requires a paper preset or custom dimensions")

        if (width is None) != (height is None):
            raise ValueError("Supply both pixel width and height")

        output_hw = (881, 601) if width is None else (height, width)

        if orientation is not None:
            short, long = sorted(output_hw)
            output_hw = (long, short) if orientation == "portrait" else (short, long)

        label = "portrait" if output_hw[0] >= output_hw[1] else "landscape"
        result = PageOutput(output_hw, None, None, None, label)
    else:
        dimensions = PAPER_MM[paper] if paper else (width_mm, height_mm)

        if not all(math.isfinite(value) and value > 0 for value in dimensions):
            raise ValueError("Paper dimensions must be positive finite millimeters")

        if orientation is not None:
            short, long = sorted(dimensions)
            dimensions = (short, long) if orientation == "portrait" else (long, short)

        dpi = 150.0 if dpi is None else dpi

        if not math.isfinite(dpi) or dpi <= 0:
            raise ValueError("DPI must be positive and finite")

        output_hw = tuple(round(length * dpi / 25.4) for length in dimensions[::-1])
        label = "portrait" if dimensions[1] >= dimensions[0] else "landscape"
        result = PageOutput(output_hw, paper or "custom", tuple(dimensions), dpi, label)

    if min(result.output_hw) < 2 or math.prod(result.output_hw) > MAX_OUTPUT_PIXELS:
        raise ValueError(
            "Output must contain 2..24 million pixels; reduce DPI for large sheets"
        )

    return result


def capture_quarter_turns(image, requested):
    """Return the captured page's clockwise rotation relative to its marker frame."""
    if requested is None:
        return 0, {"mode": "externally_known_upright", "clockwise_degrees": 0}

    if requested != "auto":
        turns = int(requested) // 90

        if str(requested) not in {"0", "90", "180", "270"}:
            raise ValueError("Capture rotation must be auto, 0, 90, 180 or 270")

        return turns, {"mode": "declared", "clockwise_degrees": 90 * turns}

    from oneshotscan.markers.coded_reference import detect_coded_references

    anchors = detect_coded_references(image)

    if len(anchors) < 2:
        raise ValueError(
            "Automatic orientation needs at least two decoded reference IDs"
        )

    votes = []

    for anchor in anchors:
        corners = anchor.corners_xy
        right = (corners[1] - corners[0]) + (corners[2] - corners[3])
        down = (corners[3] - corners[0]) + (corners[2] - corners[1])
        right /= np.linalg.norm(right)
        down /= np.linalg.norm(down)
        direction = right + np.array([down[1], -down[0]])

        if np.linalg.norm(direction) < 0.5:
            raise ValueError("Coded orientation has incompatible local material axes")

        angle = math.degrees(math.atan2(direction[1], direction[0])) % 360
        turn = round(angle / 90) % 4
        residual = abs((angle - 90 * turn + 180) % 360 - 180)

        if residual > 35:
            raise ValueError("Coded orientation is too close to an ambiguous diagonal")

        votes.append(turn)

    if len(set(votes)) != 1:
        raise ValueError("Decoded reference orientations disagree")

    turns = votes[0]
    return turns, {
        "mode": "pixel_decoded_reference_consensus",
        "clockwise_degrees": 90 * turns,
        "reference_ids": [anchor.identifier for anchor in anchors],
    }


def canonical_capture(image, turns):
    """Undo the captured CLOCKWISE rotation with a COUNTERCLOCKWISE rotation.

    np.rot90(k=1) corrects an input page captured 90 degrees clockwise.
    The saved map is converted back to the original camera frame separately.
    """
    return np.ascontiguousarray(np.rot90(image, k=turns)) if turns else image


def original_capture_points(points, source_hw, turns):
    """Convert upright working-frame coordinates back to original camera pixels."""
    points = np.asarray(points)
    x, y = points[..., 0], points[..., 1]
    height, width = source_hw

    if turns == 1:
        return np.stack((width - 1 - y, x), axis=-1)

    if turns == 2:
        return np.stack((width - 1 - x, height - 1 - y), axis=-1)

    if turns == 3:
        return np.stack((y, height - 1 - x), axis=-1)

    return points.copy()


def restoration_in_capture_frame(restored, original_source, turns, *, filter_name):
    """Keep saved maps and paper masks registered to the unrotated input file."""
    if not turns:
        return restored

    old = restored.backward
    mask = (
        np.ascontiguousarray(np.rot90(old.source_mask, k=-turns))
        if old.source_mask is not None
        else None
    )
    backward = BackwardMap(
        original_capture_points(old.xy, original_source.shape[:2], turns),
        old.valid.copy(),
        old.support.copy(),
        {**old.diagnostics, "coordinates": "original input camera frame"},
        mask,
    )
    result = resample(original_source, backward, filter_name=filter_name)
    return Restoration(
        result,
        backward,
        original_capture_points(restored.fitted_xy, original_source.shape[:2], turns),
        {
            **restored.diagnostics,
            "map_source_frame": "original input camera frame",
            "resampling": result.diagnostics,
        },
    )
