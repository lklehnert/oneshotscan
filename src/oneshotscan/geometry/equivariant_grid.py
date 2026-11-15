"""Coordinate-only consensus across RGB-only transformed predictions.

This module does not select candidates using annotations or edit output RGB.
Agreement between predictions is a stability diagnostic, not an accuracy proof.
"""

import numpy as np

from oneshotscan.pipeline.raw_scan import check_grid, sample_grid


def uv_lattice(shape):
    rows, columns = shape
    u, v = np.meshgrid(np.linspace(0, 1, columns), np.linspace(0, 1, rows))
    return np.stack([u, v], axis=-1)


def inverse_image_transform(xy, source_hw, turns=0, mirror=False):
    """Undo np.rot90(image, turns) followed by horizontal reflection in pixels."""
    h, w = source_hw
    xy = np.asarray(xy, dtype=np.float64).copy()
    rotated_width = h if turns % 2 else w
    if mirror:
        xy[..., 0] = rotated_width - 1 - xy[..., 0]
    if turns % 4 == 1:
        return np.stack([w - 1 - xy[..., 1], xy[..., 0]], axis=-1)
    if turns % 4 == 2:
        return [w - 1, h - 1] - xy
    if turns % 4 == 3:
        return np.stack([xy[..., 1], h - 1 - xy[..., 0]], axis=-1)
    return xy


def align_chart(xy, anchor, *, reflected=False):
    """Resolve material-chart quarter turns against another PREDICTED map.

    Reflection changes source handedness, so undo its material handedness too.
    No reference annotations, OCR or known physical page dimensions are used.
    """
    if reflected:
        xy = xy[:, ::-1]
    uv = uv_lattice(anchor.shape[:2])
    candidates = [sample_grid(np.rot90(xy, turns), uv) for turns in range(4)]
    distances = [
        float(np.median(np.linalg.norm(x - anchor, axis=-1))) for x in candidates
    ]
    index = int(np.argmin(distances))
    return candidates[index], index, distances[index]


def transformed_predictions(predictor, photo, *, quarter_turns=True, anchor=None):
    """Return D4 (eight) or axis-reflection (four) maps in the anchor chart."""
    if anchor is None:
        anchor = predictor.predict_frame(photo)["xy"]
    check_grid(anchor)
    grids = {"r0": anchor}
    diagnostics = {"r0": {"chart_turns": 0, "median_disagreement_px": 0.0}}
    for mirror in (False, True):
        for turns in (range(4) if quarter_turns else (0, 2)):
            if not mirror and turns == 0:
                continue
            key = f"r{turns}" + ("m" if mirror else "")
            image = np.rot90(photo, turns)
            if mirror:
                image = image[:, ::-1]
            xy = predictor.predict_frame(image)["xy"]
            xy = inverse_image_transform(xy, photo.shape[:2], turns, mirror)
            aligned, chart_turns, disagreement = align_chart(
                xy, anchor, reflected=mirror
            )
            grids[key] = aligned
            diagnostics[key] = {
                "chart_turns": chart_turns,
                "median_disagreement_px": disagreement,
            }
    return grids, diagnostics


def consensus(grids, keys, *, reduction="mean"):
    """Aggregate coordinates and reject folded output instead of hiding failure."""
    stack = np.stack([grids[key] for key in keys])
    if reduction == "mean":
        xy = stack.mean(axis=0)
    elif reduction == "median":
        xy = np.median(stack, axis=0)
    else:
        raise ValueError("Consensus reduction must be mean or median")
    check_grid(xy)
    return xy
