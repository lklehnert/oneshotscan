"""Recover a straight cast-shadow transition when both surfaces support it."""

from dataclasses import dataclass

import cv2
import numpy as np

from oneshotscan.lighting.illumination import srgb_to_linear
from oneshotscan.pipeline.raw_scan import sample_grid
from research.raw_v4_methods.inference import apply_log_gain


@dataclass(frozen=True)
class ShadowEdge:
    normal: tuple[float, float]
    rho: float
    width: float
    signed_log_step: float
    strength: float
    analysis_hw: tuple[int, int]


def _analysis(photo, paper):
    height, width = paper.shape
    scale = min(1.0, 640 / max(height, width))
    size = max(2, round(width * scale)), max(2, round(height * scale))
    rgb = cv2.resize(photo, size, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(np.uint8(paper), size, interpolation=cv2.INTER_NEAREST)
    radius = max(2, round(min(size) * 0.012))
    diameter = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    inside = cv2.erode(mask, kernel)
    outside = 1 - cv2.dilate(mask, kernel)
    linear = srgb_to_linear(np.clip(rgb, 0, 1))
    light = np.log(np.maximum(linear @ np.float32([0.2126, 0.7152, 0.0722]), 0.018))
    return cv2.GaussianBlur(light, (3, 3), 0.65), inside, outside


def _agree_with(delta, signed):
    return (delta * np.sign(signed) >= 0.13) & (
        np.abs(delta - signed) <= 0.18 + 0.25 * abs(signed)
    )


def _consistent(delta, *, minimum):
    if delta.size < minimum:
        return None

    median = float(np.median(delta))
    agreed = _agree_with(delta, median)
    if abs(median) < 0.24 or agreed.mean() < 0.68:
        return None

    return median


def _probe(light, inside, outside, rho, theta):
    hw = light.shape
    center = (np.array(hw[::-1]) - 1) / 2
    normal = np.array([np.cos(theta), np.sin(theta)])
    tangent = np.array([-normal[1], normal[0]])
    diagonal = float(np.hypot(*hw))
    stations = np.arange(-diagonal / 2, diagonal / 2 + 3.2, 3.2)
    origins = center + (rho - center @ normal) * normal + stations[:, None] * tangent
    offsets = np.arange(-9, 10)
    xy = np.float32(origins[:, None] + offsets[None, :, None] * normal)

    def read(array, interpolation):
        return cv2.remap(
            array, xy[..., 0], xy[..., 1], interpolation, borderMode=cv2.BORDER_CONSTANT
        )

    light_profile = read(light, cv2.INTER_LINEAR)
    p = read(inside, cv2.INTER_NEAREST).all(axis=1)
    exterior = read(outside, cv2.INTER_NEAREST).all(axis=1)
    delta = light_profile[:, -1] - light_profile[:, 0]
    signed = _consistent(delta[p], minimum=20)
    if signed is None:
        return None, False

    # Fit ramp width and offset only on the paper. Exterior evidence validates
    # this estimate; it does not impose the table's exposure on the paper.
    close = p & _agree_with(delta, signed)
    profiles = (light_profile[close] - light_profile[close, :1]) / delta[close, None]
    observed = np.median(profiles, axis=0)
    fits = []
    for shift in (-3, -2, -1, 0, 1, 2, 3):
        for width in (1.0, 2.5, 4.0, 6.0, 9.0, 13.0):
            expected = np.clip((offsets - shift) / width + 0.5, 0, 1)
            fits.append((float(np.mean(np.abs(observed - expected))), shift, width))

    error, shift, width = min(fits)
    if error > 0.105:
        return None, False

    ids = np.flatnonzero(p)
    left = np.arange(p.size) < ids[0]
    right = np.arange(p.size) > ids[-1]
    steps = [_consistent(delta[exterior & side], minimum=7) for side in (left, right)]
    agrees = all(
        step is not None
        and step * signed > 0
        and abs(step - signed) <= 0.20 + 0.30 * abs(signed)
        for step in steps
    )
    strength = np.sqrt(close.sum()) * abs(signed) * (1 - 4 * error)
    edge = ShadowEdge(
        tuple(map(float, normal)),
        float(rho + shift),
        width,
        signed,
        float(strength),
        hw,
    )
    return edge, agrees


def find_edges(photo, paper, *, include_context=True):
    """Return the page-only control and (optionally) an exterior-confirmed edge."""
    light, inside, outside = _analysis(photo, paper)
    if not inside.any():
        return None, None

    edges = cv2.Canny(np.uint8(np.rint(np.clip((light + 4) / 4, 0, 1) * 255)), 12, 28)
    threshold = max(22, round(min(light.shape) * 0.06))

    def proposals(mask):
        lines = cv2.HoughLines(edges * mask, 1, np.pi / 180, threshold)
        return [] if lines is None else lines[:48, 0]

    paper_lines = list(proposals(inside))
    contextual_lines = (
        list(proposals(inside | outside)) if include_context and outside.any() else []
    )
    candidates = {}
    for rho, theta in paper_lines + contextual_lines:
        key = float(rho), float(theta)
        if key not in candidates:
            candidates[key] = _probe(light, inside, outside, *key)

    best_paper = max(
        (
            candidates[tuple(map(float, line))][0]
            for line in paper_lines
            if candidates[tuple(map(float, line))][0] is not None
        ),
        key=lambda edge: edge.strength,
        default=None,
    )
    best_shared = (
        max(
            (edge for edge, confirmed in candidates.values() if confirmed),
            key=lambda edge: edge.strength,
            default=None,
        )
        if include_context
        else None
    )
    return best_paper, best_shared


def apply_edge(raw, support, xy, source_hw, edge):
    if edge is None:
        return raw.copy()

    height, width = support.shape
    scale = np.asarray(edge.analysis_hw[::-1]) / np.asarray(source_hw[::-1])
    normal = np.asarray(edge.normal)
    gain = np.empty(support.shape, dtype=np.float32)
    u = np.linspace(0, 1, width)
    for start in range(0, height, 128):
        stop = min(start + 128, height)
        v = np.arange(start, stop) / (height - 1)
        points = sample_grid(xy, np.stack(np.meshgrid(u, v), axis=-1))
        analysis = (points + 0.5) * scale - 0.5
        position = (analysis @ normal - edge.rho) / edge.width
        shadow = np.clip(0.5 - np.sign(edge.signed_log_step) * position, 0, 1)
        gain[start:stop] = min(abs(edge.signed_log_step), np.log(4)) * shadow

    return apply_log_gain(raw, support, gain[..., None])
