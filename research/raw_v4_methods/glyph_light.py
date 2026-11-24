"""Constrain light strength with recurring shapes in printed text.

Two similarly shaped ink marks are useful only when their ink and adjacent
paper independently agree on the same light ratio. Neither a geometry match
nor a bright background alone suffices. This is a refinement of an existing
shadow hypothesis, not text recognition or a substitute for a light prior.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from oneshotscan.lighting.illumination import srgb_to_linear


@dataclass(frozen=True)
class Glyph:
    x: int
    y: int
    width: int
    height: int
    shape: np.ndarray
    ink: np.ndarray
    paper: np.ndarray


def _glyphs(log_rgb, support):
    side = min(support.shape)
    if side < 100:
        return []

    gray = log_rgb.mean(axis=-1)
    encoded = np.uint8(np.clip((gray + 5.1) * 50, 0, 255))
    block = max(17, int(0.047 * side) | 1)
    binary = cv2.adaptiveThreshold(
        encoded, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 17
    )
    binary[~support] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    height, width = support.shape
    min_area = max(9, int((side / 180) ** 2))
    marks = []

    for index, (x, y, w, h, area) in enumerate(stats[1:], start=1):
        if not (4 <= w <= 0.10 * side and 5 <= h <= 0.11 * side):
            continue

        fill = area / (w * h)
        if area < min_area or not (0.23 <= fill <= 0.86 and 0.30 <= w / h <= 2.5):
            continue

        pad = max(2, h // 4)
        if x < pad or y < pad or x + w + pad > width or y + h + pad > height:
            continue

        region = np.s_[y - pad : y + h + pad, x - pad : x + w + pad]
        if not support[region].all():
            continue

        core = labels[y : y + h, x : x + w] == index
        paper_pixels = log_rgb[region][binary[region] == 0]
        if len(paper_pixels) < 12:
            continue

        # Dark strokes can be clipped or noise dominated. Quantiles also
        # reduce sensitivity to subpixel alignment on antialiased strokes.
        ink = np.quantile(log_rgb[y : y + h, x : x + w][core], 0.30, axis=0)
        paper = np.quantile(paper_pixels, 0.76, axis=0)
        if ink.min() < -4.75 or paper.max() > -0.007:
            continue

        contrast = (paper - ink).mean()
        if not 0.55 <= contrast <= 3.4:
            continue

        descriptor = cv2.resize(
            core.astype(np.float32), (12, 16), interpolation=cv2.INTER_AREA
        )
        marks.append(
            Glyph(x + w // 2, y + h // 2, w, h, descriptor.ravel(), ink, paper)
        )

    # Even spacing in reading order, not an image-dependent texture ranking.
    if len(marks) > 2500:
        marks = [marks[i] for i in np.linspace(0, len(marks) - 1, 2500, dtype=int)]

    return marks


def _matched_ratios(marks, strength):
    if len(marks) < 12:
        return []

    observed = np.array([strength[m.y, m.x] for m in marks])
    anchors = np.flatnonzero(observed < 0.075)
    candidates = np.flatnonzero(observed > 0.095)
    if len(anchors) < 6 or not len(candidates):
        return []

    descriptors = np.stack([m.shape for m in marks])
    tree = cKDTree(descriptors[anchors])
    distances, neighbors = tree.query(descriptors[candidates], k=min(24, len(anchors)))
    separation = 0.10 * min(strength.shape)
    matches = []

    for idx, errors, ids in zip(candidates, distances, neighbors, strict=True):
        mark = marks[idx]
        ratios = []
        for error, reference_id in zip(errors, ids, strict=True):
            if error > 0.205 * np.sqrt(descriptors.shape[1]):
                break

            ref_idx = anchors[reference_id]
            reference = marks[ref_idx]
            if np.hypot(mark.x - reference.x, mark.y - reference.y) < separation:
                continue

            if not (0.73 <= mark.width / reference.width <= 1.37):
                continue

            if not (0.76 <= mark.height / reference.height <= 1.32):
                continue

            ink = reference.ink - mark.ink
            paper = reference.paper - mark.paper
            if np.max(np.abs(ink - paper)) > 0.21:
                continue

            absolute = 0.35 * ink + 0.65 * paper + observed[ref_idx]
            if absolute.min() < -0.12 or absolute.max() > np.log(6) + 0.15:
                continue

            ratios.append(absolute)

        if len(ratios) < 3:
            continue

        samples = np.asarray(ratios)
        center = np.median(samples, axis=0)
        if np.median(np.max(np.abs(samples - center), axis=-1)) <= 0.10:
            matches.append((mark.x, mark.y, center))

    return matches


def refine_glyphs(raw, support, prior):
    """Return a bounded log-field and count of accepted glyph constraints."""
    if prior.shape != raw.shape or support.shape != raw.shape[:2]:
        raise ValueError("Raw RGB, support and log field must share the scan raster")

    strength = prior.mean(axis=-1)
    if not (support & (strength > 0.095)).any():
        return prior, 0

    log_rgb = np.log(np.maximum(srgb_to_linear(raw), 0.003))
    samples = _matched_ratios(_glyphs(log_rgb, support), strength)
    if len(samples) < 4:
        return prior, len(samples)

    # Spread the residual over nearby material coordinates, but not across
    # a shadow edge already present in the prior. Work on a small grid and
    # apply the range weights on the original raster to retain its boundaries.
    h, w = support.shape
    scale = min(1, 224 / max(h, w))
    small_w, small_h = max(1, round(w * scale)), max(1, round(h * scale))
    sigma = max(1.25, 0.058 * min(small_h, small_w))
    mass = np.zeros(support.shape, np.float32)
    delta = np.zeros_like(prior)
    x, y = (np.asarray(a, dtype=int) for a in zip(*(s[:2] for s in samples)))
    rx = np.minimum((x * scale).astype(int), small_w - 1)
    ry = np.minimum((y * scale).astype(int), small_h - 1)
    residual = np.clip(np.stack([s[2] for s in samples]) - prior[y, x], -0.45, 0.45)

    for center in np.arange(0.10, np.log(6) + 0.18, 0.18):
        sample_weight = np.exp(-0.5 * ((strength[y, x] - center) / 0.12) ** 2)
        if sample_weight.sum() < 0.8:
            continue

        deposits = np.zeros((small_h, small_w, 4), np.float32)
        np.add.at(deposits[..., :3], (ry, rx), residual * sample_weight[:, None])
        np.add.at(deposits[..., 3], (ry, rx), sample_weight)
        density = cv2.GaussianBlur(
            deposits, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT
        )
        density = cv2.resize(density, (w, h), interpolation=cv2.INTER_LINEAR)
        weight = np.exp(-0.5 * ((strength - center) / 0.12) ** 2)
        delta += density[..., :3] * weight[..., None]
        mass += density[..., 3] * weight

    # Two equivalent marks at the kernel center provide a half-strength update.
    confidence_floor = 2 / (2 * np.pi * sigma**2)
    update = delta / (mass + confidence_floor)[..., None]
    active = np.clip((strength - 0.055) / 0.09, 0, 1) * support
    refined = np.clip(prior + update * active[..., None], 0, np.log(6))
    return np.where(support[..., None], refined, prior), len(samples)
