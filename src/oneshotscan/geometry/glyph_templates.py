"""Fixed-font shape matching for a training-free geometric cue experiment."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import string

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class GlyphBank:
    labels: tuple[str, ...]
    edges: np.ndarray
    distances: np.ndarray
    font_hashes: dict[str, str]
    side: int


def _gray(image):
    image = np.asarray(image, dtype=np.float32)

    if image.ndim == 3 and image.shape[-1] == 3:
        image = image @ np.array([0.299, 0.587, 0.114], dtype=np.float32)

    if image.ndim != 2 or min(image.shape) < 2:
        raise ValueError("Glyph images must be grayscale or RGB arrays")

    if not np.isfinite(image).all() or (image < 0).any() or (image > 1).any():
        raise ValueError("Glyph images require finite values in [0, 1]")

    return image


def ink_mask(image):
    gray = _gray(image)
    background = cv2.GaussianBlur(gray, (0, 0), 5.0)
    contrast = background - gray
    return ((contrast > 0.08) & (gray < 0.8)).astype(np.uint8)


def normalize_ink(mask, *, side=32):
    mask = np.asarray(mask)

    if mask.ndim != 2 or type(side) is not int or side < 16:
        raise ValueError("Glyph normalization requires a 2-D mask and side >= 16")

    if not np.isfinite(mask).all() or (mask < 0).any() or (mask > 1).any():
        raise ValueError("Glyph masks must have finite values in [0, 1]")

    rows, columns = np.nonzero(mask > 0.5)
    canvas = np.zeros((side, side), dtype=np.uint8)

    if len(rows) == 0:
        return canvas

    crop = mask[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
    scale = (side - 8) / max(crop.shape)
    height, width = (max(1, round(size * scale)) for size in crop.shape)
    resized = cv2.resize(crop.astype(np.float32), (width, height)) > 0.5
    y, x = (side - height) // 2, (side - width) // 2
    canvas[y : y + height, x : x + width] = resized
    return canvas


def edge_features(mask):
    mask = np.asarray(mask, dtype=np.uint8)
    eroded = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8))
    edge = (mask - eroded).astype(np.float32)
    distance = cv2.distanceTransform((1 - edge).astype(np.uint8), cv2.DIST_L2, 5)
    return edge, distance.astype(np.float32)


def build_glyph_bank(font_paths, *, characters=string.ascii_letters + string.digits):
    if not font_paths or not characters or len(set(characters)) != len(characters):
        raise ValueError("A glyph bank requires fonts and distinct characters")

    labels = []
    edges = []
    distances = []
    font_hashes = {}

    for font_path in font_paths:
        path = Path(font_path).resolve(strict=True)
        font_hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        font = ImageFont.truetype(str(path), size=80)

        for character in characters:
            left, top, right, bottom = font.getbbox(character)
            canvas = Image.new("L", (right - left + 8, bottom - top + 8), color=0)
            ImageDraw.Draw(canvas).text(
                (4 - left, 4 - top), character, font=font, fill=255
            )
            mask = normalize_ink(np.asarray(canvas, dtype=np.float32) / 255)
            edge, distance = edge_features(mask)

            if not edge.any():
                continue

            labels.append(f"{path.name}:{character}")
            edges.append(edge.ravel())
            distances.append(distance.ravel())

    if not labels:
        raise ValueError("The font bank contains no visible glyphs")

    return GlyphBank(
        tuple(labels), np.stack(edges), np.stack(distances), font_hashes, 32
    )


def glyph_distances(masks, bank):
    """Symmetric edge distance; only translation and uniform scale are removed."""
    if not isinstance(bank, GlyphBank) or not masks:
        raise ValueError("Shape matching requires a bank and at least one mask")

    edges = []
    distances = []
    missing = []

    for mask in masks:
        normalized = normalize_ink(mask, side=bank.side)
        edge, distance = edge_features(normalized)
        edges.append(edge.ravel())
        distances.append(distance.ravel())
        missing.append(not edge.any())

    edges = np.stack(edges)
    distances = np.stack(distances)
    observations = np.maximum(edges.sum(axis=-1, keepdims=True), 1)
    templates = np.maximum(bank.edges.sum(axis=-1)[None], 1)
    scores = (
        edges @ bank.distances.T / observations + distances @ bank.edges.T / templates
    ) / (2 * bank.side)
    scores[np.asarray(missing)] = 1.0
    selected = scores.argmin(axis=-1)
    return {
        "scores": scores[np.arange(len(scores)), selected],
        "labels": [bank.labels[index] for index in selected],
        "missing": np.asarray(missing, dtype=bool),
    }


def glyph_boxes(image, *, maximum=96):
    if type(maximum) is not int or maximum < 1:
        raise ValueError("Glyph detection requires a positive component limit")

    mask = ink_mask(image)
    count, _, statistics, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    candidates = []

    for label in range(1, count):
        x, y, width, height, area = statistics[label]

        if (
            7 <= height <= 80
            and 3 <= width <= 80
            and 0.15 <= width / height <= 3.0
            and 0.08 <= area / (width * height) <= 0.85
        ):
            candidates.append((int(x), int(y), int(width), int(height)))

    if not candidates:
        return np.empty((0, 4), dtype=np.int32)

    # Spatially uniform selection avoids inspecting only a title or one text line.
    candidates.sort(key=lambda box: (box[1], box[0]))
    indices = np.linspace(0, len(candidates) - 1, min(maximum, len(candidates)))
    return np.asarray([candidates[round(index)] for index in indices], dtype=np.int32)


def masks_at_boxes(image, boxes):
    mask = ink_mask(image)
    boxes = np.asarray(boxes)

    if boxes.ndim != 2 or boxes.shape[1] != 4 or not np.isfinite(boxes).all():
        raise ValueError("Fixed glyph support must have shape N x 4")

    result = []

    for x, y, width, height in boxes.astype(int):
        if min(width, height) < 1 or min(x, y) < 0:
            raise ValueError("Fixed glyph boxes must have positive in-frame support")

        if x + width > mask.shape[1] or y + height > mask.shape[0]:
            raise ValueError("Fixed glyph boxes exceed the image frame")

        padding = max(2, round(0.25 * max(width, height)))
        x0, y0 = max(0, x - padding), max(0, y - padding)
        x1 = min(mask.shape[1], x + width + padding)
        y1 = min(mask.shape[0], y + height + padding)
        crop = mask[y0:y1, x0:x1]
        count, labels, statistics, centers = cv2.connectedComponentsWithStats(crop)

        if count <= 1:
            result.append(np.zeros((height, width), dtype=np.uint8))
            continue

        center = np.array([x + width / 2 - x0, y + height / 2 - y0])
        eligible = np.flatnonzero(statistics[1:, cv2.CC_STAT_AREA] >= 3) + 1

        if not len(eligible):
            result.append(np.zeros((height, width), dtype=np.uint8))
            continue

        selected = eligible[
            np.linalg.norm(centers[eligible] - center, axis=-1).argmin()
        ]
        result.append((labels == selected).astype(np.uint8))

    return result
