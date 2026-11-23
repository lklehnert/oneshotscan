"""Generated document layouts and separable coordinate and light defects."""

import cv2
import numpy as np

from oneshotscan.lighting.illumination import linear_to_srgb, srgb_to_linear
from research.raw_v4_followup.interior import lattice

ANALYSIS_HW = (160, 120)
GRID_HW = (11, 9)
MAX_DELTA = 0.075
MAX_GAIN = 4.0
PROFILES = ("clean", "bow-diffuse", "ridge-penumbra", "shear-cast", "mixed-clipped")


def procedural_page(rng, shape=ANALYSIS_HW):
    """Generate text columns, ruled tables and simple colored illustrations."""
    h, w = shape
    background = rng.integers(225, 256, size=3, dtype=np.uint8)
    image = np.broadcast_to(background, (h, w, 3)).copy()
    ink = tuple(int(x) for x in rng.integers(8, 96, size=3))
    margin = int(rng.integers(7, 13))
    font = int(
        rng.choice(
            [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_PLAIN]
        )
    )
    columns = int(rng.choice((1, 1, 2)))
    width = (w - 2 * margin) // columns

    for column in range(columns):
        left = margin + column * width
        y = int(rng.integers(18, 32))
        while y < h - margin:
            if y + 15 < h - margin and rng.random() < 0.15:
                _graphic(image, rng, left, y, width)
                y += int(rng.integers(19, 29))
                continue

            alphabet = "abcdeghijklmnpqrstuvwx     "
            text = "".join(rng.choice(list(alphabet), size=26))
            scale = float(rng.uniform(0.25, 0.42))
            while text and cv2.getTextSize(text, font, scale, 1)[0][0] > width - 3:
                text = text[:-1]

            cv2.putText(image, text, (left, y), font, scale, ink, 1, cv2.LINE_AA)
            y += int(rng.integers(7, 12))

    return image.astype(np.float32) / 255


def _graphic(image, rng, left, y, width):
    if rng.random() < 0.5:
        for x in range(left, left + width - 5, 7):
            height = int(rng.integers(3, 15))
            color = tuple(int(c) for c in rng.integers(35, 230, size=3))
            cv2.rectangle(image, (x, y), (x + 4, y + height), color, -1)
    else:
        for offset in (0, 5, 10, 15):
            cv2.line(
                image,
                (left, y + offset),
                (left + width - 5, y + offset),
                (70, 75, 90),
                1,
            )

        cv2.line(
            image, (left + width // 3, y), (left + width // 3, y + 15), (70, 75, 90), 1
        )


def residual(rng, profile):
    """Clean page UV -> distorted observation UV, fixed on all four edges."""
    u, v = lattice(GRID_HW).transpose(2, 0, 1)
    a, b = rng.choice((-1, 1), size=2) * rng.uniform(0.027, 0.058, size=2)
    if profile == "clean":
        return np.zeros((*GRID_HW, 2), np.float32)
    if profile == "bow-diffuse":
        dx, dy = 0.5 * a * np.cos(np.pi * v), b * np.cos(2 * np.pi * (u - 0.3))
    elif profile == "ridge-penumbra":
        ridge = np.tanh((u - rng.uniform(0.38, 0.62) - 0.32 * (v - 0.5)) * 10)
        dx, dy = a * ridge * 0.35, b * ridge
    elif profile == "shear-cast":
        dx, dy = a * (2 * v - 1), b * (2 * u - 1)
    else:
        dx = a * np.sin(2 * np.pi * v + rng.uniform(0, 2))
        dy = b * np.cos(2 * np.pi * u + rng.uniform(0, 2))

    taper = np.sin(np.pi * u) * np.sin(np.pi * v)
    delta = (np.stack([dx, dy], -1) * taper[..., None]).astype(np.float32)
    delta[[0, -1], :] = 0
    delta[:, [0, -1]] = 0
    return delta


def _sample(image, uv):
    dimensions = np.array(image.shape[:2][::-1], np.float32) - 1
    return cv2.remap(
        image,
        np.float32(uv * dimensions),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def synthesize_geometry(target, delta):
    uv = lattice(target.shape[:2]).astype(np.float32)
    inverse = uv
    for _ in range(8):
        inverse = uv - _sample(delta, inverse)

    return _sample(target, inverse)


def render_correction(image, delta):
    uv = lattice(image.shape[:2]).astype(np.float32)
    return _sample(image, uv + _sample(delta, uv))


def illuminate(rng, raw, profile):
    if profile == "clean":
        return raw.copy(), np.zeros_like(raw)

    u, v = lattice(raw.shape[:2]).astype(np.float32).transpose(2, 0, 1)
    angle = rng.uniform(0, 2 * np.pi)
    direction = np.cos(angle) * (u - 0.5) + np.sin(angle) * (v - 0.5)
    base = rng.uniform(0.56, 0.92) + rng.uniform(0.18, 0.55) * direction
    if profile in {"ridge-penumbra", "mixed-clipped"}:
        z = (direction - rng.uniform(-0.18, 0.18)) / rng.uniform(0.016, 0.065)
        base *= 1 - rng.uniform(0.36, 0.67) * (0.5 + 0.5 * np.tanh(z))

    cast = np.ones(3, np.float32)
    if profile in {"shear-cast", "mixed-clipped"}:
        cast = rng.uniform(0.64, 1.11, size=3) + direction[..., None] * rng.uniform(
            -0.35, 0.35, size=3
        )

    light = np.float32(np.clip(base[..., None] * cast, 0.13, 1.10))
    linear = srgb_to_linear(raw) * light
    if profile == "mixed-clipped":
        linear += 0.26 * np.maximum(direction, 0)[..., None]
        linear += np.float32(rng.normal(0, 0.004, size=linear.shape))

    observed = linear_to_srgb(np.clip(linear, 0, 1))
    return observed, np.float32(np.clip(-np.log(light), 0, np.log(MAX_GAIN)))
