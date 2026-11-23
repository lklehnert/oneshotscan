"""Controlled photo-domain pairs with identical document geometry and content."""

import cv2
import numpy as np

from oneshotscan.lighting.illumination import linear_to_srgb

PROFILES = (
    "shared-hard",
    "shared-penumbra",
    "shared-diffuse",
    "shared-gradient",
    "paper-gradient",
    "matched-gradients",
    "paper-only",
    "outside-only",
    "outside-material",
    "matched-materials",
    "clean",
    "narrow-context",
    "crease-only",
    "printed-band",
    "mixed-internal",
    "mixed-shared",
)


def _page(rng, index):
    shape = 382, 302
    color = rng.uniform(0.54, 0.94, 3).astype(np.float32)
    page = np.tile(color, (*shape, 1))
    for y in range(34, 356, 18):
        if index % 4 == 3 and 124 < y < 271:
            continue

        x = 23
        for _ in range(11):
            width = int(rng.integers(5, 29))
            if x + width >= 281:
                break

            cv2.rectangle(
                page,
                (x, y),
                (x + width, y + int(rng.integers(2, 5))),
                (0.025, 0.03, 0.035),
                -1,
            )
            x += width + int(rng.integers(4, 11))

    if index % 4 >= 2:
        cv2.rectangle(page, (68, 127), (237, 264), (0.12, 0.30, 0.53), -1)
        cv2.circle(page, (172, 193), 40, (0.75, 0.16, 0.17), -1)

    return page


def scene(index, profile):
    if profile not in PROFILES:
        raise ValueError(f"Unknown source-light scene: {profile}")

    rng = np.random.default_rng(62981 + index)
    page = _page(rng, index)
    h, w = 460, 540
    if profile == "narrow-context":
        corners = np.float32([[73, 11], [470, 14], [460, 443], [79, 450]])
    else:
        corners = np.float32([[101, 80], [419, 63], [438, 374], [116, 396]])
        corners += rng.uniform(-14, 14, size=(4, 2)).astype(np.float32)

    ph, pw = page.shape[:2]
    rectangle = np.float32([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]])
    transform = cv2.getPerspectiveTransform(rectangle, corners)
    mask = cv2.warpPerspective(
        np.ones((ph, pw), dtype=np.uint8), transform, (w, h), flags=cv2.INTER_NEAREST
    ).astype(bool)
    sheet = cv2.warpPerspective(
        page, transform, (w, h), borderMode=cv2.BORDER_REPLICATE
    )
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    table_color = rng.uniform(0.18, 0.53, 3).astype(np.float32)
    grain = 1 + 0.035 * np.sin(x / 6 + 0.07 * y) + 0.025 * np.sin(y / 4.8)
    table = grain[..., None] * table_color
    # Narrow-margin cases have a nearly vertical edge, leaving too little
    # backdrop above and below its crossing to support the context test.
    slope = 0.035 if profile == "narrow-context" else rng.uniform(-0.54, 0.55)
    offset = rng.uniform(-35, 39)
    position = x - w / 2 + slope * (y - h / 2) - offset
    width = {"shared-penumbra": 11.0, "shared-diffuse": 96.0}.get(profile, 1.4)
    signed = (-1 if index % 2 else 1) * position
    shadow = np.clip(0.5 - signed / width, 0, 1)
    attenuation = np.float32(np.exp(-rng.uniform(0.48, 1.18) * shadow))
    ramp = (signed.max() - signed) / np.ptp(signed)
    gradient = np.exp(-1.3 * ramp)
    if profile.endswith("gradient") or profile == "matched-gradients":
        attenuation = gradient

    # Local crease is a finite, slightly bent trough, at a different angle
    # from the sharp transition. The corresponding printed control has the
    # same observed trough but no missing light.
    crease_center = 233 + 0.18 * (x - 270) + 0.00075 * (x - 270) ** 2
    crease_width = 4.2 + 1.4 * np.cos(x / 73)
    crease = np.exp(
        -0.67
        * np.exp(-0.5 * ((y - crease_center) / crease_width) ** 2)
        * np.exp(-0.5 * ((x - 270) / 88) ** 4)
    )

    if profile in ("outside-material", "matched-materials", "matched-gradients"):
        table *= attenuation[..., None]

    if profile in ("matched-materials", "matched-gradients"):
        sheet *= attenuation[..., None]

    if profile == "printed-band":
        sheet *= crease[..., None]

    clean = np.where(mask[..., None], sheet, table)
    transmission = np.ones((h, w), dtype=np.float32)
    if profile.startswith("shared-") or profile == "narrow-context":
        transmission = attenuation
    elif profile in ("paper-only", "paper-gradient"):
        transmission = np.where(mask, attenuation, 1)
    elif profile == "outside-only":
        transmission = np.where(mask, 1, attenuation)
    elif profile == "crease-only":
        transmission = np.where(mask, crease, 1)
    elif profile == "mixed-internal":
        transmission = gradient * np.where(mask, attenuation * crease, 1)
    elif profile == "mixed-shared":
        transmission = gradient * attenuation * np.where(mask, crease, 1)

    photo = linear_to_srgb(clean * transmission[..., None])
    target = linear_to_srgb(clean)
    u, v = np.meshgrid(np.linspace(0.014, 0.986, 17), np.linspace(0.014, 0.986, 23))
    page_xy = np.float32(np.stack((u * (pw - 1), v * (ph - 1)), axis=-1))
    grid = cv2.perspectiveTransform(page_xy.reshape(-1, 1, 2), transform).reshape(
        page_xy.shape
    )
    return photo, target, mask, grid
