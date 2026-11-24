"""Procedural source photographs with known albedo and incident light."""

import cv2
import numpy as np

from oneshotscan.lighting.illumination import linear_to_srgb, srgb_to_linear


KINDS = ("clean", "printed", "hard", "gradient", "crease", "mixed", "cast", "color")


def _pigment(rng, paper, neutral=False):
    value = rng.uniform(0.025, 0.75)
    rgb = np.full(3, value) if neutral else rng.uniform(0.02, 0.88, 3)
    return tuple(np.minimum(rgb, paper).tolist())


def _document(rng, n, kind):
    paper = rng.uniform(0.73, 0.96, 3)
    if rng.random() < 0.66:
        paper[:] = rng.uniform(0.76, 0.96)
    elif rng.random() < 0.45:
        paper *= rng.uniform(0.58, 0.89)

    document = np.full((n, n, 3), paper, np.float32)
    base_font = (
        cv2.FONT_HERSHEY_SIMPLEX if rng.random() < 0.6 else cv2.FONT_HERSHEY_COMPLEX
    )
    columns = int(rng.integers(1, 4))
    skip = int(rng.integers(7, 21))
    for c in range(columns):
        x = 8 + c * (n - 16) // columns
        for y in range(int(rng.integers(14, 28)), n - 8, skip):
            if rng.random() < 0.18:
                continue

            scale = rng.uniform(0.23, 0.44)
            letters = "".join(
                rng.choice(
                    list(
                        "abceirt THRS02345",
                    ),
                    int(rng.integers(8, 36)),
                )
            )
            while (
                len(letters) > 2
                and cv2.getTextSize(letters, base_font, scale, 1)[0][0]
                > (n - 24) // columns
            ):
                letters = letters[:-1]

            cv2.putText(
                document,
                letters,
                (x, y),
                base_font,
                scale,
                _pigment(rng, paper, True),
                1,
            )

    for _ in range(int(rng.integers(0, 5))):
        x, y = rng.integers(5, int(n * 0.80), 2)
        w, h = rng.integers(9, max(10, n // 2), 2)
        end = int(min(n - 4, x + w)), int(min(n - 4, y + h))
        cv2.rectangle(
            document,
            (int(x), int(y)),
            end,
            _pigment(rng, paper, rng.random() < 0.45),
            -1,
        )

    if rng.random() < 0.24:
        picture = cv2.resize(
            rng.uniform(0.10, 0.92, (8, 9, 3)).astype(np.float32),
            (n // 2, n // 3),
            interpolation=cv2.INTER_CUBIC,
        )
        document[
            n // 2 : n // 2 + picture.shape[0], n // 5 : n // 5 + picture.shape[1]
        ] = np.clip(picture, 0.04, 0.96)

    if kind == "printed" or rng.random() < 0.18:
        y, x = np.mgrid[-1 : 1 : complex(n), -1 : 1 : complex(n)]
        band = np.exp(
            -(
                (
                    (x + rng.uniform(-0.6, 0.6) * y - rng.uniform(-0.4, 0.4))
                    / rng.uniform(0.015, 0.12)
                )
                ** 2
            )
        )
        document *= (1 - rng.uniform(0.18, 0.64) * band[..., None]).astype(np.float32)

    return document


def _attenuation(rng, x, y, kind, *, return_crease=False):
    height, width = x.shape
    field = np.zeros((height, width, 3), dtype=np.float32)
    if kind in {"clean", "printed"}:
        if return_crease:
            return field, field.copy(), field.copy()

        return field, field.copy()

    direction = rng.uniform(0, 2 * np.pi)
    u = x * np.cos(direction) + y * np.sin(direction)
    v = -x * np.sin(direction) + y * np.cos(direction)
    step_x = u - rng.uniform(-0.41, 0.41) + rng.uniform(-0.16, 0.16) * v**2

    def deposit(profile, tint=0.21, strength=(0.38, 1.7)):
        gain = rng.uniform(*strength) * rng.uniform(1 - tint, 1 + tint, 3)
        return np.float32(profile[..., None] * gain)

    ambient = np.zeros_like(field)
    if kind in {"gradient", "mixed", "color"}:
        broad = np.clip(0.37 + 0.49 * u + rng.uniform(-0.17, 0.32) * v**2, 0, 1)
        ambient += deposit(broad, 0.55 if kind == "color" else 0.16, (0.44, 1.45))

    cast = np.zeros_like(field)
    if kind in {"hard", "mixed", "cast"}:
        width = rng.uniform(0.004, 0.14)
        profile = np.clip(0.5 + step_x / width, 0, 1)
        if kind == "cast" and rng.random() < 0.54:
            outline = ((u - rng.uniform(-0.7, 0.7)) / rng.uniform(0.21, 0.80)) ** 2 + (
                (v - rng.uniform(-1, 1)) / rng.uniform(0.45, 1.50)
            ) ** 2
            profile = np.clip((1.10 - outline) / rng.uniform(0.06, 0.45), 0, 1)

        cast += deposit(profile, 0.28, (0.43, 1.88))

    crease = np.zeros_like(field)
    if kind in {"crease", "mixed"}:
        for _ in range(int(rng.integers(1, 3))):
            ridge = (
                v
                + rng.uniform(-0.5, 0.5) * u
                + rng.uniform(-0.24, 0.24) * u**2
                - rng.uniform(-0.46, 0.46)
            )
            width = rng.uniform(0.008, 0.06)
            profile = np.exp(
                -0.5 * (ridge / width) ** 2
                - 0.5 * ((u - rng.uniform(-0.40, 0.40)) / rng.uniform(0.26, 0.65)) ** 4
            )
            crease += deposit(profile, 0.12, (0.25, 1.47))

    if rng.random() < 0.22 or kind == "color":
        ambient += rng.uniform(0, 0.44 if kind == "color" else 0.22, (1, 1, 3)).astype(
            np.float32
        )

    actual = np.minimum(ambient + cast + crease, np.log(6)).astype(np.float32)
    backdrop = ambient * rng.choice([0.0, 1.0, 1.0])
    if rng.random() < (0.76 if kind == "cast" else 0.43):
        backdrop += cast

    if return_crease:
        crease_effect = actual - np.minimum(ambient + cast, np.log(6))
        return actual, backdrop, crease_effect

    return actual, backdrop


def _surface_light(rng, x, y, paper, kind):
    """Directional and diffuse light on sloped facets and curved creases.

    This models projected surface normals, not occlusion or a folded warp.
    Only the cast term can be shared with the table; paper normals cannot.
    """
    if kind in {"clean", "printed"}:
        zero = np.zeros((*x.shape, 3), dtype=np.float32)
        return zero, zero.copy()

    angle = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(angle), np.sin(angle)
    u, v = c * x + s * y, -s * x + c * y
    slope_u = np.zeros_like(x)
    slope_v = np.zeros_like(y)

    if kind in {"hard", "mixed"}:
        # A narrow hinge joins two facets with differently oriented normals.
        hinge = (u - rng.uniform(-0.46, 0.46)) / rng.uniform(0.006, 0.063)
        side = np.tanh(hinge)
        slope_u += rng.uniform(0.10, 1.05) * side + rng.uniform(-0.34, 0.34)

    if kind in {"crease", "mixed"}:
        for _ in range(int(rng.integers(1, 4))):
            curvature = rng.uniform(-0.36, 0.36)
            width = rng.uniform(0.008, 0.062)
            center = (v - rng.uniform(-0.54, 0.54) - curvature * u**2) / width
            length = rng.uniform(0.28, 0.86)
            along = (u - rng.uniform(-0.40, 0.40)) / length
            height = rng.uniform(0.46, 1.58) * width
            bell = height * np.exp(-0.5 * center**2 - 0.5 * along**4)
            cross_slope = -center * bell / width
            slope_u += -2 * curvature * u * cross_slope - 2 * along**3 * bell / length
            slope_v += cross_slope

    light_angle = rng.uniform(0, 2 * np.pi)
    light_height = rng.uniform(0.19, 1.19)
    lx = np.cos(light_angle) * np.cos(light_height)
    ly = np.sin(light_angle) * np.cos(light_height)
    lz = np.sin(light_height)
    normalizer = np.sqrt(1 + slope_u**2 + slope_v**2)
    diffuse = np.clip((lz - lx * slope_u - ly * slope_v) / normalizer, 0, 1)

    gradient = np.ones_like(x)
    if kind in {"gradient", "mixed", "color"}:
        bx, by = rng.uniform(-2.5, 2.5, 2)
        distance_sq = (x - bx) ** 2 + (y - by) ** 2 + rng.uniform(1.1, 6.1)
        gradient = np.min(distance_sq[paper]) / distance_sq

    visibility = np.ones_like(x)
    if kind == "cast" or (kind == "mixed" and rng.random() < 0.42):
        cut = v + rng.uniform(-0.40, 0.40) * u**2 - rng.uniform(-0.6, 0.6)
        visibility -= np.clip(0.5 + cut / rng.uniform(0.02, 0.21), 0, 1)

    ambient = rng.uniform(0.14, 0.46) * rng.uniform(0.78, 1.24, 3)
    direct = rng.uniform(0.54, 0.94) * rng.uniform(0.82, 1.18, 3)
    intensity = ambient + (gradient * visibility * diffuse)[..., None] * direct
    reference = np.percentile(intensity[paper], 98, axis=0)
    neutral_cast = np.log(reference / np.maximum(intensity, 0.01))
    if kind == "color":
        neutral_cast += rng.uniform(0, 0.46, 3)

    backdrop = np.zeros_like(intensity)
    if rng.random() < 0.66:
        tabletop = ambient + (gradient * visibility * lz)[..., None] * direct
        backdrop = np.log(tabletop.max(axis=(0, 1)) / tabletop)

    return tuple(np.float32(np.clip(a, 0, np.log(6))) for a in (neutral_cast, backdrop))


def intrinsic_scene(
    index, *, edge=192, seed=75611, kind=None, family="analytic", document=None
):
    if family not in {"analytic", "surface"}:
        raise ValueError(f"Unknown scene family: {family}")

    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    kind = KINDS[index % len(KINDS)] if kind is None else kind
    if document is None:
        sheet = _document(rng, edge, kind)
    else:
        if document.shape != (edge, edge, 3):
            raise ValueError("A relit document must match the simulated raster")

        sheet = srgb_to_linear(document)

    if family == "surface" and document is None:
        # Learn that wide gray blocks and gradients can be part of the print.
        if rng.random() < 0.32:
            alpha = rng.uniform(0.27, 0.87)
            center = rng.uniform(0.2, 0.8) * edge
            arrangement = np.arange(edge)[:, None] + np.arange(edge) * rng.uniform(
                -0.5, 0.5
            )
            width = rng.choice([1.0, 0.22 * edge, 0.62 * edge])
            pigment = np.clip(0.5 + (arrangement - center) / width, 0, 1)
            sheet *= np.float32(1 - alpha * pigment[..., None])

        if rng.random() < 0.35:
            sheet *= rng.uniform(0.40, 0.94, 3).astype(np.float32)

    source_xy = np.float32([[0, 0], [edge - 1, 0], [edge - 1, edge - 1], [0, edge - 1]])
    x0, x1 = rng.uniform(0, 0.21, 2) * (edge - 1)
    y0, y1 = rng.uniform(0, 0.23, 2) * (edge - 1)
    quad = np.float32(
        [
            [x0, y0],
            [edge - 1 - x1, y0],
            [edge - 1 - x1, edge - 1 - y1],
            [x0, edge - 1 - y1],
        ]
    )
    if rng.random() < 0.84:
        quad += rng.uniform(-0.072 * edge, 0.072 * edge, (4, 2)).astype(np.float32)

    transform = cv2.getPerspectiveTransform(source_xy, quad)
    paper = cv2.warpPerspective(
        np.ones(sheet.shape[:2], np.uint8),
        transform,
        (edge, edge),
        flags=cv2.INTER_NEAREST,
    ).astype(bool)
    warped = cv2.warpPerspective(
        sheet, transform, (edge, edge), borderMode=cv2.BORDER_REPLICATE
    )

    bounds = np.linspace(-1, 1, edge, dtype=np.float32)
    x, y = np.meshgrid(bounds, bounds)
    detail = cv2.resize(
        rng.uniform(-0.13, 0.13, (8, 8, 3)).astype(np.float32),
        (edge, edge),
        interpolation=cv2.INTER_LINEAR,
    )
    material = np.clip(rng.uniform(0.13, 0.62, (1, 1, 3)) + detail, 0.04, 0.91)
    material *= 1 - 0.15 * (
        np.sin(rng.uniform(11, 41) * x + rng.uniform(-31, 31) * y)[..., None] > 0.81
    )

    target = np.where(paper[..., None], warped, material)
    if family == "surface":
        log_gain, environment = _surface_light(rng, x, y, paper, kind)
    else:
        log_gain, environment = _attenuation(rng, x, y, kind)

    total = np.where(paper[..., None], log_gain, environment)
    photo = linear_to_srgb(target * np.exp(-total))
    if rng.random() < 0.53:
        quality = int(rng.integers(62, 98))
        success, buf = cv2.imencode(
            ".jpg",
            np.uint8(np.rint(photo[..., ::-1] * 255)),
            [cv2.IMWRITE_JPEG_QUALITY, quality],
        )
        if not success:
            raise RuntimeError("Could not encode procedural photo")

        photo = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32) / 255

    return photo, paper, np.float32(log_gain), linear_to_srgb(target), transform
