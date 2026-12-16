"""Generate photographed documents and their geometric labels from a seed."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from math import cos, sin
from pathlib import Path

import cv2 as cv
import numpy as np


VERSION = 1
SPLITS = ("train", "validation", "test")
FORMATS = {"a4": 210 / 297, "letter": 8.5 / 11, "legal": 8.5 / 14,
           "square": 1.0, "receipt": 0.43, "landscape": 297 / 210}
FOLDS = ("flat", "round", "single", "accordion", "cross", "mixed")
RIGID_ACCORDION = "rigid-accordion"
OBLIQUE_ACCORDION = "rigid-oblique-accordion"
LAYOUTS = ("article", "report", "flyer", "form", "invoice")
BACKGROUNDS = ("wood", "fabric", "stone", "desk", "tiles")
CAMERAS = ("clean", "phone", "wide", "low-light")
DEFAULTS = {
    "formats": list(FORMATS), "folds": list(FOLDS), "layouts": list(LAYOUTS),
    "backgrounds": list(BACKGROUNDS), "cameras": list(CAMERAS),
    "long_edge": [400, 900], "fold_strength": [0.18, 1.0],
    "clutter": 0.72,
}


@dataclass
class Document:
    photo: np.ndarray
    reference: np.ndarray
    paper: np.ndarray
    backward: np.ndarray
    folds: list
    metadata: dict
    forward: np.ndarray | None = None


def configuration(path=None):
    overrides = json.loads(path.read_text(encoding="utf-8")) if path else {}
    if not isinstance(overrides, dict) or set(overrides) - DEFAULTS.keys():
        raise ValueError(f"Configuration accepts these keys: {', '.join(DEFAULTS)}")
    config = {**DEFAULTS, **overrides}
    for key in ("formats", "folds", "layouts", "backgrounds", "cameras"):
        values = config[key]
        allowed = [*DEFAULTS[key], RIGID_ACCORDION, OBLIQUE_ACCORDION] if key == "folds" else DEFAULTS[key]
        if not isinstance(values, list) or not values or any(value not in allowed for value in values):
            raise ValueError(f"{key} must select from {allowed}")
    for key, minimum, maximum in (("long_edge", 240, 2400), ("fold_strength", 0.05, 1.0)):
        values = config[key]
        if (not isinstance(values, list) or len(values) != 2
                or any(not isinstance(value, (int, float)) for value in values)
                or not minimum <= values[0] <= values[1] <= maximum
                or (key == "long_edge" and any(type(value) is not int for value in values))):
            raise ValueError(f"{key} must give an ordered range between {minimum} and {maximum}")
    if not isinstance(config["clutter"], (int, float)) or not 0 <= config["clutter"] <= 1:
        raise ValueError("clutter must be a probability between 0 and 1")
    return config


def sample_id(seed, split, index):
    return f"{seed}-{split}-{index:06d}"


def noise_field(rng, w, h, cols, rows):
    return cv.resize(rng.standard_normal((rows, cols), dtype=np.float32), (w, h),
                     interpolation=cv.INTER_CUBIC)


def illustration(rng, w, h):
    """A printed landscape with terrain, clouds and palette changes."""
    y, x = np.indices((h, w), dtype=np.float32)
    y /= h
    x /= w
    sky = np.array([185, 143, 111]) + 43 * y[..., None]
    sky += noise_field(rng, w, h, 11, 6)[..., None] * 13
    for level in range(4):
        ridge = (0.50 + 0.113 * level + 0.060 * np.sin(x * (11 + level) + rng.uniform(0, 6))
                 + 0.032 * noise_field(rng, w, h, 19, 3))
        color = rng.uniform([52, 65, 38], [116, 128, 104])
        terrain = color + (12 * noise_field(rng, w, h, 23, 16) + 35 * (y - ridge))[..., None]
        sky = np.where((y > ridge)[..., None], terrain, sky)
    return np.uint8(np.clip(sky, 0, 255))


WORDS = ("Field measurements show the difference between samples under changing conditions. "
         "Each observation includes a short description of the method and its limitations. "
         "The analysis compares regional variation with previous reports and records the results "
         "for review. Several groups contributed to the survey and checked the collected records. "
         "Changes in the study area affect the distribution and the date of the next inspection.").split()
TITLES = ("Field notes", "Quarterly review", "Workshop guide", "Survey results", "Site inspection")


def print_page(rng, aspect, layout, long_edge):
    w, h = round(long_edge * min(aspect, 1)), round(long_edge * min(1 / aspect, 1))
    base = rng.integers(224, 252)
    paper = np.empty((h, w, 3), dtype=np.uint8)
    paper[:] = np.clip(base + rng.integers(-9, 8, 3), 0, 255)
    ink = tuple(map(int, rng.integers(19, 65, 3)))
    accent = tuple(map(int, rng.integers([48, 65, 50], [175, 154, 174])))
    margin = max(13, round(w * rng.uniform(.048, .088)))
    size = rng.uniform(.00115, .00185) * min(w, h)
    thickness = max(1, round(size * 1.5))
    line_h = max(9, round(size * 29))

    def put(value, x, y, scale=size, color=ink, face=cv.FONT_HERSHEY_SIMPLEX):
        cv.putText(paper, value, (int(x), int(y)), face, scale, color,
                   max(1, round(scale * 1.5)), cv.LINE_AA)

    def paragraph(x, y, width, end):
        current = int(rng.integers(len(WORDS)))
        face = cv.FONT_HERSHEY_COMPLEX if layout == "article" else cv.FONT_HERSHEY_SIMPLEX
        # A long word must fit even in a narrow receipt or column.
        max_width = max(cv.getTextSize(word, face, 1, thickness)[0][0] for word in WORDS)
        scale = min(size, (width - 2) / max_width)
        for row in range(y, end, line_h):
            if rng.random() < .08:
                continue
            line = ""
            for _ in range(65):
                word = WORDS[current % len(WORDS)]
                trial = f"{line} {word}".lstrip()
                if cv.getTextSize(trial, face, scale, thickness)[0][0] > width:
                    break
                current += 1
                line = trial
            put(line, x, row, scale, face=face)

    title = {"invoice": "INVOICE", "form": "Inspection form"}.get(layout, rng.choice(TITLES))
    heading = min(size * rng.uniform(1.7, 2.8), (w - 2 * margin) / (20 * len(title)))
    top = round(h * .081)
    put(title, margin, top, heading, accent)
    put(f"Series {rng.integers(11, 99)}  /  {rng.integers(1998, 2039)}", margin, top + line_h, size * .85)
    y0 = top + 2 * line_h
    end = h - margin - line_h
    cv.line(paper, (margin, y0), (w - margin, y0), accent, thickness, cv.LINE_AA)
    y0 += line_h

    if layout in ("form", "invoice"):
        y = y0
        barcode_h = round(h * .09)
        if rng.random() < .75:
            for x in range(w - margin - round(w * .25), w - margin, max(2, thickness + 1)):
                if rng.random() < .58:
                    cv.line(paper, (x, y), (x, y + barcode_h), ink, thickness)
        put(f"Ref. {rng.integers(10000, 99999)}", margin, y + line_h)
        y += barcode_h + line_h
        fields = ("Item", "Quantity", "Amount") if layout == "invoice" else ("Observation", "Check", "Notes")
        edges = [margin, round(.49 * w), round(.70 * w), w - margin]
        for j, field in enumerate(fields):
            put(field, edges[j] + 4, y, size * .83, accent)
        table_end = end - 4 * line_h
        step = max(line_h + 5, (table_end - y) // int(rng.integers(7, 16)))
        for number, row in enumerate(range(y + 4, table_end - line_h, step)):
            cv.line(paper, (margin, row), (w - margin, row), accent, 1, cv.LINE_AA)
            if layout == "invoice" or rng.random() < .6:
                put(f"{number + 1}. {WORDS[int(rng.integers(len(WORDS)))].title()}", margin + 4, row + line_h)
                put(str(rng.integers(1, 99)), edges[1] + 4, row + line_h)
                if layout == "invoice":
                    put(f"{rng.uniform(1, 99):.2f}", edges[2] + 4, row + line_h)
            for x in edges:
                cv.line(paper, (x, row), (x, min(row + step, table_end)), accent, 1, cv.LINE_AA)
        paragraph(margin, end - line_h, w - 2 * margin, end + line_h)
    else:
        body_top = y0
        figure_space = end - y0 - 4 * line_h
        gw = w - 2 * margin
        if (layout != "article" or rng.random() < .7) and figure_space > 0 and gw > 0:
            gh = min(round(h * rng.uniform(.16, .33)), figure_space)
            if layout == "flyer" or rng.random() < .45:
                paper[y0:y0 + gh, margin:w - margin] = illustration(rng, gw, gh)
            else:
                x = np.linspace(margin + gw * .09, w - margin - gw * .04, 12).astype(int)
                baseline = y0 + gh - line_h
                for level in range(5):
                    y = baseline - level * max(1, (gh - line_h) // 5)
                    cv.line(paper, (x[0], y), (x[-1], y), (177, 175, 170), 1, cv.LINE_AA)
                for series in range(2):
                    heights = rng.uniform(.14, .87, len(x)) * (gh - line_h)
                    points = np.column_stack((x, baseline - heights)).astype(np.int32)
                    color = accent if series else (61, 93, 147)
                    if layout == "report" and series == 0:
                        for xx, yy in points:
                            cv.rectangle(paper, (xx - max(2, gw // 55), yy),
                                         (xx, baseline), color, -1)
                    else:
                        cv.polylines(paper, [points], False, color, thickness + 1, cv.LINE_AA)
                        for point in points:
                            cv.circle(paper, point, thickness + 1, color, -1, cv.LINE_AA)
            body_top = y0 + gh + line_h
            put("Fig. 1  /  Summary of observations", margin, body_top, size * .83, accent)
            body_top += 2 * line_h
        columns = 2 if layout in ("article", "report") and w >= 300 and rng.random() < .8 else 1
        column_w = (w - 2 * margin - (columns - 1) * margin) // columns
        for col in range(columns):
            paragraph(margin + col * (column_w + margin), body_top, column_w, end)
    put(str(rng.integers(1, 28)), w - 2 * margin, h - margin // 2, size * .85, accent)
    return paper


def background(rng, w, h, material, clutter):
    y, x = np.indices((h, w), dtype=np.float32)
    angle = rng.uniform(-np.pi, np.pi)
    s = np.cos(angle) * x + np.sin(angle) * y
    t = -np.sin(angle) * x + np.cos(angle) * y
    fine = noise_field(rng, w, h, max(4, w // 12), max(4, h // 12))
    coarse = noise_field(rng, w, h, 9, 7)
    if material == "wood":
        tone = rng.uniform(49, 171)
        color = tone + rng.uniform([-16, 0, 12], [-5, 10, 34])
        grain = 11 * np.sin(t * .22 + 1.2 * coarse + .23 * np.sin(s * .036))
        grain += 5 * np.sin(t * 1.65 + coarse * 2) - 30 * np.exp(-((t % 117) / 2)**2)
    elif material == "fabric":
        palette = [[92, 82, 70], [102, 122, 139], [85, 103, 87], [143, 133, 129]]
        color = np.asarray(palette[rng.integers(len(palette))]) + rng.uniform(-22, 24)
        grain = 10 * np.cos(t * 1.5) * np.sin(s * 1.9) + 15 * np.sin(t * .028 + coarse * .15)
    elif material == "tiles":
        color = rng.uniform(104, 221, 3)
        color = .25 * color + .75 * color.mean()
        grain = -37 * ((s % 104 < 3) | (t % 104 < 3)) + 6 * np.sin(coarse * 7)
    elif material == "stone":
        color = rng.uniform(53, 190, 3)
        color = .35 * color + .65 * color.mean()
        grain = 13 * np.sin(coarse * 3 + fine * .21) + 8 * np.abs(fine)
    else:
        color = rng.uniform(55, 190) + rng.uniform(-24, 24, 3)
        grain = fine * 2
    field = grain + 6 * fine + 8 * coarse - 36 * (x / w - .5)**2
    scene = np.uint8(np.clip(color + field[..., None], 0, 255))
    if rng.random() < clutter:
        # A partially covered printout, notebook or envelope with its own edge.
        cx, cy = rng.uniform(-.05, 1.05) * w, rng.uniform(-.05, 1.05) * h
        ww, hh = w * rng.uniform(.26, .67), h * rng.uniform(.28, .77)
        box = cv.boxPoints(((cx, cy), (ww, hh), rng.uniform(-55, 55)))
        cv.fillConvexPoly(scene, np.rint(box + [4, 6]).astype(np.int32), (55, 55, 54), cv.LINE_AA)
        if rng.random() < .72:
            backing = print_page(rng, ww / hh, rng.choice(LAYOUTS), 440)
            rows, cols = backing.shape[:2]
            source = np.float32([[0, rows - 1], [0, 0], [cols - 1, 0], [cols - 1, rows - 1]])
            affine = cv.getAffineTransform(source[:3], box[:3])
            cv.warpAffine(backing, affine, (w, h), dst=scene, borderMode=cv.BORDER_TRANSPARENT)
        else:
            tint = tuple(map(int, rng.integers(145, 227, 3)))
            cv.fillConvexPoly(scene, np.rint(box).astype(np.int32), tint, cv.LINE_AA)
    if rng.random() < clutter:
        # Out-of-focus object entering from an edge.
        cx, cy = rng.choice([.01, .99]) * w, rng.uniform(0, 1) * h
        axes = (max(2, round(.12 * w)), max(2, round(.047 * h)))
        col = tuple(map(int, rng.integers(24, 166, 3)))
        cv.ellipse(scene, (int(cx), int(cy)), axes, rng.uniform(0, 180), 0, 360, col, -1, cv.LINE_AA)
    return scene


def rotation(yaw, pitch, roll):
    a, b, c = np.cos([yaw, pitch, roll])
    d, e, f = np.sin([yaw, pitch, roll])
    return np.float32([[c, -f, 0], [f, c, 0], [0, 0, 1]]) @ np.float32(
        [[a, d * e, d * b], [0, b, -e], [-d, a * e, a * b]])


def hinge_layout(rng, family, strength):
    if family == RIGID_ACCORDION:
        offsets = np.linspace(-.30, .30, rng.integers(2, 6)) + rng.uniform(-.06, .06)
        offsets += rng.uniform(-.028, .028, len(offsets))
        turns = strength * rng.uniform(.72, 1.30, len(offsets))
        handedness = int(rng.choice([-1, 1]))
        return [(0., 1., float(offset), float(turn * handedness * (-1)**i))
                for i, (offset, turn) in enumerate(zip(offsets, turns, strict=True))]
    angle = rng.uniform(-.32, .32) + rng.choice([0, np.pi / 2])
    if family == "single":
        axes = [(angle, rng.uniform(-.28, .28))]
    elif family == "accordion":
        offsets = np.linspace(-.31, .31, rng.integers(2, 6)) + rng.uniform(-.04, .04)
        axes = [(angle + rng.uniform(-.045, .045), offset) for offset in offsets]
    elif family == "cross":
        axes = [(angle, rng.uniform(-.20, .20)), (angle + rng.uniform(1.2, 1.8), rng.uniform(-.20, .20))]
    elif family == "mixed":
        axes = [(heading, offset) for heading, offset in
                zip(rng.uniform(0, np.pi, rng.integers(3, 7)), rng.uniform(-.33, .33, 6))]
    else:
        axes = []
    hinges = []
    for i, (angle, offset) in enumerate(axes):
        a, b = map(float, [np.cos(angle), np.sin(angle)])
        # Leave at least one visible segment when a crease runs near a corner.
        limit = .41 * (abs(a) + abs(b))
        hinges.append((a, b, max(-limit, min(limit, float(offset))),
                       float(strength * rng.uniform(.19, .62) * (-1)**i)))
    return hinges


@dataclass
class Surface:
    aspect: float
    hinges: list
    curl: float
    twist: float
    phase: float
    camera: np.ndarray
    distance: float
    radial: float
    scale: float = 1.0
    cx: float = 0.0
    cy: float = 0.0
    rigid_accordion: bool = False

    def accordion_profile(self, v, relief):
        return self.folded_profile(v - np.float32(.5), relief, 1.)

    def folded_profile(self, p, relief, offset_scale):
        """Integrate unit tangents perpendicular to a set of parallel folds."""
        angle = -.5 * self.hinges[0][3] * relief
        dy, dz = np.full_like(p, cos(angle)), np.full_like(p, sin(angle))
        y, z = p * dy, p * dz
        for _, _, offset, turn in self.hinges:
            offset *= offset_scale
            next_angle = angle + turn * relief
            change_y = cos(next_angle) - cos(angle)
            change_z = sin(next_angle) - sin(angle)
            distance = np.maximum(0., p - offset) - max(0., -offset)
            y += change_y * distance
            z += change_z * distance
            dy += change_y * (p > offset)
            dz += change_z * (p > offset)
            angle = next_angle
        return y, z, dy, dz

    def oblique_profile(self, u, v, relief):
        x, y = (u - .5) * self.aspect, v - .5
        a, b = self.hinges[0][:2]
        # Convert the crease normal from unit-square to physical page coordinates.
        normal_length = np.hypot(a / self.aspect, b)
        nx, ny = a / (self.aspect * normal_length), b / normal_length
        distance = nx * x + ny * y
        folded, z, planar, vertical = self.folded_profile(distance, relief, 1. / normal_length)
        displacement = folded - distance
        xyz = (x + nx * displacement, y + ny * displacement, z)
        du, dv = nx * self.aspect, ny
        change = planar - 1.
        along = (self.aspect + nx * du * change, ny * du * change, du * vertical)
        across = (nx * dv * change, 1. + ny * dv * change, dv * vertical)
        normal = (-nx * vertical, -ny * vertical, planar)
        return xyz, along, across, normal

    def height(self, u, v, relief):
        x, y = u - np.float32(.5), v - np.float32(.5)
        ax = np.pi * (1.3 * x + .21 * y) + self.phase
        ay = np.pi * (1.5 * y - .27 * x)
        z = self.curl * (np.sin(ax) + .57 * np.cos(ay)) + self.twist * x * y
        zu = self.curl * np.pi * (1.3 * np.cos(ax) + .57 * .27 * np.sin(ay)) + self.twist * y
        zv = self.curl * np.pi * (.21 * np.cos(ax) - .57 * 1.5 * np.sin(ay)) + self.twist * x
        for a, b, offset, slope in self.hinges:
            line = a * x + b * y - offset
            z += slope * (abs(line) - abs(offset))
            zu += slope * a * np.sign(line)
            zv += slope * b * np.sign(line)
        return z * relief, zu * relief, zv * relief

    def project(self, u, v, relief=1.0, derivatives=False):
        x = (u - .5) * self.aspect
        oblique = self.rigid_accordion and self.hinges[0][0] != 0.
        if oblique:
            (x, y, z), along, across, _ = self.oblique_profile(u, v, relief)
        elif self.rigid_accordion:
            y, z, yv, zv = self.accordion_profile(v, relief)
            zu = np.zeros_like(u)
        else:
            z, zu, zv = self.height(u, v, relief)
            y, yv = v - .5, 1.
        r = self.camera
        X = r[0, 0] * x + r[0, 1] * y + r[0, 2] * z
        Y = r[1, 0] * x + r[1, 1] * y + r[1, 2] * z
        Z = r[2, 0] * x + r[2, 1] * y + r[2, 2] * z + self.distance
        # Inverse iterations extrapolate outside the page, potentially up to
        # the camera plane. Bound that extension before applying lens distortion.
        near = self.distance * .10
        in_front = Z > near
        Z = np.maximum(Z, near)
        nx, ny = X / Z, Y / Z
        distortion = 1 + self.radial * (nx * nx + ny * ny)
        px, py = nx * distortion * self.scale + self.cx, ny * distortion * self.scale + self.cy
        if not derivatives:
            return px, py
        if oblique:
            du = tuple(row[0] * along[0] + row[1] * along[1] + row[2] * along[2] for row in r)
            dv = tuple(row[0] * across[0] + row[1] * across[1] + row[2] * across[2] for row in r)
        else:
            along_camera = r[:, 0] * self.aspect
            across_camera = r[:, 1]
            du = tuple(basis + normal * zu for basis, normal in zip(along_camera, r[:, 2]))
            dv = tuple(yv * basis + normal * zv for basis, normal in zip(across_camera, r[:, 2]))
        depth_u = in_front * du[2]
        depth_v = in_front * dv[2]
        nxu = (du[0] - nx * depth_u) / Z
        nyu = (du[1] - ny * depth_u) / Z
        nxv = (dv[0] - nx * depth_v) / Z
        nyv = (dv[1] - ny * depth_v) / Z
        extra_u = 2 * self.radial * (nx * nxu + ny * nyu)
        extra_v = 2 * self.radial * (nx * nxv + ny * nyv)
        J = ((nxu * distortion + nx * extra_u) * self.scale,
             (nxv * distortion + nx * extra_v) * self.scale,
             (nyu * distortion + ny * extra_u) * self.scale,
             (nyv * distortion + ny * extra_v) * self.scale)
        return px, py, J

    def fold_lines(self):
        lines = []
        for a, b, offset, _ in self.hinges:
            if abs(a) > abs(b):
                v = np.linspace(0, 1, 241, dtype=np.float32)
                u = .5 + (offset - b * (v - .5)) / a
                hits = [(edge, .5 + (offset - a * (edge - .5)) / b)
                        for edge in (0., 1.) if abs(b) > 1e-6]
            else:
                u = np.linspace(0, 1, 241, dtype=np.float32)
                v = .5 + (offset - a * (u - .5)) / b
                hits = [(.5 + (offset - b * (edge - .5)) / a, edge)
                        for edge in (0., 1.) if abs(a) > 1e-6]
            keep = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
            points = np.column_stack((u[keep], v[keep]))
            extras = [point for point in hits if min(point) >= 0 and max(point) <= 1]
            # Sample exact intersections with the other creases as well.
            for c, d, shift, _ in self.hinges:
                if abs(a * d - b * c) > 1e-5:
                    pu, pv = np.linalg.solve([[a, b], [c, d]], [offset, shift]) + .5
                    if 0 < pu < 1 and 0 < pv < 1:
                        extras.append((pu, pv))
            if extras:
                points = np.vstack((points, extras)).astype(np.float32)
                points = points[np.argsort(points[:, int(abs(a) > abs(b))])]
            xy = np.stack(self.project(*points.T), axis=-1)
            lines.append({"uv": points.tolist(), "xy": xy.tolist()})
        return lines


def inverse(surface, xx, yy, *, robust=False):
    # First invert the flat sheet, then introduce the relief gradually. This
    # keeps the iteration on the correct side when crossing crease kinks.
    u = np.full_like(xx, .5)
    v = np.full_like(yy, .5)
    schedule = (0, 0, .60, 1, 1, 1, 1)
    if robust:
        schedule = (0, 0, .25, .50, .75, .90) + (1,) * 27
    def advance(x, y, u, v, relief, step):
        px, py, (a, b, c, d) = surface.project(u, v, relief, derivatives=True)
        dx, dy = x - px, y - py
        determinant = a * d - b * c
        safe = np.where(determinant > 1e-5, determinant, np.inf)
        u = np.clip(u + step * (d * dx - b * dy) / safe, -.55, 1.55)
        v = np.clip(v + step * (a * dy - c * dx) / safe, -.55, 1.55)
        return u, v

    for relief in schedule:
        u, v = advance(xx, yy, u, v, relief, .58 if robust and relief > 0 else 1.)
    if robust:
        # Near intersecting hinges a Newton step can bounce between panels.
        # Include both sides of the paper boundary so a failed iteration
        # cannot turn a background pixel into a patch of printed paper.
        x, y = surface.project(u, v)
        retry = (np.hypot(x - xx, y - yy) > .23) & (u > -.15) & (u < 1.15) & (v > -.15) & (v < 1.15)
        if retry.any():
            x, y, a, b = xx[retry], yy[retry], u[retry], v[retry]
            for _ in range(48):
                a, b = advance(x, y, a, b, 1., .25)
            u[retry], v[retry] = a, b
    return u, v


def render(seed, split, index, config, grid_shape=(89, 61), *, long_edge=None, with_forward=False):
    """Return labels in original photo coordinates, with UV endpoints included."""
    generation_seed = np.random.SeedSequence([seed, SPLITS.index(split), index])
    rng = np.random.default_rng(generation_seed)
    format_name = rng.choice(config["formats"])
    aspect = FORMATS[format_name]
    family, layout, material, camera = (rng.choice(config[key])
                                         for key in ("folds", "layouts", "backgrounds", "cameras"))
    strength = float(rng.uniform(*config["fold_strength"]))
    long_edge = long_edge or int(rng.integers(config["long_edge"][0], config["long_edge"][1] + 1))
    frame_ratio = rng.uniform(.57, 1.05) if aspect < .85 else rng.uniform(.82, 1.78)
    w, h = round(long_edge * min(1, frame_ratio)), round(long_edge * min(1, 1 / frame_ratio))
    reference = print_page(rng, aspect, layout, max(500, round(long_edge * 1.08)))
    oblique = family == OBLIQUE_ACCORDION
    hinges = hinge_layout(rng, RIGID_ACCORDION if oblique else family, strength)
    if oblique:
        orientation_rng = np.random.default_rng(generation_seed.spawn(1)[0])
        angle = orientation_rng.uniform(.12, 1.44) * orientation_rng.choice([-1, 1])
        a, b = cos(angle), sin(angle)
        hinges = [(a, b, offset * (abs(a) + abs(b)), turn) for _, _, offset, turn in hinges]
    yaw, pitch = rng.uniform(-.64, .64, 2)
    roll = rng.uniform(-.38, .38)
    if rng.random() < .14:
        roll += rng.uniform(-.65, .65)
    distance = rng.uniform(1.15, 2.6) if camera == "wide" else rng.uniform(1.8, 4.2)
    radial = rng.uniform(-.72, .29) if camera == "wide" else rng.uniform(-.17, .12)
    rigid_accordion = family in (RIGID_ACCORDION, OBLIQUE_ACCORDION)
    curl = 0 if family == "flat" or rigid_accordion else rng.uniform(.024, .093) * strength
    twist = 0 if family == "flat" or rigid_accordion else rng.uniform(-.21, .21) * strength
    surface = Surface(aspect, hinges, curl, twist, rng.uniform(-2, 2),
                      rotation(yaw, pitch, roll), distance, radial, rigid_accordion=rigid_accordion)

    # Keep the sheet fully visible with a single-valued image projection.
    # This still allows steep folds, but excludes overlapping paper panels.
    axis = np.linspace(0, 1, 75, dtype=np.float32)
    gu, gv = np.meshgrid(axis, axis)
    for camera_backoff in (1, 1.35, 1.8):
        surface.distance = distance * camera_backoff
        surface.hinges, surface.curl, surface.twist = hinges, curl, twist
        for _ in range(12):
            bx, by, (a, b, c, d) = surface.project(gu, gv, derivatives=True)
            if np.min(a * d - b * c) * surface.distance**2 / aspect > .18:
                break
            surface.hinges = [(a, b, offset, .78 * slope) for a, b, offset, slope in surface.hinges]
            surface.curl *= .78
            surface.twist *= .78
        else:
            continue
        break
    else:
        raise ValueError("Could not project a visible sheet")
    left, right, top, bottom = map(float, [bx.min(), bx.max(), by.min(), by.max()])
    surface.scale = min(w / (right - left), h / (bottom - top)) * rng.uniform(.65, .96)
    dx, dy = (w - surface.scale * (right - left)) / 2, (h - surface.scale * (bottom - top)) / 2
    surface.cx = (w - 1) / 2 - .5 * surface.scale * (right + left) + dx * rng.uniform(-.67, .67)
    surface.cy = (h - 1) / 2 - .5 * surface.scale * (bottom + top) + dy * rng.uniform(-.67, .67)
    x0 = max(0, int(np.floor(left * surface.scale + surface.cx)) - 4)
    x1 = min(w, int(np.ceil(right * surface.scale + surface.cx)) + 5)
    y0 = max(0, int(np.floor(top * surface.scale + surface.cy)) - 4)
    y1 = min(h, int(np.ceil(bottom * surface.scale + surface.cy)) + 5)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    for robust in (False, True):
        u, v = inverse(surface, xx, yy, robust=robust)
        valid = (u >= 0) & (v >= 0) & (u <= 1) & (v <= 1)
        inverse_x, inverse_y = surface.project(u[valid], v[valid])
        residual = np.hypot(inverse_x - xx[valid], inverse_y - yy[valid])
        if residual.size and residual.max() <= .23:
            break
    else:
        raise ValueError(f"Inverse projection did not converge for {sample_id(seed, split, index)}")

    mask = np.zeros((h, w), np.uint8)
    mask[y0:y1, x0:x1] = valid
    scene = background(rng, w, h, material, config["clutter"])
    blur = max(1.4, long_edge * rng.uniform(.0025, .012))
    shadow = cv.GaussianBlur(mask.astype(np.float32), (0, 0), blur)
    shadow = cv.warpAffine(shadow, np.float32([[1, 0, rng.uniform(-1, 1) * blur],
                                              [0, 1, rng.uniform(.3, 1.8) * blur]]), (w, h))
    scene = scene * (1 - shadow[..., None] * rng.uniform(.22, .58))

    tex = cv.remap(reference, u * (reference.shape[1] - 1), v * (reference.shape[0] - 1),
                   cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    light_x, light_y = rng.uniform(-.85, .85, 2)
    if oblique:
        _, _, _, (nx, ny, nz) = surface.oblique_profile(u, v, 1.)
        directional = nz + light_x * nx + light_y * ny
    elif rigid_accordion:
        _, _, yv, zv = surface.accordion_profile(v, 1.0)
        directional = yv - light_y * zv
    else:
        _, zu, zv = surface.height(u, v, 1.0)
        directional = (1 - light_x * zu / aspect - light_y * zv) / np.sqrt(1 + (zu / aspect)**2 + zv**2)
    lighting = .56 + rng.uniform(.22, .50) * np.maximum(.05, directional)
    lighting += rng.uniform(-.13, .13) * (u - .5) + rng.uniform(-.15, .12) * (v - .5)
    if rng.random() < .45:
        edge = u * rng.uniform(-.7, .7) + v - rng.uniform(.15, .95)
        lighting -= rng.uniform(.07, .27) * (.5 + .5 * np.tanh(edge * rng.uniform(5, 65)))
    for a, b, offset, _ in surface.hinges:
        delta = a * (u - .5) + b * (v - .5) - offset
        lighting -= rng.uniform(0, .07) * np.exp(-.5 * (delta / rng.uniform(.0015, .007))**2)

    region = scene[y0:y1, x0:x1]
    region[valid] = (tex * lighting[..., None])[valid]
    y, x = np.indices((h, w), dtype=np.float32)
    vignette = 1 - rng.uniform(.025, .32) * ((x / w - .5)**2 + (y / h - .5)**2)
    noise = rng.uniform(.6, 2.6) if camera != "low-light" else rng.uniform(3.2, 7.5)
    exposure = rng.uniform(.9, 1.32) if camera != "low-light" else rng.uniform(.64, .91)
    gain = np.float32(rng.uniform(.91, 1.08, 3))
    scene = scene * (exposure * vignette[..., None]) * gain
    scene += rng.standard_normal(scene.shape, dtype=np.float32) * noise
    image = np.uint8(np.clip(scene, 0, 255))
    sigma = rng.uniform(.28, .80) if camera == "clean" else rng.uniform(.40, 1.25)
    image = cv.GaussianBlur(image, (0, 0), sigma)
    motion_px = 0
    if camera != "clean" and rng.random() < .22:
        motion_px = int(rng.choice([3, 5, 7]))
        kernel = np.zeros((motion_px, motion_px), np.float32)
        cv.line(kernel, (0, int(rng.integers(0, motion_px))),
                (motion_px - 1, int(rng.integers(0, motion_px))), 1, 1)
        image = cv.filter2D(image, -1, kernel / kernel.sum())
    quality = None
    if camera != "clean" or rng.random() < .42:
        quality = int(rng.integers(52, 97))
        ok, data = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise OSError("Could not encode simulated camera JPEG")
        image = cv.imdecode(data, cv.IMREAD_COLOR)

    gu, gv = np.meshgrid(*(np.linspace(0, 1, n, dtype=np.float32) for n in grid_shape[::-1]))
    grid = np.stack(surface.project(gu, gv), axis=-1)
    metadata = {
        "generator_version": VERSION, "id": sample_id(seed, split, index), "seed": seed,
        "split": split, "index": index, "paper_format": format_name, "layout": layout,
        "fold_family": family, "requested_fold_strength": strength, "hinges": surface.hinges,
        "curl": surface.curl, "twist": surface.twist, "background": material,
        "photo_hw": [h, w], "reference_hw": list(reference.shape[:2]),
        "grid_hw": list(grid_shape), "camera": camera, "camera_angles_rad": [yaw, pitch, roll],
        "camera_distance": surface.distance, "radial_distortion": radial, "exposure": exposure,
        "noise_std": noise, "blur_sigma": sigma, "motion_blur_px": motion_px, "jpeg_quality": quality,
    }
    if rigid_accordion:
        metadata["camera_intrinsics"] = {"focal_px": surface.scale, "center_xy": [surface.cx, surface.cy]}
    forward = None
    if with_forward:
        forward = np.full((h, w, 2), np.nan, dtype=np.float32)
        region = forward[y0:y1, x0:x1]
        region[valid, 0] = u[valid]
        region[valid, 1] = v[valid]
    return Document(image, reference, mask, grid, surface.fold_lines(), metadata, forward)


def write_sample(directory, sample):
    directory.mkdir()
    for name, image in (("photo", sample.photo), ("reference", sample.reference), ("paper", sample.paper * 255)):
        if not cv.imwrite(str(directory / f"{name}.png"), image, [cv.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"Could not write {directory / name}.png")
    np.save(directory / "backward.npy", sample.backward, allow_pickle=False)
    if sample.forward is not None:
        np.save(directory / "forward.npy", sample.forward, allow_pickle=False)
    (directory / "folds.json").write_text(json.dumps(sample.folds, separators=(",", ":")) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seed", type=int, default=202311)
    parser.add_argument("--train", type=int, default=64)
    parser.add_argument("--validation", type=int, default=12)
    parser.add_argument("--test", type=int, default=12)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--forward-map", action="store_true", help="Save per-photo-pixel flat coordinates")
    args = parser.parse_args()
    counts = [getattr(args, split) for split in SPLITS]
    if min(args.seed, *counts) < 0 or not sum(counts) or args.jobs < 1:
        parser.error("Use nonnegative sample counts and seed, at least one sample, and positive jobs")
    cv.setNumThreads(1)
    config = configuration(args.config)
    args.output.mkdir(parents=True, exist_ok=False)
    for split in SPLITS:
        (args.output / split).mkdir()

    def generate(key):
        split, index = key
        sample = render(args.seed, split, index, config, with_forward=args.forward_map)
        write_sample(args.output / split / f"{index:06d}", sample)
        return sample.metadata

    keys = [(split, index) for split, count in zip(SPLITS, counts) for index in range(count)]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        samples = list(pool.map(generate, keys))
    manifest = {
        "generator_version": VERSION,
        "numpy_version": np.__version__,
        "opencv_version": cv.__version__,
        "configuration": config,
        "samples": samples,
    }
    if args.forward_map:
        manifest["forward_map"] = True
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(samples)} documents in {args.output}")


if __name__ == "__main__":
    main()
