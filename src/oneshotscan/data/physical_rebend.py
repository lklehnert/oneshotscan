"""Training-only, piecewise-developable paper bends from approved source pixels."""

from dataclasses import dataclass

import cv2
import numpy as np

from oneshotscan.aspect.shape import material_dimensions
from oneshotscan.data.counterfactual_rgb import CounterfactualPairs
from oneshotscan.geometry.camera import Camera
from oneshotscan.geometry.render import Mesh, rasterize
from oneshotscan.geometry.resample import bilinear_samples


@dataclass(frozen=True)
class RuledSheet:
    """A polygonal generalized cylinder with an exact intrinsic sheet metric.

    Each strip is planar. Adjacent strip directions differ at parallel creases.
    The representation excludes intersecting creases and hidden page content.
    """

    width: float
    height: float
    angle: float
    positions: np.ndarray
    directions: np.ndarray

    def __post_init__(self):
        positions = np.asarray(self.positions, dtype=float)
        directions = np.asarray(self.directions, dtype=float)

        if (
            not np.isfinite([self.width, self.height]).all()
            or min(self.width, self.height) <= 0
            or positions.ndim != 1
            or len(positions) < 3
            or directions.shape != (len(positions) - 1,)
            or not np.isfinite(positions).all()
            or not np.isfinite(directions).all()
            or not np.isfinite(self.angle)
            or (np.diff(positions) <= 0).any()
            or np.abs(directions).max() > 1.1
        ):
            raise ValueError("Ruled sheets require ordered, bounded bend strips")

        object.__setattr__(self, "positions", positions.copy())
        object.__setattr__(self, "directions", directions.copy())

        corners = self.material_st(np.array([[0, 0], [1, 0], [1, 1], [0, 1]]))

        tolerance = max(self.width, self.height) * 1e-12

        if (
            positions[0] > corners[:, 0].min() + tolerance
            or positions[-1] < corners[:, 0].max() - tolerance
        ):
            raise ValueError("Bend strips must cover the entire material rectangle")

    def material_st(self, uv):
        centered = (np.asarray(uv, dtype=float) - 0.5) * [self.width, self.height]
        cosine, sine = np.cos(self.angle), np.sin(self.angle)

        return centered @ np.array([[cosine, -sine], [sine, cosine]])

    def curve(self):
        lengths = np.diff(self.positions)
        increments = lengths[:, None] * np.stack(
            (np.cos(self.directions), np.sin(self.directions)), axis=-1
        )
        curve = np.vstack((np.zeros(2), np.cumsum(increments, axis=0)))
        center = np.array(
            [np.interp(0, self.positions, curve[:, axis]) for axis in range(2)]
        )

        return curve - center

    def xyz(self, uv):
        st = self.material_st(uv)
        curve = self.curve()
        x = np.interp(st[..., 0], self.positions, curve[:, 0])
        z = np.interp(st[..., 0], self.positions, curve[:, 1])

        return np.stack((x, st[..., 1], z), axis=-1)

    def mesh(self):
        corners = self.material_st(np.array([[0, 0], [1, 0], [1, 1], [0, 1]]))
        t = np.array([corners[:, 1].min(), corners[:, 1].max()])
        s, t = np.meshgrid(self.positions, t, indexing="ij")
        cosine, sine = np.cos(self.angle), np.sin(self.angle)
        centered = np.stack((s, t), axis=-1) @ np.array(
            [[cosine, sine], [-sine, cosine]]
        )
        uv = centered / [self.width, self.height] + 0.5
        curve = self.curve()
        xyz = np.stack(
            (
                np.broadcast_to(curve[:, 0, None], s.shape),
                t,
                np.broadcast_to(curve[:, 1, None], s.shape),
            ),
            axis=-1,
        )
        first = np.arange(len(self.positions) - 1) * 2
        triangles = np.concatenate(
            (
                np.stack((first, first + 2, first + 3), axis=-1),
                np.stack((first, first + 3, first + 1), axis=-1),
            )
        )

        return Mesh(xyz.reshape(-1, 3), uv.reshape(-1, 2), triangles)


def sample_sheet(width, height, rng, *, strips=96):
    """Sample a length-preserving curl with up to three parallel creases."""
    angle = float(rng.uniform(-np.pi, np.pi))
    half_extent = (abs(np.cos(angle)) * width + abs(np.sin(angle)) * height) / 2
    positions = np.linspace(-half_extent, half_extent, strips + 1)
    coordinate = (positions[:-1] + positions[1:]) / (2 * half_extent)
    directions = rng.uniform(-0.6, 0.6) * coordinate

    for _ in range(int(rng.integers(1, 4))):
        center = rng.uniform(-0.75, 0.75)
        softness = rng.uniform(0.025, 0.22)
        directions += rng.uniform(-0.6, 0.6) * np.tanh((coordinate - center) / softness)

    directions -= np.mean(directions)
    directions *= min(1, 0.9 / max(float(np.abs(directions).max()), 1e-9))

    return RuledSheet(width, height, angle, positions, directions)


def flat_sheet(sheet):
    return RuledSheet(
        sheet.width,
        sheet.height,
        sheet.angle,
        sheet.positions,
        np.zeros_like(sheet.directions),
    )


def shared_camera(sheet, edge, native_hw, rng):
    """Frame both arms together, so treatment and control share pose and zoom."""
    rotation, _ = cv2.Rodrigues(rng.uniform(-0.25, 0.25, 3))
    roll, _ = cv2.Rodrigues(np.array([0.0, 0.0, rng.uniform(-np.pi, np.pi)]))
    rotation = roll @ rotation
    distance = 4 * max(sheet.width, sheet.height)
    translation = np.array([0.0, 0.0, distance])
    vertices = np.concatenate((sheet.mesh().xyz, flat_sheet(sheet).mesh().xyz))
    camera_xyz = vertices @ rotation.T + translation
    rays = camera_xyz[:, :2] / camera_xyz[:, 2, None]
    lower, upper = rays.min(axis=0), rays.max(axis=0)
    active_wh = np.asarray(native_hw[::-1], dtype=float)
    active_wh *= edge / active_wh.max()
    fill = float(rng.uniform(0.72, 0.94))
    focal = float(np.min(active_wh * fill / (upper - lower)))
    center = (edge - 1) / 2 - focal * (upper + lower) / 2
    center += rng.uniform(-0.02, 0.02, 2) * active_wh
    intrinsics = np.array([[focal, 0, center[0]], [0, focal, center[1]], [0, 0, 1]])

    return Camera(intrinsics, rotation, translation, (edge, edge))


def projected_sheet_is_regular(sheet, camera):
    mesh = sheet.mesh()
    xy, depth = camera.project(mesh.xyz)
    faces = xy[mesh.triangles]
    first = faces[:, 1] - faces[:, 0]
    second = faces[:, 2] - faces[:, 0]
    determinants = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]

    return bool(
        (depth > 0).all()
        and np.isfinite(xy).all()
        and ((determinants > 1e-6).all() or (determinants < -1e-6).all())
    )


def render_source_sheet(photo, source_xy, sheet, camera, background):
    """Warp source pixels once through the training material chart.

    Bilinear interpolation of the recorded source chart approximates its surface
    between annotation nodes. Existing source lighting remains in the RGB.
    """
    if not projected_sheet_is_regular(sheet, camera):
        raise ValueError("The training sheet projection hides material strips")

    raster = rasterize(sheet.mesh(), camera)
    material = raster.uv
    visible = raster.valid & (material >= 0).all(axis=-1) & (material <= 1).all(axis=-1)

    # The surrounding rectangle only bounds rasterization. Sampling that empty
    # area would dominate CPU cost without contributing a training pixel.
    uv = material[visible]
    chart_coordinates = uv * (np.array(source_xy.shape[1::-1]) - 1)
    source, chart_support = bilinear_samples(source_xy, chart_coordinates)
    colors, source_support = bilinear_samples(photo, source)
    supported_pixels = chart_support & source_support

    if not visible.any() or np.count_nonzero(~supported_pixels) > 4:
        raise ValueError("A training sheet lacks complete source-pixel support")

    supported = visible.copy()
    supported[visible] = supported_pixels
    image = np.broadcast_to(background, (*camera.image_hw, 3)).copy()
    image[supported] = colors[supported_pixels]

    return image.astype(np.float32), supported


def sheet_target(sheet, camera, grid_hw):
    """Project the requested output lattice directly, including crease geometry."""
    corner_uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    corners, _ = camera.project(sheet.xyz(corner_uv))
    origin = int(np.argmin(corners.sum(axis=-1)))
    v, u = np.meshgrid(
        np.linspace(0, 1, grid_hw[0]), np.linspace(0, 1, grid_hw[1]), indexing="ij"
    )
    uv = (
        np.stack((u, v), axis=-1),
        np.stack((1 - v, u), axis=-1),
        np.stack((1 - u, 1 - v), axis=-1),
        np.stack((v, 1 - u), axis=-1),
    )[origin]
    xy, _ = camera.project(sheet.xyz(uv))
    edge = camera.image_hw[0]

    if camera.image_hw != (edge, edge) or (xy < 0).any() or (xy > edge - 1).any():
        raise ValueError("A training camera cropped the page")

    aspect = (
        sheet.width / sheet.height if origin % 2 == 0 else sheet.height / sheet.width
    )
    target = ((xy + 0.5) / edge).transpose(2, 0, 1).astype(np.float32)

    return target, float(np.log(aspect))


class PhysicalBendPairs(CounterfactualPairs):
    """Matched flat/bent re-renders mixed with unchanged natural training views."""

    def __init__(self, *args, geometry_regime, **kwargs):
        super().__init__(*args, **kwargs)

        if geometry_regime not in ("flat-render", "physical-bend"):
            raise ValueError("Unknown physical geometry intervention")

        self.geometry_regime = geometry_regime

    def pair(self, index, step, *, intervene):
        if intervene:
            raise ValueError("Physical bending controls keep the original appearance")

        rng = self.rng(index, step, 211)

        if rng.random() < 0.5:
            record = super().pair(index, step, intervene=False)
            record["geometry_view"] = "natural"
            return record

        sample = self.pages.samples[index]
        entry = self.pages.entries[index]
        natural, _ = self.natural_and_illumination(index, step)

        width, height = material_dimensions(sample["xyz"])
        sheet = sample_sheet(width, height, rng)
        camera = shared_camera(sheet, self.edge, entry["native_rgb_hw"], rng)

        if self.geometry_regime == "flat-render":
            sheet = flat_sheet(sheet)

        border = np.concatenate(
            (natural[0], natural[-1], natural[:, 0], natural[:, -1])
        )
        background = np.median(border, axis=0)
        image, visible = render_source_sheet(
            natural, sample["xy"], sheet, camera, background
        )

        target, log_aspect = sheet_target(sheet, camera, self.grid_hw)

        images = []

        for variant in range(2):
            appearance_rng = self.rng(index, step, 220 + variant)
            gain = float(appearance_rng.uniform(0.75, 1.1))
            images.append(np.clip(image * gain, 0, 1).transpose(2, 0, 1))

        return {
            "rgb": np.stack(images).astype(np.float32),
            "xy_unit": target,
            "log_aspect": log_aspect,
            "id": entry["id"],
            "source_dataset": entry["source_dataset"],
            "geometry_view": self.geometry_regime,
            "rendered_page_pixels": int(visible.sum()),
        }
