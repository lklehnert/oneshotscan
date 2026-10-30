"""An analytic ambiguity test for the newly proposed shadow-only geometry cue."""

import argparse
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
import torch

from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import file_hash
from oneshotscan.evaluation.photo_geometry import distribution
from oneshotscan.geometry.shadow_optics import pinhole_project, point_light_shadows


SOURCE_HW = (1080, 1920)
SCORE_HW = (177, 121)


def _camera(scale):
    focal = 2400.0 * scale
    intrinsics = torch.tensor(
        [[focal, 0, 959.5], [0, focal, 539.5], [0, 0, 1]], dtype=torch.float64
    )
    rotation = torch.diag(torch.tensor([1.0, -1.0, -1.0], dtype=torch.float64))
    translation = torch.tensor([0, 0, 6.0 * scale], dtype=torch.float64)
    return intrinsics, rotation, translation


def _ribbon(x, y, scale):
    x, y = np.broadcast_arrays(x, y)
    height = scale * (0.4 + 0.5 * x**2)
    return np.stack((x, y, height), axis=-1)


def ambiguity_witness(*, height_scale=2.0, integration_points=32769):
    """Exhibit identical projected geometry/shadows with different flat coordinates.

    This uses analytic developable ribbons and different unknown cameras/lights.
    It does not assert equality of page shading, printed appearance or the full
    RGB photograph. It tests shadow constraints alone, not the whole scanner.
    """
    if (
        not np.isfinite(height_scale)
        or height_scale <= 0
        or abs(height_scale - 1) < 1e-8
        or not isinstance(integration_points, int)
        or integration_points < 129
    ):
        raise ValueError(
            "Ambiguity screening requires distinct positive scale and a fine grid"
        )

    x_grid = np.linspace(-1, 1, integration_points)
    material_u = np.linspace(0, 1, SCORE_HW[1])
    material_y = np.linspace(-0.65, 0.65, SCORE_HW[0])
    geometry_x, geometry_y = np.meshgrid(
        np.linspace(-1, 1, 61), np.linspace(-0.65, 0.65, 89)
    )
    plane = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float64)
    arrays = {}
    variants = []

    for index, scale in enumerate((1.0, height_scale)):
        camera = _camera(scale)
        light = torch.tensor([3.0, -2.0, 8.0 * scale], dtype=torch.float64)
        geometry = torch.from_numpy(
            _ribbon(geometry_x, geometry_y, scale).reshape(-1, 3)
        )
        shadows, shadow_valid = point_light_shadows(geometry, light, plane)
        projected, page_valid = pinhole_project(geometry, *camera)
        projected_shadows, ground_valid = pinhole_project(shadows, *camera)

        if not bool((shadow_valid & page_valid & ground_valid).all()):
            raise ValueError("The analytic witness unexpectedly lost geometric support")

        arc_length = cumulative_trapezoid(
            np.sqrt(1 + (scale * x_grid) ** 2), x_grid, initial=0
        )
        normalized_arc = arc_length / arc_length[-1]
        flat_x = np.interp(material_u, normalized_arc, x_grid)
        rectification_x, rectification_y = np.meshgrid(flat_x, material_y)
        material_surface = torch.from_numpy(
            _ribbon(rectification_x, rectification_y, scale).reshape(-1, 3)
        )
        rectification, rectification_valid = pinhole_project(material_surface, *camera)

        if not bool(rectification_valid.all()):
            raise ValueError("Analytic material-coordinate projection lost support")

        arrays[f"page_projection_{index}"] = projected.numpy()
        arrays[f"shadow_projection_{index}"] = projected_shadows.numpy()
        arrays[f"correct_rectification_{index}"] = rectification.numpy().reshape(
            *SCORE_HW, 2
        )
        arrays[f"geometry_xyz_{index}"] = geometry.numpy()
        arrays[f"shadow_xyz_{index}"] = shadows.numpy()
        arrays[f"intrinsics_{index}"] = camera[0].numpy()
        variants.append(
            {
                "height_scale": float(scale),
                "camera_focal_pixels": float(camera[0][0, 0]),
                "camera_height_world_units": 6 * float(scale),
                "point_light_xyz": light.tolist(),
                "paper_width_world_units": float(arc_length[-1]),
                "paper_height_world_units": 1.3,
                "paper_aspect_width_over_height": float(arc_length[-1] / 1.3),
            }
        )

    projection_delta = np.linalg.norm(
        arrays["page_projection_1"] - arrays["page_projection_0"], axis=-1
    )
    shadow_delta = np.linalg.norm(
        arrays["shadow_projection_1"] - arrays["shadow_projection_0"], axis=-1
    )
    rectification_delta = np.linalg.norm(
        arrays["correct_rectification_1"] - arrays["correct_rectification_0"], axis=-1
    )
    arrays["rectification_difference_source_px"] = rectification_delta
    inside = []

    for index in range(2):
        xy = arrays[f"correct_rectification_{index}"]
        inside.append(bool(((xy >= 0) & (xy <= np.array(SOURCE_HW[::-1]) - 1)).all()))

    report = {
        "experiment": "analytic pinhole/cast-shadow ambiguity for developable pages",
        "qualifying_scanner_result": False,
        "benchmark_captures_evaluated": 0,
        "synthetic_source_hw": list(SOURCE_HW),
        "material_scoring_lattice_hw": list(SCORE_HW),
        "integration_points": integration_points,
        "variants": variants,
        "page_projection_difference_source_px": distribution(projection_delta),
        "cast_shadow_projection_difference_source_px": distribution(shadow_delta),
        "correct_rectification_difference_source_px": distribution(
            rectification_delta.ravel()
        ),
        "all_rectification_points_inside_synthetic_source": all(inside),
        "preserved_observations": [
            "all projected surface points at the same world x/y locations",
            "complete projected page boundary",
            "all corresponding ground-plane shadow projections",
        ],
        "not_asserted_equal": [
            "page shading",
            "printed appearance",
            "complete RGB image",
        ],
        "transformation": {
            "surface": "(x,y,z) -> (x,y,scale*z)",
            "light": "(light_x,light_y,light_z) -> (light_x,light_y,scale*light_z)",
            "camera": "camera height and focal length both multiplied by scale",
        },
        "consequence": (
            "Shadow and boundary constraints alone do not select one intrinsic "
            "page mapping in this family."
        ),
    }
    return report, arrays


def save_witness(output, *, height_scale=2.0, integration_points=32769):
    output = Path(output)

    if output.exists():
        raise FileExistsError(
            "The optical ambiguity experiment requires a fresh output"
        )

    report, arrays = ambiguity_witness(
        height_scale=height_scale, integration_points=integration_points
    )
    output.mkdir(parents=True)
    np.savez_compressed(output / "witness.npz", **arrays)
    report["witness_sha256"] = file_hash(output / "witness.npz")
    report["source_sha256"] = {
        "shadow_ambiguity.py": file_hash(__file__),
        "shadow_optics.py": file_hash(
            Path(__file__).resolve().parents[1] / "geometry/shadow_optics.py"
        ),
    }
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--height-scale", type=float, default=2)
    parser.add_argument("--integration-points", type=int, default=32769)
    args = parser.parse_args()
    report = save_witness(**vars(args))
    print("REPORT", args.output / "report.json")
    print("SHADOW_RESIDUAL", report["cast_shadow_projection_difference_source_px"])
    print(
        "RECTIFICATION_DIFFERENCE", report["correct_rectification_difference_source_px"]
    )


if __name__ == "__main__":
    main()
