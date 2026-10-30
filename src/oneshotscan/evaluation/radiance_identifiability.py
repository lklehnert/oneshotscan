"""Synthetic observability test for diffuse interreflection inverse graphics."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
import torch

from oneshotscan.data.io import write_json
from oneshotscan.geometry.radiative_transfer import (
    diffuse_form_factors,
    solve_diffuse_radiosity,
    triangular_facets,
)


SOURCE_HW = (1080, 1920)
MATERIAL_HW = (177, 121)
PROJECTED_X = (260.0, 1660.0)
TRUE_REFLECTANCE = 0.8


def convex_cylinder_facets(height_scale, *, columns=17, rows=9, device="cpu"):
    """Triangulate a convex graph; all above-surface pair segments are visible."""
    if not np.isfinite(height_scale) or not 0.5 <= height_scale <= 2:
        raise ValueError("This diagnostic requires height scale in [0.5, 2]")

    if columns < 3 or rows < 3:
        raise ValueError("The diagnostic mesh requires at least three rows and columns")

    x, y = np.meshgrid(np.linspace(-1, 1, columns), np.linspace(-0.65, 0.65, rows))
    z = 0.4 * height_scale * x**2
    vertices = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    faces = []

    for row in range(rows - 1):
        for column in range(columns - 1):
            first = row * columns + column
            faces.extend(
                (
                    (first, first + 1, first + columns + 1),
                    (first, first + columns + 1, first + columns),
                )
            )

    facets = triangular_facets(
        torch.tensor(vertices, dtype=torch.float64, device=device),
        torch.tensor(faces, dtype=torch.int64, device=device),
    )
    visibility = ~torch.eye(len(facets.centers), dtype=torch.bool, device=device)
    transport = diffuse_form_factors(facets, visibility)
    return facets, transport


def illumination_basis(facets, transport):
    """Use isotropic surroundings and three unoccluded distant lights.

    For the isotropic component, the environment view factor is one minus the
    outgoing surface form-factor sum. The selected light cone clears every
    slope in this diagnostic's declared height-scale interval [0.5, 2].
    """
    angles = np.deg2rad([0.0, -20.0, 20.0])
    directions = torch.tensor(
        np.column_stack((np.sin(angles), np.zeros(3), np.cos(angles))),
        dtype=facets.centers.dtype,
        device=facets.centers.device,
    )
    direct = facets.normals @ directions.T

    if bool((direct <= 0).any()):
        raise ValueError("Declared direct lights do not illuminate every facet")

    environment = 1 - transport.sum(dim=1)

    if bool((environment < 0).any()):
        raise ValueError("Centroid quadrature violates the environment view factor")

    return torch.cat((environment[:, None], direct), dim=1)


def render_basis(transport, incident_basis, reflectance):
    rho = torch.full_like(incident_basis, float(reflectance))
    return solve_diffuse_radiosity(transport, rho, incident_basis)


def profile_lighting(transport, incident_basis, observed, reflectances):
    """Profile shared-light powers and uniform paper reflectance diagnostically."""
    candidates = []

    for reflectance in reflectances:
        basis = (
            render_basis(transport, incident_basis, reflectance).detach().cpu().numpy()
        )
        powers = np.column_stack(
            [
                nnls(basis, observed[:, channel])[0]
                for channel in range(observed.shape[1])
            ]
        )
        predicted = basis @ powers
        residual = predicted - observed
        candidates.append(
            {
                "reflectance": float(reflectance),
                "rmse_linear_radiance": float(np.sqrt(np.mean(residual**2))),
                "maximum_absolute_linear_radiance_error": float(np.abs(residual).max()),
                "light_powers": powers.tolist(),
                "predicted": predicted,
            }
        )

    if not candidates:
        raise ValueError("At least one reflectance candidate is required")

    return min(candidates, key=lambda item: item["rmse_linear_radiance"])


def intrinsic_source_mapping(height_scale, *, integration_points=32769):
    """Map a unit material rectangle through this analytic orthographic camera."""
    x = np.linspace(-1, 1, integration_points)
    speed = np.sqrt(1 + (0.8 * height_scale * x) ** 2)
    interval = np.diff(x) * (speed[1:] + speed[:-1]) / 2
    arc = np.concatenate(([0.0], np.cumsum(interval)))
    u = np.linspace(0, 1, MATERIAL_HW[1])
    material_x = np.interp(u * arc[-1], arc, x)
    source_x = PROJECTED_X[0] + (material_x + 1) / 2 * np.ptp(PROJECTED_X)
    source_y = np.linspace(130, 950, MATERIAL_HW[0])
    column, row = np.meshgrid(source_x, source_y)
    return np.stack((column, row), axis=-1)


def distribution(values):
    values = np.asarray(values)
    return {
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "maximum": float(values.max()),
    }


def screen(output, *, device="cpu", columns=17, rows=9):
    output = Path(output)

    if output.exists():
        raise FileExistsError("Radiometric screening requires a fresh output directory")

    true_facets, true_transport = convex_cylinder_facets(
        1.0, columns=columns, rows=rows, device=device
    )
    powers = torch.tensor(
        [[0.3, 0.3, 0.3], [0.35, 0.4, 0.5], [0.1, 0.08, 0.06], [0.04, 0.06, 0.1]],
        dtype=torch.float64,
        device=device,
    )
    true_basis = illumination_basis(true_facets, true_transport)
    observed = render_basis(true_transport, true_basis, TRUE_REFLECTANCE) @ powers
    observed = observed.detach().cpu().numpy()
    reference_mapping = intrinsic_source_mapping(1.0)
    reflectances = sorted(set([TRUE_REFLECTANCE, *np.linspace(0.3, 0.99, 25).tolist()]))
    records = []
    predictions = {"observed_linear_radiance": observed}

    for height_scale in [0.5, 0.8, 0.95, 0.99, 1.0, 1.01, 1.05, 1.2, 1.5, 2.0]:
        facets, transport = convex_cylinder_facets(
            height_scale, columns=columns, rows=rows, device=device
        )

        if not bool(torch.equal(facets.centers[:, :2], true_facets.centers[:, :2])):
            raise ValueError("Candidate image-space facet locations changed")

        basis = illumination_basis(facets, transport)
        known = profile_lighting(transport, basis, observed, [TRUE_REFLECTANCE])
        profiled = profile_lighting(transport, basis, observed, reflectances)
        mapping = intrinsic_source_mapping(height_scale)
        mapping_delta = np.linalg.norm(mapping - reference_mapping, axis=-1)
        record = {
            "height_scale": height_scale,
            "intrinsic_mapping_difference_synthetic_source_px": distribution(
                mapping_delta
            ),
            "maximum_transport_row_sum": float(transport.sum(dim=1).max()),
        }

        for name, result in (
            ("known_reflectance", known),
            ("profiled_reflectance", profiled),
        ):
            predicted = result.pop("predicted")
            predictions[f"{height_scale}-{name}"] = predicted
            result["maximum_absolute_error_in_linear_8bit_code_units"] = (
                result["maximum_absolute_linear_radiance_error"] * 255
            )
            result["fraction_identical_after_linear_8bit_quantization"] = float(
                (np.rint(predicted * 255) == np.rint(observed * 255)).mean()
            )
            record[name] = result

        records.append(record)

    source = Path(__file__).resolve()
    radiometry = source.parents[1] / "geometry/radiative_transfer.py"
    report = {
        "experiment": "Synthetic diffuse interreflection geometry/light identifiability",
        "benchmark_captures_evaluated": 0,
        "qualifying_scanner_result": False,
        "input_observations": "ideal linear facet radiance with known image locations",
        "synthetic_source_hw": list(SOURCE_HW),
        "material_scoring_lattice_hw": list(MATERIAL_HW),
        "mesh_hw": [rows, columns],
        "facets": len(true_facets.centers),
        "candidate_projected_facet_locations_identical": True,
        "visibility": "analytic convex graph, mutually visible front-facing segments",
        "camera": "analytic orthographic projection, unavailable to proposed scanner inference",
        "nuisance_parameters": "nonnegative light powers per channel; optional uniform reflectance",
        "observation_limits": [
            "No sensor noise, lens effects, ink, colored albedo, or camera response is modeled",
            "Linear eight-bit quantization is a declared diagnostic, not an sRGB camera model",
            "Centroid form factors require a separate mesh-refinement check",
            "This tests radiometric sensitivity, not source-native scanner mapping accuracy",
        ],
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (source, radiometry)
        },
        "records": records,
    }
    output.mkdir(parents=True)
    np.savez_compressed(output / "radiance-candidates.npz", **predictions)
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--columns", type=int, default=17)
    parser.add_argument("--rows", type=int, default=9)
    args = parser.parse_args()
    report = screen(**vars(args))
    print("REPORT", args.output / "report.json")
    print("FACETS", report["facets"])

    for record in report["records"]:
        print(
            "SCALE",
            record["height_scale"],
            "MAPPING_P95",
            record["intrinsic_mapping_difference_synthetic_source_px"]["p95"],
            "PROFILED_RADIANCE_RMSE",
            record["profiled_reflectance"]["rmse_linear_radiance"],
            "MAX_LINEAR_8BIT_ERROR",
            record["profiled_reflectance"][
                "maximum_absolute_error_in_linear_8bit_code_units"
            ],
        )


if __name__ == "__main__":
    main()
