"""Post-inference material-line diagnostics for ordinary-photo rectification."""

import numpy as np

from oneshotscan.evaluation.inverse_map import inverse_points
from oneshotscan.geometry.resample import bilinear_samples


def material_line_metrics(backward, reference_xy):
    """Invert annotated material lines through the predicted source map.

    Metrics use a fixed 1000-pixel long-edge frame so output density does not
    change their scale. Axis deviation includes tilt; detrended RMS measures
    residual curvature after fitting a straight line to each recovered trace.
    Missing points and unusable lines remain explicit in the report.
    """
    reference = np.asarray(reference_xy, dtype=float)

    if (
        reference.ndim != 3
        or reference.shape[-1] != 2
        or min(reference.shape[:2]) < 2
        or not np.isfinite(reference).all()
    ):
        raise ValueError("Line scoring requires a finite annotated material grid")

    along, across = np.meshgrid(np.linspace(0.05, 0.95, 65), np.linspace(0.1, 0.9, 9))
    scale = np.asarray(backward.valid.shape[::-1], dtype=float) - 1
    normalization = 1000 / max(scale)
    report = {
        "protocol": "annotated coordinate lines inverted through the predicted map",
        "official_uvdoc_raster_line_metric": False,
        "normalization": "output coordinates scaled to a 1000-pixel long edge",
        "line_count_per_direction": 9,
        "points_per_line": 65,
        "minimum_usable_line_coverage": 0.9,
    }

    for direction in ("horizontal", "vertical"):
        uv = np.stack((along, across), axis=-1)

        if direction == "vertical":
            uv = uv[..., ::-1]

        uv = uv.reshape(-1, 2)
        source, _ = bilinear_samples(
            reference, uv * (np.array(reference.shape[1::-1]) - 1)
        )
        recovered, converged = inverse_points(backward, source, uv * scale)
        recovered = recovered.reshape(9, 65, 2) * normalization
        converged = converged.reshape(9, 65)
        perpendicular = 1 if direction == "horizontal" else 0
        deviations = []
        curvatures = []

        for points, present in zip(recovered, converged, strict=True):
            if present.mean() < 0.9:
                continue

            points = points[present]
            parallel = points[:, 1 - perpendicular]
            transverse = points[:, perpendicular]
            design = np.column_stack((parallel - parallel.mean(), np.ones(len(points))))
            coefficients = np.linalg.lstsq(design, transverse, rcond=None)[0]
            residual = transverse - design @ coefficients
            deviations.append(float(np.std(transverse)))
            curvatures.append(float(np.sqrt(np.mean(residual**2))))

        report[direction] = {
            "point_coverage": float(converged.mean()),
            "usable_lines": len(deviations),
            "axis_std_mean": float(np.mean(deviations)) if deviations else None,
            "detrended_rms_mean": float(np.mean(curvatures)) if curvatures else None,
            "detrended_rms_p95": (
                float(np.quantile(curvatures, 0.95)) if curvatures else None
            ),
        }

    return report


def summarize_material_lines(records):
    """Report capture-weighted line errors separately from scan failures."""
    measured = [
        record["material_lines"] for record in records if "material_lines" in record
    ]
    report = {
        "captures": len(records),
        "captures_with_line_scores": len(measured),
        "rejected_captures": sum(record["status"] != "ok" for record in records),
        "normalization": "1000-pixel output long edge",
        "aggregation": "equal capture weights, conditional on usable lines",
    }

    for direction in ("horizontal", "vertical"):
        entries = [record[direction] for record in measured]
        values = [
            entry["detrended_rms_mean"] for entry in entries if entry["usable_lines"]
        ]
        report[direction] = {
            "captures_with_usable_lines": len(values),
            "mean_point_coverage": (
                float(np.mean([entry["point_coverage"] for entry in entries]))
                if entries
                else None
            ),
            "curvature_rms_median": float(np.median(values)) if values else None,
            "curvature_rms_p95": float(np.quantile(values, 0.95)) if values else None,
        }

    return report
