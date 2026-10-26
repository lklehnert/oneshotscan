"""Annotation-only fold and page-margin diagnostics after RGB inference."""

import numpy as np

from oneshotscan.evaluation.photo_geometry import (
    METRIC_HW,
    distribution,
    sample_grid,
    unit_lattice,
)
from oneshotscan.roi.folds import surface_fold_angles


FOLD_TURN_DEGREES = 10.0
PAGE_MARGIN_FRACTION = 0.05


def mapping_region_masks(annotation_xy, xyz):
    """Use the unchanged material scoring lattice and its canonical origin."""
    corners = annotation_xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    origin = int(np.argmin(corners.sum(axis=-1)))
    material = unit_lattice(METRIC_HW).reshape(-1, 2)
    angles = surface_fold_angles(np.rot90(xyz, origin))
    turns = sample_grid(angles[..., None], material)[:, 0]
    folded = turns >= np.deg2rad(FOLD_TURN_DEGREES)
    distance_to_edge = np.minimum(material, 1 - material).min(axis=-1)
    margin = distance_to_edge <= PAGE_MARGIN_FRACTION

    return {
        "fold_normal_turn_ge10deg": folded,
        "nonfold": ~folded,
        "page_margin_5percent": margin,
        "interior": ~margin,
    }


def regional_mapping_errors(annotation_xy, xyz, errors):
    """Stratify existing errors, including the existing rejection penalties.

    The geometry and region labels never enter scanner inference. Auxiliary
    regions do not remove observations or change the primary metric's units.
    """
    source = np.asarray(errors["dense_source"], dtype=float)
    normalized = np.asarray(errors["dense_normalized"], dtype=float)
    expected_shape = (int(np.prod(METRIC_HW)),)

    if (
        source.shape != expected_shape
        or normalized.shape != expected_shape
        or not np.isfinite(source).all()
        or not np.isfinite(normalized).all()
    ):
        raise ValueError("Regional scoring needs finite fixed-lattice errors")

    records = {}
    pooled = {}

    for name, selected in mapping_region_masks(annotation_xy, xyz).items():
        regional_source = source[selected]
        regional_normalized = normalized[selected]
        records[name] = {
            "points": int(selected.sum()),
            "source_px": distribution(regional_source),
            "320eq_px": distribution(regional_normalized),
        }
        pooled[name] = {
            "source_px": regional_source,
            "320eq_px": regional_normalized,
        }

    return records, pooled


def add_mapping_regions(record, pooled, annotation_xy, xyz, errors):
    """Append every region's already-scored observations without filtering failures."""
    measured, values = regional_mapping_errors(annotation_xy, xyz, errors)
    record["map_error_regions"] = measured

    for name, region in values.items():
        destination = pooled.setdefault(name, {"source_px": [], "320eq_px": []})

        for units, samples in region.items():
            destination[units].extend(samples.tolist())


def summarize_mapping_regions(records, pooled):
    """Keep rejected captures in each region's source/normalized distributions."""
    summary = {
        "scoring_grid_hw": list(METRIC_HW),
        "annotation_role": "post-inference region labels only",
        "aggregation": "pooled material-lattice points, including rejection penalties",
        "fold_threshold_normal_turn_degrees": FOLD_TURN_DEGREES,
        "page_margin_fraction_per_edge": PAGE_MARGIN_FRACTION,
        "regions": {},
    }

    for name, values in pooled.items():
        contributors = [
            record
            for record in records
            if record["map_error_regions"][name]["points"] > 0
        ]
        summary["regions"][name] = {
            "captures_with_region": len(contributors),
            "rejected_captures_with_region": sum(
                record["status"] != "ok" for record in contributors
            ),
            "points": len(values["source_px"]),
            "source_px": distribution(values["source_px"]),
            "320eq_px": distribution(values["320eq_px"]),
        }

    return summary
