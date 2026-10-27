"""Compare realized query density with the foreground sampling distribution."""

import math

import numpy as np


def sampling_region_metrics(
    heatmap, mask, region, image_queries, *, uniform_fraction=0.25
):
    """Score an independently labeled region after sampling has completed."""
    heatmap = np.asarray(heatmap, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    region = np.asarray(region, dtype=bool)
    queries = np.asarray(image_queries, dtype=np.float64)

    if (
        heatmap.ndim != 2
        or min(heatmap.shape) < 2
        or mask.shape != heatmap.shape
        or region.shape != mask.shape
        or not mask.any()
        or not np.isfinite(heatmap).all()
        or (heatmap[~mask] != 0).any()
        or (heatmap[mask] <= 0).any()
        or queries.ndim != 2
        or queries.shape[1] != 2
        or len(queries) < 1
        or not np.isfinite(queries).all()
        or ((queries < 0) | (queries > 1)).any()
        or not math.isfinite(uniform_fraction)
        or not 0.05 <= uniform_fraction <= 1
    ):
        raise ValueError("Sampling metrics require valid foreground scores and queries")

    uniform = mask.astype(np.float64) / mask.sum()
    importance = heatmap / heatmap.sum()
    probability = uniform_fraction * uniform + (1 - uniform_fraction) * importance
    selected_region = region & mask
    area_fraction = float(uniform[selected_region].sum())
    expected_fraction = float(np.clip(probability[selected_region].sum(), 0, 1))
    pixel_xy = np.rint(queries * (np.asarray(mask.shape[::-1]) - 1)).astype(int)
    selected = selected_region[pixel_xy[:, 1], pixel_xy[:, 0]]
    query_count = len(queries)
    observed_count = int(selected.sum())
    observed_fraction = observed_count / query_count
    outside = ~mask[pixel_xy[:, 1], pixel_xy[:, 0]]

    return {
        "queries": query_count,
        "queries_outside_foreground": int(outside.sum()),
        "foreground_area_fraction": area_fraction,
        "expected_sampling_fraction": expected_fraction,
        "observed_sampling_fraction": observed_fraction,
        "expected_query_count": query_count * expected_fraction,
        "observed_query_count": observed_count,
        "binomial_count_standard_deviation": math.sqrt(
            query_count * expected_fraction * (1 - expected_fraction)
        ),
        "expected_enrichment_over_uniform": (
            expected_fraction / area_fraction if area_fraction > 0 else None
        ),
        "observed_enrichment_over_uniform": (
            observed_fraction / area_fraction if area_fraction > 0 else None
        ),
        "region_scope": "intersection with the predicted foreground",
        "query_scope": "interior probability-mixture draws; excludes contour anchors",
    }
