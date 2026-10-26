"""Source-pixel restoration for a referenced, printed UV material lattice."""

import time

import numpy as np

from oneshotscan.geometry.interpolation import fit_observation
from oneshotscan.geometry.grid import GridSpec, Observation
from oneshotscan.markers.marker_graph import MarkerGraphResult
from oneshotscan.pipeline.restoration import Restoration, restore_material
from oneshotscan.geometry.resample import as_float_image, resample


def restore_uv_material(
    source_rgb: np.ndarray,
    graph: MarkerGraphResult,
    selected_rows: np.ndarray,
    selected_columns: np.ndarray,
    output_hw: tuple[int, int],
    *,
    marker_hw: tuple[int, int],
    marker_image: np.ndarray | None = None,
    extent: str = "page",
    smoothing: float = 0.02,
    minimum_observed_fraction: float = 0.9,
    filter_name: str = "bilinear",
) -> Restoration:
    """Restore the complete observed page, or an explicitly requested legacy patch.

    UV and clean RGB must share a fixed camera and an unchanged page pose.
    This profile does not establish registration or reconstruct hidden texture.
    An absolute reference does not establish correctness of every local edge.
    """
    started = time.perf_counter()

    if extent not in {"page", "interior"}:
        raise ValueError("Extent must be page or interior")

    source = as_float_image(source_rgb)
    rows = np.asarray(selected_rows)
    columns = np.asarray(selected_columns)

    if (
        source.shape[:2] != tuple(marker_hw)
        or source.ndim != 3
        or source.shape[-1] != 3
    ):
        raise ValueError("Marker and clean RGB planes need registered dimensions")

    if (
        rows.ndim != 1
        or columns.ndim != 1
        or min(len(rows), len(columns)) < 2
        or not np.issubdtype(rows.dtype, np.integer)
        or not np.issubdtype(columns.dtype, np.integer)
        or np.any(np.diff(rows) <= 0)
        or np.any(np.diff(columns) <= 0)
        or rows[0] < 0
        or columns[0] < 0
        or graph.dense_xy.ndim != 3
        or graph.dense_xy.shape[-1] != 2
        or rows[-1] >= graph.dense_xy.shape[0]
        or columns[-1] >= graph.dense_xy.shape[1]
        or graph.dense_confidence.shape != graph.dense_xy.shape[:2]
        or graph.dense_reference_verified.shape != graph.dense_xy.shape[:2]
        or not 0.0 < minimum_observed_fraction <= 1.0
    ):
        raise ValueError("Invalid interior patch or observation coverage policy")

    region = np.s_[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
    xy = graph.dense_xy[region].reshape(-1, 2)
    confidence = np.where(
        graph.dense_reference_verified[region], graph.dense_confidence[region], 0.0
    ).reshape(-1)
    measured = np.isfinite(xy).all(axis=-1) & (confidence >= 0.05)
    observed_fraction = float(measured.mean())

    if observed_fraction < minimum_observed_fraction:
        raise ValueError(
            "Insufficient independently referenced interior markers: "
            f"{observed_fraction:.3f} < {minimum_observed_fraction:.3f}"
        )

    spec = GridSpec(rows[-1] - rows[0] + 1, columns[-1] - columns[0] + 1)
    observation = Observation(spec, xy, confidence, index_verified=True)

    if extent == "interior":
        restored = restore_material(
            source,
            observation,
            output_hw,
            method="bilinear",
            smoothing=smoothing,
            min_confidence=0.05,
            filter_name=filter_name,
        )
    else:
        from oneshotscan.markers.page_extent import full_page_backward_map

        if marker_image is None or marker_image.shape != source.shape:
            raise ValueError("Full-page extent requires registered marker RGB pixels")

        if (
            rows[0] < 1
            or columns[0] < 1
            or rows[-1] >= graph.dense_xy.shape[0] - 1
            or columns[-1] >= graph.dense_xy.shape[1] - 1
        ):
            raise ValueError(
                "A full-page collar needs a strictly interior fitted patch"
            )

        fitted = fit_observation(observation, smoothing=smoothing, min_confidence=0.05)
        backward, fitted_xy = full_page_backward_map(
            marker_image,
            graph,
            region,
            fitted.values,
            output_hw,
            smoothing=smoothing,
        )
        fitted_at = time.perf_counter()
        result = resample(source, backward, filter_name=filter_name)
        completed = time.perf_counter()
        restored = Restoration(
            result,
            backward,
            fitted_xy,
            {
                "mode": "material",
                "geometry": "boundary_aware_full_page_backward_map",
                "metric_3d_reconstruction": False,
                "index_reference_verified": True,
                "observed_nodes": int((~fitted.imputed).sum()),
                "imputed_nodes": int(fitted.imputed.sum()),
                "fit_and_map_ms": 1000 * (fitted_at - started),
                "resample_ms": 1000 * (completed - fitted_at),
                "total_geometry_and_resample_ms": 1000 * (completed - started),
                "resampling": result.diagnostics,
                "occluded_texture_recovery": False,
                **backward.diagnostics,
            },
        )

    diagnostics = {
        **restored.diagnostics,
        "profile": "printed-uv-material-lattice",
        "extent": extent,
        "coverage": (
            "complete observed paper silhouette"
            if extent == "page"
            else "interior marker rectangle; not full paper extent"
        ),
        "reference_source": graph.diagnostics.get(
            "reference_source", "orientation plus observed contour/count proof"
        ),
        "reference_proves_local_edges": False,
        "reference_constraint_repair": graph.diagnostics.get(
            "reference_constraint_repair",
            {"enabled": None, "repaired_components": None},
        ),
        "direction_mode": graph.diagnostics.get("direction_mode", "neural"),
        "input_framing": graph.diagnostics.get("input_framing"),
        "macro_direction_profile": graph.diagnostics.get("macro_direction_profile"),
        "observed_fraction": observed_fraction,
        "minimum_observed_fraction": minimum_observed_fraction,
        "registration": "required externally; dimensions checked, pose not estimated",
        "source_pixel_policy": "geometric resampling; no marker inpainting or generation",
    }
    return Restoration(
        restored.result, restored.backward, restored.fitted_xy, diagnostics
    )
