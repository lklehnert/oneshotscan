"""Source-pixel restoration for a referenced, printed UV material lattice."""

import numpy as np

from flatscan.grid import GridSpec, Observation
from flatscan.marker_graph import MarkerGraphResult
from flatscan.pipeline import Restoration, restore_material
from flatscan.resample import as_float_image


def restore_uv_material(
    source_rgb: np.ndarray,
    graph: MarkerGraphResult,
    selected_rows: np.ndarray,
    selected_columns: np.ndarray,
    output_hw: tuple[int, int],
    *,
    marker_hw: tuple[int, int],
    smoothing: float = 0.02,
    minimum_observed_fraction: float = 0.9,
    filter_name: str = "bilinear",
) -> Restoration:
    """Restore only the interior patch with independently referenced nodes.

    UV and clean RGB must share a fixed camera and an unchanged page pose.
    This profile does not establish registration or reconstruct hidden texture.
    An absolute reference does not establish correctness of every local edge.
    """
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
    restored = restore_material(
        source,
        observation,
        output_hw,
        method="bilinear",
        smoothing=smoothing,
        min_confidence=0.05,
        filter_name=filter_name,
    )
    diagnostics = {
        **restored.diagnostics,
        "profile": "printed-uv-material-lattice",
        "coverage": "interior marker rectangle; not full paper extent",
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
