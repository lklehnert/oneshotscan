"""Image-space sampling and polygon constraints for intrinsic-distance models."""

from dataclasses import dataclass
from importlib.metadata import version

import cv2
import numpy as np

from oneshotscan.geometry.distance_graph import distance_graph_edges


@dataclass
class ImageDistanceGraph:
    source_xy: np.ndarray
    faces: np.ndarray
    edges: np.ndarray
    boundary_indices: np.ndarray
    diagnostics: dict


def validate_simple_polygon(points):
    points = np.asarray(points, dtype=np.float64)

    if (
        points.ndim != 2
        or points.shape[1] != 2
        or len(points) < 4
        or not np.isfinite(points).all()
    ):
        raise ValueError("A finite polygon with at least four vertices is required")

    scale = float(np.ptp(points, axis=0).max())
    tolerance = max(scale * 1e-9, 1e-12)
    end = np.roll(points, -1, axis=0)
    delta = end - points

    if (np.linalg.norm(delta, axis=-1) <= tolerance).any():
        raise ValueError("A polygon may not repeat adjacent vertices")

    area = float(np.sum(points[:, 0] * end[:, 1] - end[:, 0] * points[:, 1]))

    if abs(area) <= tolerance * scale:
        raise ValueError("A polygon must enclose nonzero area")

    def cross(first, second):
        return first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]

    # Test nonadjacent segments, including collinear contacts and repeated points.
    for first in range(len(points)):
        second = np.arange(first + 2, len(points))

        if first == 0:
            second = second[second != len(points) - 1]

        if not len(second):
            continue

        a, b = points[first], end[first]
        c, d = points[second], end[second]
        boxes_overlap = np.all(
            np.maximum(np.minimum(a, b), np.minimum(c, d))
            <= np.minimum(np.maximum(a, b), np.maximum(c, d)) + tolerance,
            axis=-1,
        )
        first_side = cross(b - a, c - a)
        second_side = cross(b - a, d - a)
        third_side = cross(d - c, a - c)
        fourth_side = cross(d - c, b - c)
        area_tolerance = tolerance * scale
        crossing = (
            boxes_overlap
            & (np.minimum(first_side, second_side) <= area_tolerance)
            & (np.maximum(first_side, second_side) >= -area_tolerance)
            & (np.minimum(third_side, fourth_side) <= area_tolerance)
            & (np.maximum(third_side, fourth_side) >= -area_tolerance)
        )

        if crossing.any():
            raise ValueError("The polygon crosses or touches itself")

    return points.copy() if area > 0 else points[::-1].copy()


def build_image_distance_graph(
    contour, source_hw, *, spacing_px=24.0, maximum_vertices=20000
):
    """Constrain image-uniform samples by a simple source-pixel page contour.

    PythonCDT is an optional numerical backend. No material positions, camera,
    paper dimensions or learned weights enter this graph construction.
    """
    boundary = validate_simple_polygon(contour)

    if (
        len(source_hw) != 2
        or any(type(size) is not int or size < 32 for size in source_hw)
        or not np.isfinite(spacing_px)
        or spacing_px < 2
        or type(maximum_vertices) is not int
        or maximum_vertices < len(boundary)
    ):
        raise ValueError("Image graph dimensions, spacing or vertex budget are invalid")

    upper = np.asarray(source_hw[::-1], dtype=np.float64) - 1

    if (boundary < 0).any() or (boundary > upper).any():
        raise ValueError("The complete page contour must fit within the photograph")

    try:
        import pythoncdt as cdt
    except ImportError as error:
        raise RuntimeError("Image graph construction requires optional pythoncdt") from error

    minimum = np.ceil(boundary.min(axis=0) / spacing_px) * spacing_px
    maximum = np.floor(boundary.max(axis=0) / spacing_px) * spacing_px
    x = np.arange(minimum[0], maximum[0] + spacing_px * 0.25, spacing_px)
    y = np.arange(minimum[1], maximum[1] + spacing_px * 0.25, spacing_px)

    if len(x) * len(y) + len(boundary) > maximum_vertices:
        raise ValueError("Requested image sampling exceeds the vertex budget")

    x, y = np.meshgrid(x, y)
    candidates = np.stack((x.ravel(), y.ravel()), axis=-1)
    polygon = boundary.astype(np.float32)
    clearance = max(spacing_px * 0.05, 0.25)
    inside = np.array(
        [
            cv2.pointPolygonTest(polygon, tuple(point), True) > clearance
            for point in candidates
        ],
        dtype=bool,
    )
    points = np.concatenate((boundary, candidates[inside]), axis=0)
    indices = np.arange(len(boundary), dtype=np.uintc)
    segments = np.stack((indices, np.roll(indices, -1)), axis=-1)
    triangulation = cdt.Triangulation(
        cdt.VertexInsertionOrder.AUTO,
        cdt.IntersectingConstraintEdges.TRY_RESOLVE,
        0.0,
    )
    triangulation.insert_vertices(points)
    triangulation.insert_edges(segments)
    triangulation.erase_outer_triangles_and_holes()
    vertices = triangulation.vertices_array()
    result_points = np.column_stack((vertices["x"], vertices["y"]))
    faces = triangulation.triangles_array()["vertices"].astype(np.int64)

    if result_points.shape != points.shape or not np.array_equal(result_points, points):
        raise ValueError("The triangulation changed or reordered input graph vertices")

    first = points[faces[:, 1]] - points[faces[:, 0]]
    second = points[faces[:, 2]] - points[faces[:, 0]]
    area = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    faces[area < 0] = faces[area < 0][:, [0, 2, 1]]

    if (np.abs(area) <= 1e-12).any():
        raise ValueError("The image graph contains a collapsed triangle")

    edges, _ = distance_graph_edges(len(points), faces)
    edge_set = {tuple(edge) for edge in edges}

    if any(tuple(sorted(segment)) not in edge_set for segment in segments):
        raise ValueError("Triangulation did not preserve the complete boundary")

    return ImageDistanceGraph(
        source_xy=points,
        faces=faces,
        edges=edges,
        boundary_indices=indices.astype(np.int64),
        diagnostics={
            "spacing_source_px": float(spacing_px),
            "interior_sampling": "uniform source-pixel lattice inside contour",
            "points": len(points),
            "boundary_points": len(boundary),
            "faces": len(faces),
            "boundary_segments_preserved": True,
            "numerical_backend": "pythoncdt",
            "backend_version": version("pythoncdt"),
        },
    )
