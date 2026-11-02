"""RGB-defined source regions and classical piecewise-affine mesh transfer."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import Delaunay, cKDTree

from oneshotscan.geometry.resample import as_float_image


@dataclass(frozen=True)
class SourceRegions:
    points: np.ndarray
    attributes: np.ndarray
    neighbors: np.ndarray
    faces: np.ndarray
    labels: np.ndarray


def edge_coordinates(pixels, image_hw):
    """Use image edges as 0 and 1; integer pixel centers include a half pixel."""
    height, width = image_hw
    return (np.asarray(pixels, dtype=float) + 0.5) / [width, height]


def pixel_coordinates(points, image_hw):
    height, width = image_hw
    return np.asarray(points, dtype=float) * [width, height] - 0.5


def source_overview(photo, *, image_edge=512):
    """Resize validated RGB while containing float32 area-sum roundoff."""
    image = as_float_image(photo, copy=False)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("A three-channel RGB image is required")

    if type(image_edge) is not int or image_edge < 16:
        raise ValueError("The analysis image edge must be an integer of at least 16")

    overview = cv2.resize(image, (image_edge, image_edge), interpolation=cv2.INTER_AREA)

    if overview.min() < -1e-5 or overview.max() > 1 + 1e-5:
        raise ValueError("Area resizing exceeded its numerical range tolerance")

    return np.clip(overview, 0, 1).astype(np.float32)


def _region_moments(image, labels):
    count = int(labels.max()) + 1
    flat_labels = labels.ravel()
    area = np.bincount(flat_labels, minlength=count).astype(float)

    if (area == 0).any():
        raise ValueError("Region labels must be contiguous and nonempty")

    height, width = labels.shape
    row, column = np.indices(labels.shape)
    center = np.stack(
        [
            np.bincount(flat_labels, weights=value.ravel()) / area
            for value in (column, row)
        ],
        axis=-1,
    )
    means = []
    deviations = []

    for channel in np.moveaxis(image, -1, 0):
        mean = np.bincount(flat_labels, weights=channel.ravel()) / area
        square = np.bincount(flat_labels, weights=channel.ravel() ** 2) / area
        means.append(mean)
        deviations.append(np.sqrt(np.maximum(square - mean**2, 0)))

    attributes = np.column_stack(
        (*means, *deviations, np.log1p(area) / np.log1p(height * width))
    )
    return edge_coordinates(center, labels.shape), attributes


def source_regions(photo, *, region_size=10, iterations=5, neighbor_count=12):
    """Construct an image-plane graph without annotations or learned weights."""
    image = as_float_image(photo, copy=False)

    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 16:
        raise ValueError("An RGB image of at least 16 pixels per axis is required")

    if type(region_size) is not int or region_size < 3:
        raise ValueError("The source-region size must be an integer of at least 3")

    if type(iterations) is not int or iterations < 1:
        raise ValueError("A positive region iteration count is required")

    if type(neighbor_count) is not int or neighbor_count < 4:
        raise ValueError("At least four graph neighbors are required")

    encoded = np.rint(image * 255).astype(np.uint8)
    lab = cv2.cvtColor(encoded, cv2.COLOR_RGB2LAB)
    slic = cv2.ximgproc.createSuperpixelSLIC(
        lab, algorithm=cv2.ximgproc.SLICO, region_size=region_size, ruler=10.0
    )
    slic.iterate(iterations)
    slic.enforceLabelConnectivity(10)
    labels = slic.getLabels()
    _, inverse = np.unique(labels, return_inverse=True)
    labels = inverse.reshape(labels.shape).astype(np.int32)
    centers, attributes = _region_moments(image, labels)
    height, width = image.shape[:2]
    boundary_sites = max(4, int(np.ceil(max(height, width) / region_size)))
    along = np.linspace(0, 1, boundary_sites + 1)
    border = np.concatenate(
        (
            np.column_stack((along, np.zeros_like(along))),
            np.column_stack((along, np.ones_like(along))),
            np.column_stack((np.zeros_like(along[1:-1]), along[1:-1])),
            np.column_stack((np.ones_like(along[1:-1]), along[1:-1])),
        )
    )
    nearest = cKDTree(centers).query(border)[1]
    border_attributes = attributes[nearest].copy()
    border_attributes[:, -1] = 0
    points = np.concatenate((centers, border))
    attributes = np.concatenate((attributes, border_attributes))
    faces = Delaunay(points).simplices
    tree = cKDTree(points)
    nearest_count = min(len(points), neighbor_count * 3 + 1)
    indices = tree.query(points, k=nearest_count)[1][:, 1:]
    selected = np.linspace(0, indices.shape[1] - 1, neighbor_count).astype(int)
    neighbors = indices[:, selected]

    return SourceRegions(
        points.astype(np.float32),
        attributes.astype(np.float32),
        neighbors.astype(np.int64),
        faces.astype(np.int32),
        labels,
    )


def _barycentric(points, origins, inverse):
    coordinates = np.einsum("...ij,...j->...i", inverse, points - origins)
    return np.concatenate(
        (1 - coordinates.sum(axis=-1, keepdims=True), coordinates), axis=-1
    )


class TriangleTransfer:
    """Transfer points through fixed triangles, retaining unsupported queries.

    A nearest-centroid search handles ordinary queries. Every remaining query
    receives an exact bounding-box search, so the search shortcut does not omit
    containing triangles. Extrapolation is optional and is used only to define
    training targets outside the annotated page.
    """

    def __init__(self, domain, values, faces, *, reject_flips=False):
        domain = np.asarray(domain, dtype=float)
        values = np.asarray(values, dtype=float)
        faces = np.asarray(faces)

        if (
            domain.ndim != 2
            or domain.shape[1] != 2
            or values.shape != domain.shape
            or not np.isfinite(domain).all()
            or not np.isfinite(values).all()
        ):
            raise ValueError("Finite paired two-dimensional vertices are required")

        if (
            faces.ndim != 2
            or faces.shape[1] != 3
            or not np.issubdtype(faces.dtype, np.integer)
            or len(faces) == 0
            or faces.min() < 0
            or faces.max() >= len(domain)
        ):
            raise ValueError("Triangle indices must identify existing vertices")

        triangles = domain[faces]
        edges = np.stack(
            (triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
            axis=-1,
        )
        determinants = np.linalg.det(edges)
        valid = np.abs(determinants) > 1e-12

        if reject_flips:
            mapped = values[faces]
            mapped_edges = np.stack(
                (mapped[:, 1] - mapped[:, 0], mapped[:, 2] - mapped[:, 0]), axis=-1
            )
            mapped_determinants = np.linalg.det(mapped_edges)
            signs = determinants * mapped_determinants
            orientation = np.sign(np.median(signs[valid]))
            valid &= signs * orientation > 1e-18

        if not valid.any():
            raise ValueError("The transfer has no nondegenerate triangles")

        self.total_faces = len(faces)
        self.faces = faces[valid]
        self.vertices = values[self.faces]
        self.triangles = triangles[valid]
        self.origins = self.triangles[:, 0]
        self.inverse = np.linalg.inv(edges[valid])
        self.minimum = self.triangles.min(axis=1)
        self.maximum = self.triangles.max(axis=1)
        self.tree = cKDTree(self.triangles.mean(axis=1))

    def __call__(self, queries, *, extrapolate=False):
        queries = np.asarray(queries, dtype=float)

        if queries.shape[-1] != 2 or not np.isfinite(queries).all():
            raise ValueError("Finite two-dimensional query points are required")

        output_shape = queries.shape
        flat = queries.reshape(-1, 2)
        count = min(24, len(self.faces))
        indices = self.tree.query(flat, k=count)[1].reshape(len(flat), count)
        weights = _barycentric(
            flat[:, None], self.origins[indices], self.inverse[indices]
        )
        violation = np.maximum(-weights, 0).sum(axis=-1)
        best = violation.argmin(axis=1)
        chosen = indices[np.arange(len(flat)), best]
        selected_weights = weights[np.arange(len(flat)), best]
        supported = violation[np.arange(len(flat)), best] <= 1e-8

        for start in range(0, len(flat), 128):
            pending = np.flatnonzero(~supported[start : start + 128]) + start

            if len(pending) == 0:
                continue

            points = flat[pending]
            overlaps = (
                (points[:, None] >= self.minimum - 1e-10)
                & (points[:, None] <= self.maximum + 1e-10)
            ).all(axis=-1)
            row, triangle = np.nonzero(overlaps)

            if len(row) == 0:
                continue

            candidates = _barycentric(
                points[row], self.origins[triangle], self.inverse[triangle]
            )
            inside = candidates.min(axis=-1) >= -1e-8
            row, triangle, candidates = (
                row[inside],
                triangle[inside],
                candidates[inside],
            )

            if len(row) == 0:
                continue

            order = np.lexsort((-candidates.min(axis=-1), row))
            first = np.r_[True, np.diff(row[order]) != 0]
            selected = order[first]
            query_indices = pending[row[selected]]
            chosen[query_indices] = triangle[selected]
            selected_weights[query_indices] = candidates[selected]
            supported[query_indices] = True

        values = np.einsum("ni,nij->nj", selected_weights, self.vertices[chosen])

        if not extrapolate:
            values[~supported] = np.nan

        return values.reshape(output_shape), supported.reshape(output_shape[:-1])
