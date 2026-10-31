"""Boosted shape-indexed regression trees for complete page geometry.

Sparse intensity comparisons and tree updates follow the general alignment
idea of Kazemi and Sullivan, CVPR 2014. This implementation learns document
coordinates from Doc3D/UVDoc; it does not use face data or model parameters.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np


SHAPE_FOREST_SCHEMA = "oneshotscan-shape-indexed-forest-v1"


@dataclass(frozen=True)
class ShapeForestConfig:
    grid_hw: tuple[int, int] = (89, 61)
    stages: int = 128
    feature_pool: int = 128
    depth: int = 4
    minimum_leaf: int = 4
    shrinkage: float = 0.1
    seed: int = 5101

    def __post_init__(self):
        if (
            not isinstance(self.grid_hw, (tuple, list))
            or len(self.grid_hw) != 2
            or any(type(size) is not int or size < 3 for size in self.grid_hw)
            or any(
                type(value) is not int or value < 1
                for value in (
                    self.stages,
                    self.feature_pool,
                    self.depth,
                    self.minimum_leaf,
                )
            )
            or not np.isfinite(self.shrinkage)
            or not 0 < self.shrinkage <= 1
            or type(self.seed) is not int
            or self.seed < 0
        ):
            raise ValueError("Valid forest sizes, shrinkage and seed are required")

        object.__setattr__(self, "grid_hw", tuple(self.grid_hw))


def analysis_gray(photo, edge=320):
    image = np.asarray(photo, dtype=np.float32)

    if (
        image.ndim != 3
        or image.shape[-1] != 3
        or min(image.shape[:2]) < 16
        or not np.isfinite(image).all()
        or image.min() < 0
        or image.max() > 1
        or type(edge) is not int
        or edge < 32
    ):
        raise ValueError("Finite RGB in [0, 1] and a valid analysis edge are required")

    resized = cv2.resize(image, (edge, edge), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    envelope = cv2.GaussianBlur(gray, (0, 0), max(2, edge / 24))
    return np.clip(gray / np.maximum(envelope, 0.08), 0, 1).astype(np.float32)


def bilinear_pixels(images, coordinates):
    """Sample batched arrays at pixel centers with explicit zero padding."""
    arrays = np.asarray(images)
    points = np.asarray(coordinates)

    if (
        arrays.ndim != 4
        or points.ndim != 3
        or points.shape[-1] != 2
        or len(arrays) != len(points)
        or not np.isfinite(points).all()
    ):
        raise ValueError(
            "Batched images and finite pixel-center coordinates are required"
        )

    batch, height, width, channels = arrays.shape
    lower = np.floor(points).astype(np.int64)
    fraction = points - lower
    result = np.zeros((batch, points.shape[1], channels), dtype=np.float32)
    rows = np.arange(batch)[:, None]

    for dy in (0, 1):
        y = lower[..., 1] + dy
        weight_y = fraction[..., 1] if dy else 1 - fraction[..., 1]

        for dx in (0, 1):
            x = lower[..., 0] + dx
            weight_x = fraction[..., 0] if dx else 1 - fraction[..., 0]
            valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            values = arrays[rows, y.clip(0, height - 1), x.clip(0, width - 1)]
            weights = weight_x * weight_y * valid
            result += values * weights[..., None]

    return result


def sample_shape_features(images, shapes, probes, global_features):
    """Compare two RGB-derived intensities at current-shape or global sites."""
    images = np.asarray(images, dtype=np.float32)
    shapes = np.asarray(shapes, dtype=np.float32)
    probes = np.asarray(probes, dtype=np.float32)
    flags = np.asarray(global_features, dtype=bool)

    if (
        images.ndim != 3
        or shapes.ndim != 4
        or shapes.shape[-1] != 2
        or len(images) != len(shapes)
        or probes.ndim != 3
        or probes.shape[1:] != (2, 2)
        or flags.shape != (len(probes),)
        or (probes < 0).any()
        or (probes > 1).any()
    ):
        raise ValueError(
            "Matching grayscale batches, shapes and paired probes are required"
        )

    batch = len(images)
    material_pixels = probes.reshape(-1, 2) * np.array(
        [shapes.shape[2] - 1, shapes.shape[1] - 1]
    )
    material_pixels = np.broadcast_to(material_pixels, (batch, *material_pixels.shape))
    local_sites = bilinear_pixels(shapes, material_pixels).reshape(batch, -1, 2, 2)
    sites = np.where(flags[None, :, None, None], probes[None], local_sites)
    source_pixels = sites.reshape(batch, -1, 2) * np.array(images.shape[1:][::-1]) - 0.5
    sampled = bilinear_pixels(images[..., None], source_pixels)
    sampled = sampled[..., 0].reshape(batch, -1, 2)
    return sampled[..., 0] - sampled[..., 1]


def initial_geometry(grid_hw):
    v, u = np.meshgrid(
        np.linspace(0.12, 0.88, grid_hw[0]),
        np.linspace(0.12, 0.88, grid_hw[1]),
        indexing="ij",
    )
    coordinates = np.stack((u, v), axis=-1).astype(np.float32).reshape(-1)
    return np.concatenate((coordinates, np.array([np.log(0.7)], dtype=np.float32)))


def _leaf_indices(features, children_left, children_right, feature, threshold):
    nodes = np.zeros(len(features), dtype=np.int32)
    active = np.ones(len(features), dtype=bool)

    while active.any():
        rows = np.flatnonzero(active)
        current = nodes[rows]
        leaf = children_left[current] < 0
        active[rows[leaf]] = False
        rows, current = rows[~leaf], current[~leaf]

        if len(rows):
            choose_left = features[rows, feature[current]] <= threshold[current]
            nodes[rows] = np.where(
                choose_left, children_left[current], children_right[current]
            )

    return nodes


def validate_tree(tree, feature_pool, geometry_size):
    nodes = len(tree["left"])
    leaves = tree["left"] < 0
    internal = ~leaves

    if (
        nodes < 1
        or any(
            tree[key].shape != (nodes,)
            for key in ("right", "feature", "threshold", "leaf_lookup")
        )
        or tree["probes"].shape != (feature_pool, 2, 2)
        or tree["global"].shape != (feature_pool,)
        or tree["leaves"].ndim != 2
        or tree["leaves"].shape[1] != geometry_size
        or (tree["probes"] < 0).any()
        or (tree["probes"] > 1).any()
        or not all(np.isfinite(value).all() for value in tree.values())
    ):
        raise ValueError("The serialized tree has invalid dimensions or values")

    node_ids = np.arange(nodes)

    if (
        (tree["right"][leaves] != -1).any()
        or (tree["left"][leaves] != -1).any()
        or (tree["leaf_lookup"][leaves] < 0).any()
        or (tree["leaf_lookup"][leaves] >= len(tree["leaves"])).any()
        or (tree["feature"][internal] < 0).any()
        or (tree["feature"][internal] >= feature_pool).any()
        or (tree["left"][internal] <= node_ids[internal]).any()
        or (tree["right"][internal] <= node_ids[internal]).any()
        or (tree["left"][internal] >= nodes).any()
        or (tree["right"][internal] >= nodes).any()
    ):
        raise ValueError("The serialized tree contains invalid or cyclic references")


class ShapeIndexedForest:
    def __init__(self, config=ShapeForestConfig()):
        self.config = config
        self.initial = initial_geometry(config.grid_hw)
        self.trees = []
        self.provenance = {}

    def fit(self, images, targets, *, progress=None):
        """Fit independent trees; scikit-learn is needed during training only."""
        from sklearn.tree import ExtraTreeRegressor

        images = np.asarray(images, dtype=np.float32)
        targets = np.asarray(targets, dtype=np.float32)

        if (
            images.ndim != 3
            or targets.shape != (len(images), len(self.initial))
            or len(images) < 2
            or not np.isfinite(images).all()
            or not np.isfinite(targets).all()
            or self.trees
        ):
            raise ValueError(
                "Fresh forest training needs matching finite images and geometry"
            )

        rng = np.random.default_rng(self.config.seed)
        prediction = np.broadcast_to(self.initial, targets.shape).copy()

        for stage in range(self.config.stages):
            pool = self.config.feature_pool
            probes = rng.uniform(0, 1, (pool, 2, 2)).astype(np.float32)
            global_features = rng.random(pool) < 0.5
            neighbors = probes[:, 0] + rng.normal(0, 0.08, (pool, 2))
            probes[~global_features, 1] = neighbors[~global_features].clip(0, 1)
            shapes = prediction[:, :-1].reshape(-1, *self.config.grid_hw, 2)
            features = sample_shape_features(images, shapes, probes, global_features)
            residual = targets - prediction
            selected = rng.integers(targets.shape[1] - 1, size=(16, 32))
            signs = rng.choice(np.array([-1, 1], dtype=np.float32), size=(16, 32))
            projected = (residual[:, selected] * signs).sum(axis=-1) / np.sqrt(32)
            projected = np.column_stack((projected, residual[:, -1] * 0.1))
            estimator = ExtraTreeRegressor(
                max_depth=self.config.depth,
                min_samples_leaf=self.config.minimum_leaf,
                max_features=min(32, pool),
                random_state=self.config.seed + stage,
            )
            estimator.fit(features, projected)
            partition = estimator.apply(features)
            tree = estimator.tree_
            leaf_nodes = np.flatnonzero(tree.children_left < 0)
            leaves = np.zeros((len(leaf_nodes), targets.shape[1]), dtype=np.float32)
            leaf_lookup = np.full(tree.node_count, -1, dtype=np.int32)

            for leaf_index, node in enumerate(leaf_nodes):
                members = partition == node
                leaves[leaf_index] = (
                    residual[members].mean(axis=0) * self.config.shrinkage
                )
                leaf_lookup[node] = leaf_index

            record = {
                "probes": probes,
                "global": global_features,
                "left": tree.children_left.astype(np.int32),
                "right": tree.children_right.astype(np.int32),
                "feature": tree.feature.astype(np.int32),
                "threshold": tree.threshold.copy(),
                "leaf_lookup": leaf_lookup,
                "leaves": leaves,
            }
            self.trees.append(record)
            prediction += leaves[leaf_lookup[partition]]

            if progress is not None:
                progress(stage + 1, prediction.copy())

        return self

    def predict(self, images, *, trace=False):
        images = np.asarray(images, dtype=np.float32)

        if images.ndim != 3 or not len(images) or not np.isfinite(images).all():
            raise ValueError("A finite grayscale image batch is required")

        prediction = np.broadcast_to(
            self.initial, (len(images), len(self.initial))
        ).copy()
        history = []

        for tree in self.trees:
            shapes = prediction[:, :-1].reshape(-1, *self.config.grid_hw, 2)
            features = sample_shape_features(
                images, shapes, tree["probes"], tree["global"]
            )
            nodes = _leaf_indices(
                features,
                tree["left"],
                tree["right"],
                tree["feature"],
                tree["threshold"],
            )
            prediction += tree["leaves"][tree["leaf_lookup"][nodes]]

            if trace:
                history.append(prediction.copy())

        return (prediction, history) if trace else prediction

    def save(self, path):
        metadata = {
            "schema": SHAPE_FOREST_SCHEMA,
            "config": self.config.__dict__,
            "tree_count": len(self.trees),
            "provenance": self.provenance,
        }
        arrays = {"metadata": np.array(json.dumps(metadata)), "initial": self.initial}

        for index, tree in enumerate(self.trees):
            arrays.update({f"tree_{index}_{key}": value for key, value in tree.items()})

        destination = Path(path)
        temporary = destination.with_suffix(destination.suffix + ".tmp")

        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)

        temporary.replace(destination)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as arrays:
            metadata = json.loads(str(arrays["metadata"]))

            if metadata.get("schema") != SHAPE_FOREST_SCHEMA:
                raise ValueError("The checkpoint is not a shape-indexed forest")

            model = cls(ShapeForestConfig(**metadata["config"]))
            initial = arrays["initial"].copy()

            if initial.shape != model.initial.shape or not np.isfinite(initial).all():
                raise ValueError("The initial geometry has an invalid shape or values")

            model.initial = initial
            model.provenance = metadata["provenance"]
            keys = (
                "probes",
                "global",
                "left",
                "right",
                "feature",
                "threshold",
                "leaf_lookup",
                "leaves",
            )

            for index in range(metadata["tree_count"]):
                tree = {key: arrays[f"tree_{index}_{key}"].copy() for key in keys}

                validate_tree(tree, model.config.feature_pool, len(model.initial))
                model.trees.append(tree)

        return model
