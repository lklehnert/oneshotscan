"""Train-only statistical page deformations with an analytic geometry decoder."""

import math

import numpy as np
import torch
from torch import nn


class StatisticalShapeSpace(nn.Module):
    """Decode continuous global shape coefficients; no image content is generated."""

    def __init__(
        self,
        mean,
        components,
        singular_values,
        *,
        training_shapes,
        centered_sum_squares,
    ):
        super().__init__()
        mean = torch.as_tensor(mean, dtype=torch.float64)
        components = torch.as_tensor(
            components, dtype=torch.float64, device=mean.device
        )
        singular_values = torch.as_tensor(
            singular_values, dtype=torch.float64, device=mean.device
        )

        if (
            mean.ndim != 3
            or mean.shape[-1] != 2
            or min(mean.shape[:2]) < 2
            or components.ndim != 4
            or components.shape[1:] != mean.shape
            or singular_values.shape != (len(components),)
            or not torch.isfinite(mean).all()
            or not torch.isfinite(components).all()
            or not torch.isfinite(singular_values).all()
            or (singular_values <= 0).any()
            or type(training_shapes) is not int
            or training_shapes < 2
            or len(components) >= training_shapes
            or not math.isfinite(centered_sum_squares)
            or centered_sum_squares < 0
        ):
            raise ValueError(
                "Finite statistical shape means and valid orthogonal modes are required"
            )

        if len(components):
            flattened = components.reshape(len(components), -1)
            gram = flattened @ flattened.T
            identity = torch.eye(len(components), dtype=gram.dtype, device=gram.device)

            if not torch.allclose(gram, identity, atol=1e-8, rtol=1e-8):
                raise ValueError("Statistical shape modes must be orthonormal")

        self.register_buffer("mean", mean.detach().clone())
        self.register_buffer("components", components.detach().clone())
        self.register_buffer("singular_values", singular_values.detach().clone())
        self.training_shapes = training_shapes
        self.centered_sum_squares = float(centered_sum_squares)
        self.fit_metadata = {}

    @property
    def rank(self):
        return len(self.components)

    def _rank(self, rank):
        rank = self.rank if rank is None else rank

        if type(rank) is not int or not 0 <= rank <= self.rank:
            raise ValueError("Requested shape rank must be within the fitted subspace")

        return rank

    def oracle_coefficients(self, canonical_geometry, *, rank=None):
        """Project labels for training or a named oracle diagnostic, never RGB inference."""
        rank = self._rank(rank)

        if (
            canonical_geometry.ndim < 3
            or canonical_geometry.shape[-3:] != self.mean.shape
            or canonical_geometry.device != self.mean.device
            or canonical_geometry.dtype != self.mean.dtype
            or not torch.isfinite(canonical_geometry).all()
        ):
            raise ValueError(
                "Finite canonical geometry in the fitted tensor frame is required"
            )

        dimensions = self.mean.numel()
        centered = (canonical_geometry - self.mean).reshape(
            *canonical_geometry.shape[:-3], dimensions
        )
        modes = self.components[:rank].reshape(rank, dimensions)
        return centered @ modes.T

    def forward(self, coefficients, *, rank=None):
        rank = self._rank(rank)

        if (
            coefficients.ndim < 1
            or coefficients.shape[-1] != rank
            or coefficients.device != self.mean.device
            or coefficients.dtype != self.mean.dtype
            or not torch.isfinite(coefficients).all()
        ):
            raise ValueError(
                "Finite shape coefficients in the fitted tensor frame are required"
            )

        modes = self.components[:rank].reshape(rank, self.mean.numel())
        decoded = coefficients @ modes + self.mean.reshape(-1)
        return decoded.reshape(*coefficients.shape[:-1], *self.mean.shape)

    def explained_fraction(self, *, rank=None):
        rank = self._rank(rank)

        if self.centered_sum_squares == 0:
            return 1.0

        return (
            float(self.singular_values[:rank].square().sum())
            / self.centered_sum_squares
        )

    def checkpoint(self):
        return {
            "schema": "oneshotscan-statistical-shape-space-v1",
            "state_dict": {
                name: value.detach().cpu() for name, value in self.state_dict().items()
            },
            "training_shapes": self.training_shapes,
            "centered_sum_squares": self.centered_sum_squares,
            "fit_metadata": self.fit_metadata,
        }


def fit_statistical_shape_space(
    training_fields,
    rank,
    *,
    oversamples=32,
    power_iterations=3,
    chunk=64,
    seed=53011,
    device="cpu",
):
    """Learn a centered linear deformation space without materializing the full matrix.

    All factorization and projection arithmetic uses float64. Both sides of each
    power iteration are orthogonalized to retain weak deformation directions.
    """
    fields = np.asarray(training_fields)

    if (
        fields.ndim != 4
        or fields.shape[-1] != 2
        or min(fields.shape[1:3]) < 2
        or len(fields) < 2
        or fields.dtype.kind != "f"
        or type(rank) is not int
        or not 1 <= rank <= min(len(fields) - 1, int(np.prod(fields.shape[1:])))
        or type(oversamples) is not int
        or oversamples < 0
        or type(power_iterations) is not int
        or power_iterations < 0
        or type(chunk) is not int
        or chunk < 1
        or type(seed) is not int
        or seed < 0
    ):
        raise ValueError(
            "Finite training fields and valid statistical-fit settings are required"
        )

    count = len(fields)
    dimensions = int(np.prod(fields.shape[1:]))
    mean_array = np.zeros(dimensions, dtype=np.float64)

    for start in range(0, count, chunk):
        block = fields[start : start + chunk].reshape(-1, dimensions)

        if not np.isfinite(block).all():
            raise ValueError("Statistical shape training fields must be finite")

        mean_array += block.sum(axis=0, dtype=np.float64)

    mean_array /= count
    sum_squares = 0.0

    for start in range(0, count, chunk):
        block = fields[start : start + chunk].reshape(-1, dimensions)
        centered = block.astype(np.float64) - mean_array
        sum_squares += float(np.einsum("ij,ij->", centered, centered))

    mean = torch.as_tensor(mean_array, dtype=torch.float64, device=device)
    metadata = {
        "method": "streaming centered randomized PCA with bilateral QR power iterations",
        "requested_rank": rank,
        "oversamples": oversamples,
        "power_iterations": power_iterations,
        "seed": seed,
        "training_shapes": count,
        "training_grid_hw": list(fields.shape[1:3]),
        "fitting_dtype": "float64",
    }

    if sum_squares == 0:
        empty = torch.empty((0, *fields.shape[1:]), dtype=torch.float64, device=device)
        model = StatisticalShapeSpace(
            mean.reshape(fields.shape[1:]),
            empty,
            torch.empty(0, dtype=torch.float64, device=device),
            training_shapes=count,
            centered_sum_squares=0,
        )
        model.fit_metadata = dict(metadata, retained_rank=0, range_dimension=0)
        return model

    range_dimension = min(rank + oversamples, count - 1, dimensions)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    random_projection = torch.randn(
        (dimensions, range_dimension), generator=generator, dtype=torch.float64
    ).to(device)
    random_projection /= math.sqrt(dimensions)

    def centered_block(start):
        block = fields[start : start + chunk].reshape(-1, dimensions)
        value = torch.as_tensor(block, dtype=torch.float64, device=device)
        return value - mean

    with torch.no_grad():
        scores = torch.empty(
            (count, range_dimension), dtype=torch.float64, device=device
        )

        for start in range(0, count, chunk):
            block = centered_block(start)
            scores[start : start + len(block)] = block @ random_projection

        del random_projection
        sample_basis, _ = torch.linalg.qr(scores, mode="reduced")
        del scores

        for _ in range(power_iterations):
            lifted = torch.zeros(
                (dimensions, range_dimension), dtype=torch.float64, device=device
            )

            for start in range(0, count, chunk):
                block = centered_block(start)
                lifted.add_(block.T @ sample_basis[start : start + len(block)])

            del sample_basis
            feature_basis, _ = torch.linalg.qr(lifted, mode="reduced")
            del lifted
            scores = torch.empty(
                (count, range_dimension), dtype=torch.float64, device=device
            )

            for start in range(0, count, chunk):
                block = centered_block(start)
                scores[start : start + len(block)] = block @ feature_basis

            del feature_basis
            sample_basis, _ = torch.linalg.qr(scores, mode="reduced")
            del scores

        compressed = torch.zeros(
            (range_dimension, dimensions), dtype=torch.float64, device=device
        )

        for start in range(0, count, chunk):
            block = centered_block(start)
            compressed.add_(sample_basis[start : start + len(block)].T @ block)

        del sample_basis
        eigenvalues, eigenvectors = torch.linalg.eigh(compressed @ compressed.T)
        tolerance = max(float(eigenvalues[-1]) * 1e-12, 1e-24)
        order = torch.nonzero(eigenvalues > tolerance)[:, 0].flip(0)[:rank]
        retained = len(order)
        singular_values = eigenvalues[order].sqrt()
        modes = eigenvectors[:, order].T @ compressed
        modes = modes / singular_values[:, None]
        orthogonal_modes, _ = torch.linalg.qr(modes.T, mode="reduced")
        modes = orthogonal_modes.T.contiguous()
        pivots = modes.abs().argmax(dim=1)
        signs = torch.sign(modes[torch.arange(retained, device=device), pivots])
        modes = modes * signs[:, None]

    model = StatisticalShapeSpace(
        mean.reshape(fields.shape[1:]),
        modes.reshape(retained, *fields.shape[1:]),
        singular_values,
        training_shapes=count,
        centered_sum_squares=sum_squares,
    )
    model.fit_metadata = dict(
        metadata, retained_rank=retained, range_dimension=range_dimension
    )
    return model


def load_statistical_shape_space(path, *, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)

    if payload.get("schema") != "oneshotscan-statistical-shape-space-v1":
        raise ValueError("A recognized statistical shape checkpoint is required")

    state = payload["state_dict"]
    model = StatisticalShapeSpace(
        state["mean"],
        state["components"],
        state["singular_values"],
        training_shapes=payload["training_shapes"],
        centered_sum_squares=payload["centered_sum_squares"],
    )
    model.fit_metadata = payload["fit_metadata"]
    return model.to(device).eval()
