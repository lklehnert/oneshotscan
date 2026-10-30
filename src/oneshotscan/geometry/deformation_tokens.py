"""Residual codebooks for joint patches of a document deformation map."""

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class TokenConfig:
    grid_hw: tuple = (89, 61)
    patch_size: int = 9
    stride: int = 8
    stages: int = 8
    vocabulary: int = 512
    width: int = 128
    layers: int = 3
    image_edge: int = 640
    pose_grid: int = 1

    def __post_init__(self):
        if (
            len(self.grid_hw) != 2
            or min(self.grid_hw) < 9
            or self.patch_size != 9
            or self.stride != 8
            or not 1 <= self.stages <= 16
            or not 2 <= self.vocabulary <= 2048
            or self.width % 8
            or self.width < 32
            or not 1 <= self.layers <= 8
            or self.image_edge < 128
            or self.image_edge % 16
            or self.pose_grid not in (1, 4, 8)
            or (self.image_edge // 16) % self.pose_grid
        ):
            raise ValueError("Invalid deformation-token configuration")

        for extent in self.grid_hw:
            covered = ((extent - 1) // self.stride) * self.stride + 5

            if covered < extent:
                raise ValueError("Patch layout leaves uncovered material points")

    @property
    def token_hw(self):
        return tuple((size - 1) // self.stride + 1 for size in self.grid_hw)

    @property
    def dimensions(self):
        return 2 * self.patch_size**2

    def payload(self):
        return asdict(self)


def chart_basis(grid_hw, *, dtype=torch.float32):
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, grid_hw[0], dtype=dtype),
        torch.linspace(-1, 1, grid_hw[1], dtype=dtype),
        indexing="ij",
    )
    return torch.stack((x, y, torch.ones_like(x)))


class DeformationCodec(nn.Module):
    """Decode overlapping learned shapes without predicting free map nodes."""

    def __init__(self, config, books=None):
        super().__init__()
        self.config = config
        basis = chart_basis(config.grid_hw)
        # Fit this small constant system in float64 to avoid BLAS-dependent
        # float32 pseudoinverse error; inference buffers remain float32.
        inverse = torch.linalg.pinv(basis.flatten(1).double()).float()
        self.register_buffer("basis", basis)
        self.register_buffer("basis_inverse", inverse)
        shape = (config.stages, config.vocabulary, config.dimensions)

        if books is None:
            books = torch.zeros(shape)

        if tuple(books.shape) != shape or not torch.isfinite(books).all():
            raise ValueError("Codebook shape or values are invalid")

        self.register_buffer("books", books.detach().clone().float())
        lookup, weights = self._overlap_lookup()
        self.register_buffer("overlap_lookup", lookup)
        self.register_buffer("overlap_weights", weights)

    def _overlap_lookup(self):
        config = self.config
        height, width = config.grid_hw
        rows, columns = config.token_hw
        contributors = [[[] for _ in range(width)] for _ in range(height)]
        radius = config.patch_size // 2

        for row in range(rows):
            for column in range(columns):
                token = row * columns + column

                for dy in range(config.patch_size):
                    for dx in range(config.patch_size):
                        y = row * config.stride + dy - radius
                        x = column * config.stride + dx - radius

                        if 0 <= y < height and 0 <= x < width:
                            address = token * config.dimensions
                            address += dy * config.patch_size + dx
                            contributors[y][x].append(address)

        lookup = torch.zeros((2, height, width, 4), dtype=torch.long)
        weights = torch.zeros((2, height, width, 4))

        for y in range(height):
            for x in range(width):
                addresses = contributors[y][x]

                if not 1 <= len(addresses) <= 4:
                    raise ValueError("Patch coverage must be complete and bounded")

                for channel in range(2):
                    indices = torch.tensor(addresses)
                    indices += channel * config.patch_size**2
                    lookup[channel, y, x, : len(indices)] = indices
                    weights[channel, y, x, : len(indices)] = 1 / len(indices)

        return lookup, weights

    def affine_grid(self, affine):
        return torch.einsum("bcd,dhw->bchw", affine, self.basis)

    def split_affine(self, grid):
        # Summing thousands of chart samples needs float64 accumulation even
        # though the resulting model buffers and coordinates remain float32.
        flattened = grid.flatten(2).double()
        affine = (flattened @ self.basis_inverse.double()).to(grid.dtype)
        return affine, grid - self.affine_grid(affine)

    def patches(self, grid):
        radius = self.config.patch_size // 2
        padded = F.pad(grid, (radius,) * 4, mode="replicate")
        patches = F.unfold(
            padded, kernel_size=self.config.patch_size, stride=self.config.stride
        )
        return patches.transpose(1, 2).contiguous()

    def assemble(self, patches):
        # Each pixel gathers at most four terms. No CUDA scatter/atomic sums.
        flattened = patches.flatten(1)
        contributions = flattened[:, self.overlap_lookup]
        return (contributions * self.overlap_weights).sum(-1)

    @staticmethod
    def nearest(vectors, centers, *, chunk_size=4096):
        original = vectors.shape[:-1]
        flat = vectors.reshape(-1, vectors.shape[-1])
        indices = []

        for part in flat.split(chunk_size):
            distance = part.square().sum(-1, keepdim=True)
            distance = distance + centers.square().sum(-1)[None]
            distance = distance - 2 * part @ centers.T
            indices.append(distance.argmin(-1))

        return torch.cat(indices).reshape(original)

    @torch.no_grad()
    def encode(self, residual):
        remaining = self.patches(residual)
        decoded = torch.zeros_like(remaining)
        indices = []

        for book in self.books:
            chosen = self.nearest(remaining, book)
            addition = book[chosen]
            remaining = remaining - addition
            decoded = decoded + addition
            indices.append(chosen)

        return torch.stack(indices, -1), self.assemble(decoded)

    def decode(self, indices):
        if indices.shape[-1] != self.config.stages:
            raise ValueError("A code index is required for each residual stage")

        patches = sum(
            book[indices[..., stage]] for stage, book in enumerate(self.books)
        )
        return self.assemble(patches)


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
        )

    def forward(self, value):
        return F.gelu(value + self.body(value))


class ImageAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.memory_norm = nn.LayerNorm(width)
        self.cross = nn.MultiheadAttention(width, 4, batch_first=True)
        self.self_norm = nn.LayerNorm(width)
        self.self_attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.feed_norm = nn.LayerNorm(width)
        self.feed = nn.Sequential(
            nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width)
        )

    def forward(self, queries, memory):
        normalized_memory = self.memory_norm(memory)
        cross, _ = self.cross(
            self.query_norm(queries),
            normalized_memory,
            normalized_memory,
            need_weights=False,
        )
        queries = queries + cross
        normalized = self.self_norm(queries)
        attended, _ = self.self_attention(
            normalized, normalized, normalized, need_weights=False
        )
        queries = queries + attended
        return queries + self.feed(self.feed_norm(queries))


class RGBDeformationTokens(nn.Module):
    """RGB predicts pose, page proportion, and categorical patch-shape indices."""

    def __init__(self, config, books):
        super().__init__()
        self.config = config
        self.codec = DeformationCodec(config, books)
        blocks = []
        incoming = 5

        for channels in (32, 64, 96, config.width):
            blocks.extend(
                (
                    nn.Conv2d(incoming, channels, 5, stride=2, padding=2),
                    nn.GroupNorm(8, channels),
                    nn.GELU(),
                    ResidualBlock(channels),
                )
            )
            incoming = channels

        self.image_encoder = nn.Sequential(*blocks)
        count = int(np.prod(config.token_hw))
        self.query = nn.Parameter(torch.randn(1, count, config.width) * 0.02)
        self.position = nn.Linear(2, config.width)
        self.layers = nn.ModuleList(
            [ImageAttention(config.width) for _ in range(config.layers)]
        )
        pose_inputs = config.width * config.pose_grid**2
        pose_hidden = config.width if config.pose_grid == 1 else 512
        self.pose = nn.Sequential(
            nn.Linear(pose_inputs, pose_hidden),
            nn.GELU(),
            nn.Linear(pose_hidden, 7),
        )
        self.previous = nn.ModuleList(
            [nn.Linear(config.dimensions, config.width) for _ in range(config.stages)]
        )
        self.classifiers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(config.width),
                    nn.Linear(config.width, config.width),
                    nn.GELU(),
                    nn.Linear(config.width, config.vocabulary),
                )
                for _ in range(config.stages)
            ]
        )
        nn.init.zeros_(self.pose[-1].weight)
        self.pose[-1].bias.data.copy_(
            torch.tensor([0.7, 0, 0, 0, 0.7, 0, 0], dtype=torch.float32)
        )

    def forward(self, image, *, target=None, stable_codes=False):
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("Deformation-token input must be batched RGB")

        spatial = chart_basis(image.shape[-2:]).to(image)[:2]
        spatial = spatial[None].expand(image.shape[0], -1, -1, -1)
        features = self.image_encoder(torch.cat((image * 2 - 1, spatial), 1))
        if self.config.pose_grid == 1:
            pose_features = features.mean((-2, -1))
        else:
            bins = self.config.pose_grid
            kernel = tuple(size // bins for size in features.shape[-2:])
            pose_features = F.avg_pool2d(features, kernel_size=kernel).flatten(1)

        pose = self.pose(pose_features)
        affine = pose[:, :6].reshape(-1, 2, 3)
        memory = features.flatten(2).transpose(1, 2)
        positions = chart_basis(self.config.token_hw).to(image)[:2]
        positions = positions.flatten(1).T
        queries = self.query + self.position(positions)[None]
        queries = queries.expand(image.shape[0], -1, -1)

        for layer in self.layers:
            queries = layer(queries, memory)

        patches = torch.zeros(
            (image.shape[0], queries.shape[1], self.config.dimensions),
            device=image.device,
            dtype=image.dtype,
        )
        remaining = None

        if target is not None:
            if stable_codes:
                _, residual = self.codec.split_affine(target)
            else:
                residual = target - self.codec.affine_grid(affine.detach())

            remaining = self.codec.patches(residual).detach()

        losses, selected = [], []

        for stage, book in enumerate(self.codec.books):
            conditional = queries + self.previous[stage](patches.detach())
            logits = self.classifiers[stage](conditional)
            chosen = logits.argmax(-1)
            hard = book[chosen]
            selected.append(chosen)

            if remaining is not None:
                with torch.no_grad():
                    desired = self.codec.nearest(remaining, book)

                losses.append(F.cross_entropy(logits.flatten(0, 1), desired.flatten()))
                if stable_codes:
                    remaining = remaining - book[desired]
                else:
                    remaining = remaining - hard.detach()

                soft = logits.softmax(-1) @ book
                addition = hard + (soft - soft.detach())
            else:
                addition = hard

            patches = patches + addition

        grid = self.codec.affine_grid(affine) + self.codec.assemble(patches)
        return {
            "grid": grid,
            "affine": affine,
            "log_aspect": pose[:, 6],
            "indices": torch.stack(selected, -1),
            "classification_loss": torch.stack(losses).mean() if losses else None,
        }
