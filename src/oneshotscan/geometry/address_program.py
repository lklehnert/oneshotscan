"""A discrete, copy-only program describing source-photo sampling addresses."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DecodedAddressProgram:
    xy: np.ndarray
    width_over_height: float


class AddressProgramCodec:
    """Encode a complete sampling lattice as instructions and 16-bit addresses."""

    START = 256
    ASPECT = 257
    HEIGHT = 258
    WIDTH = 259
    POINTS = 260
    END = 261
    vocabulary_size = 262
    schema = "oneshotscan-source-address-program-v1"

    def __init__(self, material_hw=(89, 61), *, aspect_bounds=(0.1, 10.0)):
        if len(material_hw) != 2 or any(
            type(size) is not int or not 2 <= size <= 1024 for size in material_hw
        ):
            raise ValueError("The sampling lattice needs two integer sizes in 2..1024")

        bounds = np.asarray(aspect_bounds, dtype=float)

        if bounds.shape != (2,) or not np.isfinite(bounds).all():
            raise ValueError("Aspect bounds must be two finite numbers")

        if not 0 < bounds[0] < bounds[1]:
            raise ValueError("Aspect bounds must be positive and increasing")

        self.material_hw = tuple(material_hw)
        self.aspect_bounds = tuple(float(value) for value in bounds)
        self.sequence_length = 12 + 4 * int(np.prod(material_hw))
        self.configuration = {
            "schema": self.schema,
            "material_hw": list(material_hw),
            "aspect_bounds": list(self.aspect_bounds),
            "coordinate_bits": 16,
        }

    def forced_tokens(self):
        """Return image-independent syntax; -1 denotes a predicted byte."""
        height, width = self.material_hw
        tokens = np.full(self.sequence_length, -1, dtype=np.int64)
        tokens[0] = self.START
        tokens[1] = self.ASPECT
        tokens[4] = self.HEIGHT
        tokens[5:7] = divmod(height, 256)
        tokens[7] = self.WIDTH
        tokens[8:10] = divmod(width, 256)
        tokens[10] = self.POINTS
        tokens[-1] = self.END
        return tokens

    @staticmethod
    def source_extent(source_hw):
        if len(source_hw) != 2 or any(
            type(size) is not int or size < 2 for size in source_hw
        ):
            raise ValueError("A source photograph needs two integer dimensions >= 2")

        return np.asarray(source_hw[::-1], dtype=float) - 1

    def maximum_quantization_error(self, source_hw):
        extent = self.source_extent(source_hw)
        return float(np.linalg.norm(extent) / (2 * 65535))

    def encode(self, xy, width_over_height, source_hw):
        xy = np.asarray(xy, dtype=float)
        extent = self.source_extent(source_hw)

        if xy.shape != (*self.material_hw, 2) or not np.isfinite(xy).all():
            raise ValueError(
                "The program requires one finite XY address per lattice point"
            )

        if (xy < 0).any() or (xy > extent).any():
            raise ValueError("A target source address lies outside the photograph")

        lower, upper = self.aspect_bounds

        if (
            not np.isfinite(width_over_height)
            or not lower <= width_over_height <= upper
        ):
            raise ValueError("The target aspect ratio lies outside the codec bounds")

        fraction = np.log(width_over_height / lower) / np.log(upper / lower)
        aspect_integer = int(np.rint(65535 * fraction))
        addresses = np.rint(xy / extent * 65535).astype(np.int64).reshape(-1, 2)
        tokens = self.forced_tokens()
        tokens[2:4] = divmod(aspect_integer, 256)
        tokens[11:-1] = np.column_stack(
            (
                addresses[:, 0] // 256,
                addresses[:, 0] % 256,
                addresses[:, 1] // 256,
                addresses[:, 1] % 256,
            )
        ).ravel()
        return tokens

    def decode(self, tokens, source_hw):
        tokens = np.asarray(tokens)
        extent = self.source_extent(source_hw)

        if tokens.shape != (self.sequence_length,) or not np.issubdtype(
            tokens.dtype, np.integer
        ):
            raise ValueError(
                "The source-address program has an invalid length or token type"
            )

        if (tokens < 0).any() or (tokens >= self.vocabulary_size).any():
            raise ValueError("A source-address token lies outside the vocabulary")

        forced = self.forced_tokens()
        syntax = forced >= 0

        if not np.array_equal(tokens[syntax], forced[syntax]):
            raise ValueError("The source-address program has malformed instructions")

        if (tokens[~syntax] > 255).any():
            raise ValueError("A predicted byte contains an instruction token")

        values = tokens[11:-1].astype(np.int64).reshape(-1, 4)
        addresses = np.column_stack(
            (256 * values[:, 0] + values[:, 1], 256 * values[:, 2] + values[:, 3])
        )
        xy = (addresses / 65535 * extent).reshape(*self.material_hw, 2)
        aspect_integer = 256 * int(tokens[2]) + int(tokens[3])
        lower, upper = self.aspect_bounds
        ratio = lower * np.exp(aspect_integer / 65535 * np.log(upper / lower))
        return DecodedAddressProgram(xy, float(ratio))
