"""Explicit integer dilation scaling for native-resolution transfer."""

from numbers import Integral


def scaled_context_dilations(
    dilations: tuple[int, ...], source_size: int, target_size: int
) -> tuple[int, ...]:
    """Approximately preserve page-relative context; round half up, at least one."""
    values = (source_size, target_size, *dilations)

    if not dilations or any(
        isinstance(value, bool) or not isinstance(value, Integral) or value < 1
        for value in values
    ):
        raise ValueError("Context dilations and input sizes must be positive integers")

    return tuple(
        max(1, (2 * int(dilation) * target_size + source_size) // (2 * source_size))
        for dilation in dilations
    )
