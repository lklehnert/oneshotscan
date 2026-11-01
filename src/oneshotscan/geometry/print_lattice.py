"""Geometry from two naturally occurring periodic print carriers, when resolved."""

import cv2
import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter


def wrapped(values):
    return (values + np.pi) % (2 * np.pi) - np.pi


def unwrap_phase_least_squares(phase):
    """Fit wrapped neighbor differences with a zero-mean Neumann solution.

    The DCT solver follows the unweighted least-squares formulation described
    by Ghiglia and Romero, JOSA A 11, 107 (1994), doi:10.1364/JOSAA.11.000107.
    It does not identify missing integer periods across disconnected regions.
    """
    phase = np.asarray(phase, dtype=float)

    if phase.ndim != 2 or min(phase.shape) < 3 or not np.isfinite(phase).all():
        raise ValueError("Phase unwrapping requires a finite two-dimensional field")

    horizontal = wrapped(np.diff(phase, axis=1))
    vertical = wrapped(np.diff(phase, axis=0))
    divergence = np.zeros_like(phase)
    divergence[:, :-1] -= horizontal
    divergence[:, 1:] += horizontal
    divergence[:-1] -= vertical
    divergence[1:] += vertical
    rows = np.arange(phase.shape[0])[:, None]
    columns = np.arange(phase.shape[1])[None]
    eigenvalues = (
        4
        - 2 * np.cos(np.pi * rows / phase.shape[0])
        - 2 * np.cos(np.pi * columns / phase.shape[1])
    )
    eigenvalues[0, 0] = 1
    coefficients = dctn(divergence, norm="ortho") / eigenvalues
    coefficients[0, 0] = 0
    return idctn(coefficients, norm="ortho")


def phase_residue_fraction(phase):
    horizontal = wrapped(np.diff(phase, axis=1))
    vertical = wrapped(np.diff(phase, axis=0))
    circulation = horizontal[:-1] + vertical[:, 1:] - horizontal[1:] - vertical[:, :-1]
    return float(np.mean(np.abs(circulation) > np.pi))


def _spectrum(gray):
    gray = np.asarray(gray, dtype=float)

    if gray.ndim != 2 or min(gray.shape) < 64 or not np.isfinite(gray).all():
        raise ValueError(
            "Print carriers need a finite image of at least 64 pixels per side"
        )

    highpass = gray - gaussian_filter(gray, 4)
    window = np.hanning(gray.shape[0])[:, None] * np.hanning(gray.shape[1])[None]
    spectrum = np.fft.fft2(highpass * window)
    fy, fx = np.meshgrid(
        np.fft.fftfreq(gray.shape[0]),
        np.fft.fftfreq(gray.shape[1]),
        indexing="ij",
    )
    return spectrum, fx, fy


def find_print_carriers(gray):
    """Require two strong nonparallel spectral peaks without a screen template."""
    spectrum, fx, fy = _spectrum(gray)
    power = np.abs(spectrum) ** 2
    total = float(power.sum())

    if total < 1e-10:
        raise ValueError("No resolved periodic print carrier")

    radius = np.hypot(fx, fy)
    positive_half = (fx > 1e-8) | ((np.abs(fx) < 1e-8) & (fy > 0))
    eligible = positive_half & (radius >= 0.065) & (radius <= 0.42)
    peaks = eligible & (power == maximum_filter(power, size=7, mode="wrap"))
    candidates = np.argwhere(peaks)
    order = np.argsort(power[peaks])[::-1][:24]
    neighborhood = gaussian_filter(power, 10, mode="wrap")
    records = []

    for index in order:
        row, column = candidates[index]
        fraction = float(power[row, column] / total)
        prominence = float(power[row, column] / max(neighborhood[row, column], 1e-12))

        if fraction >= 0.002 and prominence >= 15:
            records.append(
                {
                    "frequency": np.array([fx[row, column], fy[row, column]]),
                    "power_fraction": fraction,
                    "prominence": prominence,
                }
            )

    pairs = []

    for first in range(len(records)):
        for second in range(first + 1, len(records)):
            a, b = records[first], records[second]
            basis = np.stack((a["frequency"], b["frequency"]))
            sine = abs(np.linalg.det(basis)) / np.prod(np.linalg.norm(basis, axis=1))

            if sine >= 0.4:
                score = a["power_fraction"] * b["power_fraction"] * sine
                pairs.append((score, first, second))

    if not pairs:
        raise ValueError("No reliable pair of nonparallel periodic print carriers")

    _, first, second = max(pairs)
    selected = [records[first], records[second]]
    return selected, spectrum, fx, fy


def phase_displacement(rgb, *, bandwidth=0.02):
    """Estimate a boundary-anchored forward chart in coarse-raster pixel units.

    A stationary two-carrier print texture is an assumption to test for each
    photo. Halftone aliases, multiple screens and changing line spacing can
    satisfy the peak test and still give incorrect geometry.
    """
    rgb = np.asarray(rgb, dtype=float)

    if rgb.ndim != 3 or rgb.shape[-1] != 3 or not 0.002 <= bandwidth <= 0.1:
        raise ValueError("Natural print phase requires RGB and a valid bandwidth")

    gray = rgb @ np.array([0.2126, 0.7152, 0.0722])
    carriers, spectrum, fx, fy = find_print_carriers(gray)
    height, width = gray.shape
    y, x = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    u, v = x / (width - 1), y / (height - 1)
    edge_distance = np.minimum.reduce((u, v, 1 - u, 1 - v))
    ring = (edge_distance >= 0.06) & (edge_distance <= 0.12)
    interior = edge_distance >= 0.12
    design = np.stack((np.ones_like(u), u, v), axis=-1)
    phases, supports, residues = [], [], []

    for carrier in carriers:
        frequency = carrier["frequency"]
        dx = (fx - frequency[0] + 0.5) % 1 - 0.5
        dy = (fy - frequency[1] + 0.5) % 1 - 0.5
        band = np.exp(-(dx * dx + dy * dy) / (2 * bandwidth**2))
        analytic = np.fft.ifft2(spectrum * band)
        demodulated = analytic * np.exp(
            -2j * np.pi * (frequency[0] * x + frequency[1] * y)
        )
        phase = np.angle(demodulated)
        amplitude = np.abs(demodulated)
        support = amplitude > max(float(np.median(amplitude[interior])) * 0.2, 1e-8)
        fraction = phase_residue_fraction(phase[8:-8, 8:-8])

        if fraction > 0.01 or np.count_nonzero(support & ring) < 100:
            raise ValueError(
                "The periodic phase is inconsistent or lacks boundary anchors"
            )

        continuous = unwrap_phase_least_squares(phase)
        coefficients = np.linalg.lstsq(
            design[support & ring], continuous[support & ring], rcond=None
        )[0]
        phases.append(continuous - design @ coefficients)
        supports.append(support)
        residues.append(fraction)

    supported = supports[0] & supports[1]
    supported_fraction = float(supported[interior].mean())

    if supported_fraction < 0.65:
        raise ValueError("Both print carriers cover too little of the page interior")

    basis = np.stack([carrier["frequency"] for carrier in carriers])
    displacement = np.stack(phases, axis=-1) @ np.linalg.inv(basis).T / (2 * np.pi)
    displacement = gaussian_filter(displacement, sigma=(2, 2, 0))
    # Preserve all four detected boundary chains exactly, including the corners.
    taper = np.sin(np.pi * u) * np.sin(np.pi * v)
    displacement *= taper[..., None]
    displacement[[0, -1], :, :] = 0
    displacement[:, [0, -1], :] = 0
    magnitude = np.linalg.norm(displacement, axis=-1)

    if magnitude.max() > min(height, width) * 0.18:
        raise ValueError("The phase correction exceeds its declared local basin")

    derivative_x_y, derivative_x_x = np.gradient(displacement[..., 0])
    derivative_y_y, derivative_y_x = np.gradient(displacement[..., 1])
    determinant = (1 + derivative_x_x) * (
        1 + derivative_y_y
    ) - derivative_x_y * derivative_y_x

    if determinant.min() <= 0.05:
        raise ValueError("The periodic print chart contains a foldover")

    diagnostics = {
        "carrier_cycles_per_pixel": basis.tolist(),
        "carrier_power_fractions": [item["power_fraction"] for item in carriers],
        "carrier_prominences": [item["prominence"] for item in carriers],
        "phase_residue_fractions": residues,
        "both_carriers_interior_support": supported_fraction,
        "maximum_correction_coarse_px": float(magnitude.max()),
        "minimum_forward_jacobian": float(determinant.min()),
        "carrier_assumption": "two stationary nonparallel periodic print components",
        "boundary_condition": "phase affine gauge removed; correction zero on all four sides",
    }
    return displacement, supported, diagnostics


def invert_phase_chart(displacement, grid_hw=(89, 61)):
    """Invert the measured forward chart without changing its four-sided domain."""
    displacement = np.asarray(displacement, dtype=float)

    if (
        displacement.ndim != 3
        or displacement.shape[2] != 2
        or min(displacement.shape[:2]) < 3
        or not np.isfinite(displacement).all()
        or len(grid_hw) != 2
        or min(grid_hw) < 3
    ):
        raise ValueError("A finite two-component print displacement is required")

    height, width = displacement.shape[:2]
    y, x = np.meshgrid(
        np.linspace(0, height - 1, grid_hw[0]),
        np.linspace(0, width - 1, grid_hw[1]),
        indexing="ij",
    )
    target = np.stack((x, y), axis=-1)
    points = target.copy()
    dx_y, dx_x = np.gradient(displacement[..., 0])
    dy_y, dy_x = np.gradient(displacement[..., 1])
    fields = (displacement[..., 0], displacement[..., 1], dx_x, dx_y, dy_x, dy_y)

    for _ in range(40):
        values = [
            map_coordinates(
                field, (points[..., 1], points[..., 0]), order=1, mode="nearest"
            )
            for field in fields
        ]
        offset = np.stack(values[:2], axis=-1)
        residual = points + offset - target

        if np.linalg.norm(residual, axis=-1).max() < 1e-4:
            break

        a, b, c, d = 1 + values[2], values[3], values[4], 1 + values[5]
        determinant = a * d - b * c

        if determinant.min() <= 0.05:
            raise ValueError("The print chart cannot be inverted without foldover")

        step_x = (d * residual[..., 0] - b * residual[..., 1]) / determinant
        step_y = (-c * residual[..., 0] + a * residual[..., 1]) / determinant
        points -= np.stack((step_x, step_y), axis=-1)

        if (
            (points < -0.01).any()
            or (points[..., 0] > width - 0.99).any()
            or (points[..., 1] > height - 0.99).any()
        ):
            raise ValueError("The print chart inverse leaves the complete page domain")
    else:
        raise ValueError("The periodic print inverse did not converge")

    return points / np.array([width - 1, height - 1])
