import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from oneshotscan.geometry.print_lattice import (
    find_print_carriers,
    invert_phase_chart,
    phase_displacement,
    phase_residue_fraction,
    unwrap_phase_least_squares,
    wrapped,
)


@pytest.mark.parametrize("slope", [0.1, 0.9, 2.5])
def test_unwrapping_recovers_resolved_ramps_up_to_the_constant_gauge(slope):
    y, x = np.meshgrid(np.arange(57), np.arange(61), indexing="ij")
    reference = slope * x + 0.7 * slope * y + 0.2 * np.sin(x / 9)
    restored = unwrap_phase_least_squares(wrapped(reference))
    expected = reference - reference.mean()
    np.testing.assert_allclose(restored, expected, atol=1e-9)


def test_the_phase_solver_rejects_missing_and_nonfinite_fields():
    for field in (np.zeros((2, 5)), np.full((5, 5), np.nan), np.zeros(8)):
        with pytest.raises(ValueError, match="two-dimensional"):
            unwrap_phase_least_squares(field)


def test_a_phase_vortex_has_a_discrete_residue():
    y, x = np.meshgrid(np.arange(33) - 16.3, np.arange(35) - 17.4, indexing="ij")
    phase = np.arctan2(y, x)

    assert phase_residue_fraction(phase) > 0
    assert phase_residue_fraction(phase * 0) == 0


def test_unresolved_and_single_direction_patterns_cannot_supply_two_carriers():
    y, x = np.meshgrid(np.arange(192), np.arange(192), indexing="ij")

    for gray in (np.zeros_like(x), 0.5 + 0.2 * np.cos(2 * np.pi * x / 5)):
        with pytest.raises(ValueError, match="carrier"):
            find_print_carriers(gray)


def periodic_photo(displacement=0):
    y, x = np.meshgrid(np.arange(192), np.arange(192), indexing="ij")
    taper = np.sin(np.pi * x / 191) ** 2 * np.sin(np.pi * y / 191) ** 2
    warped_x = x + displacement * taper
    warped_y = y - 0.6 * displacement * taper
    gray = (
        0.5
        + 0.2 * np.cos(2 * np.pi * (0.1875 * warped_x + 0.03125 * warped_y))
        + 0.2 * np.cos(2 * np.pi * (-0.0208333333 * warped_x + 0.2083333333 * warped_y))
    )
    return np.repeat(gray[..., None], 3, axis=-1), taper


def test_two_carriers_are_found_and_flat_texture_has_small_correction():
    photo, _ = periodic_photo()
    displacement, support, diagnostics = phase_displacement(photo)

    assert len(diagnostics["carrier_cycles_per_pixel"]) == 2
    assert diagnostics["both_carriers_interior_support"] > 0.9
    assert support.shape == photo.shape[:2]
    assert np.quantile(np.linalg.norm(displacement, axis=-1), 0.95) < 0.2


def test_smooth_periodic_texture_displacement_is_detected_with_the_correct_sign():
    photo, taper = periodic_photo(2)
    displacement, _, _ = phase_displacement(photo)
    center = displacement[75:117, 75:117].mean(axis=(0, 1))

    assert center[0] > 0.7
    assert center[1] < -0.3
    np.testing.assert_array_equal(displacement[[0, -1]], 0)
    np.testing.assert_array_equal(displacement[:, [0, -1]], 0)


def test_newton_inverse_recovers_a_chart_and_preserves_every_edge():
    y, x = np.meshgrid(np.linspace(0, 1, 81), np.linspace(0, 1, 93), indexing="ij")
    taper = np.sin(np.pi * x) * np.sin(np.pi * y)
    displacement = np.stack((2 * taper, -taper), axis=-1)
    inverse = invert_phase_chart(displacement, (31, 29))
    points = inverse * np.array([92, 80])
    sampled = np.stack(
        [
            map_coordinates(
                displacement[..., component],
                (points[..., 1], points[..., 0]),
                order=1,
                mode="nearest",
            )
            for component in (0, 1)
        ],
        axis=-1,
    )
    target_y, target_x = np.meshgrid(
        np.linspace(0, 80, 31), np.linspace(0, 92, 29), indexing="ij"
    )
    target = np.stack((target_x, target_y), axis=-1)
    np.testing.assert_allclose(points + sampled, target, atol=1e-4)
    np.testing.assert_allclose(inverse[0, :, 1], 0, atol=1e-12)
    np.testing.assert_allclose(inverse[-1, :, 1], 1, atol=1e-12)
    np.testing.assert_allclose(inverse[:, 0, 0], 0, atol=1e-12)
    np.testing.assert_allclose(inverse[:, -1, 0], 1, atol=1e-12)


def test_inverse_rejects_nonfinite_geometry():
    with pytest.raises(ValueError, match="finite"):
        invert_phase_chart(np.full((64, 64, 2), np.nan))
