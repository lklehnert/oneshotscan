from collections import Counter

import numpy as np
import pytest

from oneshotscan.evaluation.phase_distance_control import (
    rotate_material_coordinates,
    select_training_controls,
    source_linearized_errors,
)
from oneshotscan.evaluation.photo_geometry import unit_lattice


def entries():
    return [
        {"id": f"{source}-{index}", "source_dataset": source, "split": "train"}
        for source in ("doc3d", "uvdoc-raw")
        for index in range(6)
    ]


def test_control_selection_keeps_the_verified_raw_uvdoc_manifest_name():
    samples = entries()
    selected = select_training_controls(samples, 3181)
    counts = Counter(samples[index]["source_dataset"] for index in selected)
    assert counts == {"doc3d": 4, "uvdoc-raw": 4}
    assert len(set(selected)) == 8
    assert selected == select_training_controls(samples, 3181)


@pytest.mark.parametrize("defect", ["split", "source", "duplicate", "too_few"])
def test_control_selection_rejects_leakage_and_invalid_provenance(defect):
    samples = entries()

    if defect == "split":
        samples[0]["split"] = "validation"
    elif defect == "source":
        samples[0]["source_dataset"] = "uvdoc"
    elif defect == "duplicate":
        samples[0]["id"] = samples[1]["id"]
    else:
        samples = samples[3:]

    with pytest.raises(ValueError):
        select_training_controls(samples, 3181)


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_material_coordinate_rotation_matches_rotated_reference_grids(turns):
    original = unit_lattice((7, 7))
    points = original.reshape(-1, 2)
    changed = rotate_material_coordinates(points, turns)
    rotated_grid = np.rot90(original, turns)
    indices = np.rint(changed * 6).astype(int)
    recovered = rotated_grid[indices[:, 1], indices[:, 0]]
    np.testing.assert_allclose(recovered, points, atol=1e-12)


def test_annotation_jacobian_conversion_preserves_prepared_source_pixel_units():
    material = unit_lattice((17, 13))
    reference = np.array([40, 80]) + material * [400, 480]
    query = np.array([[0.25, 0.4], [0.5, 0.7]])
    delta = np.array([[0.01, 0], [0, 0.01]])
    measured = source_linearized_errors(reference, query, delta)
    np.testing.assert_allclose(measured, [4, 4.8], atol=1e-12)
