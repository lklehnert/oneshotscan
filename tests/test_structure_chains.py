import cv2
import numpy as np

from oneshotscan.geometry.contrast_outline import detect_contrast_outline
from oneshotscan.geometry.structure_chains import (
    component_chains,
    extract_structure_chains,
)


def test_chains_follow_curved_local_neighbors():
    horizontal = np.linspace(30, 470, 30)
    centers = np.stack((horizontal, 130 + 18 * np.sin(horizontal / 120)), axis=-1)
    sizes = np.tile([8, 14], (len(centers), 1))
    chains = component_chains(centers, sizes, (320, 500))
    assert any(chain["component_count"] >= 20 for chain in chains)
    assert chains[0]["axis"] == 1
    assert chains[0]["score"] == 1


def test_too_few_components_do_not_invent_a_trace():
    assert component_chains(np.ones((3, 2)), np.ones((3, 2)), (300, 400)) == ()


def test_extracts_scored_actual_photo_points_without_recognition():
    photo = np.full((320, 500, 3), 0.15, dtype=np.float32)
    photo[20:300, 20:480] = 0.94

    for row in (90, 140, 190, 240):
        for column in range(50, 430, 18):
            cv2.rectangle(
                photo, (column, row), (column + 7, row + 13), (0.1, 0.1, 0.1), -1
            )

    outline = detect_contrast_outline(photo)
    chains, diagnostics = extract_structure_chains(photo, outline)
    assert diagnostics["uses_learned_weights"] is False
    assert diagnostics["straightness_used_to_score_image_traces"] is False
    assert len(chains) >= 4
    assert all(np.isfinite(chain["xy"]).all() for chain in chains)
    assert all(0 < chain["score"] <= 1 for chain in chains)
