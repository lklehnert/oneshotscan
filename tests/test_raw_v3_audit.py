"""Saved-score consistency must preserve counts, tails and empty observations."""

import numpy as np
from PIL import Image
import pytest

from oneshotscan.pipeline.raw_scan import render_raw, save_raw_scan, source_digest
from scripts.audit_raw_v3_followup import replay_scan, verify_distribution


def test_empty_matches_do_not_become_perfect_geometry():
    recorded = {"count": 0, "median": None, "p95": None, "maximum": None}
    verify_distribution([], recorded)
    recorded["median"] = 0

    with pytest.raises(ValueError, match="undefined"):
        verify_distribution([], recorded)


def test_counts_and_tails_are_checked_independently():
    values = np.array([1, 2, 3])
    recorded = {"count": 3, "median": 2, "p95": 2.9, "maximum": 3}
    verify_distribution(values, recorded)
    recorded["maximum"] = 2.9

    with pytest.raises(ValueError, match="maximum"):
        verify_distribution(values, recorded)

    recorded["count"] = 2
    with pytest.raises(ValueError, match="count"):
        verify_distribution(values, recorded)


@pytest.mark.parametrize("changed_file", [None, "scan.png", "valid.png"])
def test_original_rgb_and_support_replay_is_byte_exact(tmp_path, changed_file):
    photo = np.random.default_rng(3).random((48, 36, 3)).astype(np.float32)
    grid = np.array([[[3, 4], [32, 4]], [[3, 44], [32, 44]]], dtype=float)
    image, valid = render_raw(photo, grid, (32, 24), alignment="endpoints")
    directory = tmp_path / "scan"
    save_raw_scan(
        directory,
        {
            "xy": grid,
            "image": image,
            "valid": valid,
            "diagnostics": {
                "source_sha256": source_digest(photo),
                "source_hw": list(photo.shape[:2]),
                "output_hw": [32, 24],
                "grid_alignment": "endpoints",
                "generated_texture": False,
                "illumination_correction": False,
                "photo_bounds_valid_fraction": float(valid.mean()),
            },
        },
    )
    if changed_file is None:
        assert replay_scan(directory, photo, grid, "endpoints") == 1
        return

    with Image.open(directory / changed_file) as opened:
        modified = np.asarray(opened).copy()

    modified[0, 0] ^= 1
    Image.fromarray(modified).save(directory / changed_file)

    with pytest.raises(AssertionError):
        replay_scan(directory, photo, grid, "endpoints")
