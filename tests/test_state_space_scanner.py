import numpy as np
import torch

from oneshotscan.geometry.selective_scan import StateGeometry, StateGeometryConfig
from oneshotscan.pipeline.state_space_scanner import StateSpaceScanner
from oneshotscan.evaluation.state_space_training import SCHEMA
from oneshotscan.geometry.resample import resample


def test_scanner_requires_only_rgb_and_replays_original_source(tmp_path):
    model = StateGeometry(StateGeometryConfig(width=8, depth=1, grid_hw=(17, 13)))
    path = tmp_path / "model.pt"
    torch.save(
        {
            "schema": SCHEMA,
            "config": model.configuration(),
            "model": model.state_dict(),
            "step": 0,
            "identity": {
                "training": {"image_edge": 32},
                "initialization": "from scratch; test fixture",
            },
        },
        path,
    )
    scanner = StateSpaceScanner(path, maximum_output_edge=256)
    photo = np.random.default_rng(6143).random((180, 240, 3), dtype=np.float32)
    result = scanner.scan(photo)
    expected_corners = np.array(
        [[35.5, 26.5], [203.5, 26.5], [203.5, 152.5], [35.5, 152.5]]
    )
    actual = result["grid"]["xy"][[0, 0, -1, -1], [0, -1, -1, 0]]
    np.testing.assert_allclose(actual, expected_corners, atol=2e-5)
    assert result["diagnostics"]["geometry_annotation_access"] is False
    assert result["diagnostics"]["timing_ms"]["geometry_total"] > 0
    replay = resample(photo, result["restoration"].backward)
    np.testing.assert_array_equal(replay.image, result["restoration"].result.image)
