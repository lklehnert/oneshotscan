import hashlib
import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from oneshotscan.geometry.resample import resample_bilinear_tiled
from oneshotscan.geometry.spline_bijection import RGBSplineBijection
from oneshotscan.pipeline.spline_scanner import SplineGeometryScanner


def save_known_fixture(path, *, incorrect_source=False):
    model = RGBSplineBijection(layers=2, bins=4, context_channels=32, hidden=32)

    with torch.no_grad():
        for layer in model.couplings:
            layer.network[-1].weight.zero_()
            layer.network[-1].bias.zero_()
            layer.network[-1].bias[2 * layer.bins :] = math.log(math.expm1(1 - 1e-3))

        center = np.array([119.5 / 239, 89.5 / 179])
        scale = np.array([199 / 239, 139 / 179])
        model.frame_head.bias[:2] = torch.from_numpy(np.arctanh((center - 0.5) / 0.8))
        model.frame_head.bias[3:5] = torch.from_numpy(
            np.arctanh(np.log(scale / 0.75) / 1.5)
        )
        model.aspect_head.bias[0] = math.atanh(math.log(199 / 139) / 2.5)

    source = Path(inspect.getfile(RGBSplineBijection))
    configuration = {
        "model": model.configuration,
        "model_source_sha256": (
            "wrong"
            if incorrect_source
            else hashlib.sha256(source.read_bytes()).hexdigest()
        ),
        "role": "known geometry unit fixture; no trained accuracy evidence",
    }
    identity = hashlib.sha256(
        json.dumps(configuration, sort_keys=True).encode()
    ).hexdigest()
    torch.save(
        {
            "configuration": configuration,
            "identity": identity,
            "step": 1,
            "state_dict": model.state_dict(),
        },
        path,
    )


def test_analytic_fixture_scanner_preserves_four_edges_and_original_rgb_pixels(
    tmp_path,
):
    checkpoint = tmp_path / "fixture.pt"
    save_known_fixture(checkpoint)
    image = np.full((180, 240, 3), 0.15, dtype=np.float32)
    image[20:160, 20:220] = 0.9
    scanner = SplineGeometryScanner(checkpoint, maximum_output_edge=256)
    result = scanner.scan(image)
    np.testing.assert_allclose(
        result["grid"]["xy"][[0, 0, -1, -1], [0, -1, -1, 0]],
        [[20, 20], [219, 20], [219, 159], [20, 159]],
        atol=2e-4,
    )
    replay = resample_bilinear_tiled(image, result["restoration"].backward)
    np.testing.assert_array_equal(replay.image, result["restoration"].result.image)
    assert result["restoration"].result.image.min() > 0.89
    np.testing.assert_allclose(
        result["aspect"]["width_over_height"], 199 / 139, rtol=1e-5
    )
    assert result["geometry_parameters"]["analytic_log_determinant"].shape == (89, 61)
    assert scanner.receipt["post_prediction_boundary_refitting"] is False


def test_checkpoint_source_identity_mismatch_is_rejected(tmp_path):
    checkpoint = tmp_path / "fixture.pt"
    save_known_fixture(checkpoint, incorrect_source=True)
    with pytest.raises(ValueError, match="implementation has changed"):
        SplineGeometryScanner(checkpoint)


def test_checkpoint_configuration_identity_mismatch_is_rejected(tmp_path):
    checkpoint = tmp_path / "fixture.pt"
    save_known_fixture(checkpoint)
    payload = torch.load(checkpoint, weights_only=True)
    payload["identity"] = "wrong"
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="identity"):
        SplineGeometryScanner(checkpoint)
