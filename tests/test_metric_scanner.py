from hashlib import sha256
import json

import cv2
import numpy as np
import pytest

from oneshotscan.geometry.contrast_outline import (
    ContrastOutline,
    complete_page_source_mesh,
    detect_contrast_outline,
    outline_from_foreground,
)
from oneshotscan.geometry.metric_rectangle import metric_stiffness
from oneshotscan.geometry.resample import resample
from oneshotscan.pipeline.metric_scanner import (
    LearnedMetricScanner,
    scan_spectral_metric,
)


def page_photo(background=(0.12, 0.27, 0.18), printed=True):
    image = np.full((240, 320, 3), background, dtype=np.float32)
    corners = np.array([[64, 35], [279, 57], [252, 210], [39, 191]], dtype=np.int32)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, corners, 1)
    image[mask > 0] = [0.91, 0.90, 0.87]

    if printed:
        for row in range(70, 170, 16):
            cv2.line(image, (85, row), (220, row + 10), (0.08, 0.08, 0.09), 2)

    return image, mask.astype(bool), corners


@pytest.mark.parametrize("printed", [False, True])
@pytest.mark.parametrize(
    "background", [(0.1, 0.1, 0.1), (0.12, 0.27, 0.18), (0.3, 0.2, 0.15)]
)
def test_new_contrast_detector_retains_complete_synthetic_page(printed, background):
    image, expected, corners = page_photo(background, printed)
    result = detect_contrast_outline(image)
    intersection = (result.mask & expected).sum()
    union = (result.mask | expected).sum()
    assert intersection / union > 0.97
    detected = result.contour_xy[result.corner_indices]
    distance = np.linalg.norm(detected[:, None] - corners[None], axis=-1).min(axis=1)
    assert distance.max() < 4
    assert result.corner_indices[0] == 0
    assert (np.diff(result.corner_indices) > 0).all()
    assert result.diagnostics["learned_parameters"] == 0
    assert result.diagnostics["all_four_boundary_chains_retained"]


@pytest.mark.parametrize("intensity", [0.0, 0.5, 1.0])
def test_empty_contrast_photo_rejected(intensity):
    with pytest.raises(ValueError):
        detect_contrast_outline(np.full((96, 128, 3), intensity, dtype=np.float32))


def test_source_frame_is_not_accepted_as_page_boundary():
    image = np.full((96, 128, 3), 0.5, dtype=np.float32)

    with pytest.raises(ValueError, match="truncated"):
        outline_from_foreground(image, np.ones((96, 128)))


def test_zero_contrast_foreground_does_not_move_boundary():
    image = np.full((96, 128, 3), 0.5, dtype=np.float32)
    foreground = np.zeros((96, 128), dtype=np.float32)
    foreground[17:80, 20:109] = 1
    result = outline_from_foreground(image, foreground)
    assert result.diagnostics["refinement_displacement_abs_p95_source_px"] == 0
    assert result.diagnostics["refinement_supported_fraction"] == 0
    np.testing.assert_allclose(
        result.contour_xy[result.corner_indices],
        [[20, 17], [108, 17], [108, 79], [20, 79]],
    )


def test_axis_aligned_contrast_edge_is_centered_between_pixels():
    foreground = np.zeros((100, 140), dtype=np.float32)
    foreground[20:82, 25:116] = 1
    image = np.full((100, 140, 3), 0.1, dtype=np.float32)
    image[foreground > 0] = 0.9
    result = outline_from_foreground(image, foreground)
    top = result.contour_xy[
        (result.contour_xy[:, 0] > 35)
        & (result.contour_xy[:, 0] < 105)
        & (result.contour_xy[:, 1] < 30)
    ]
    assert len(top) > 30
    np.testing.assert_allclose(top[:, 1], 19.5, atol=1e-5)


def curved_outline():
    t = np.linspace(0, 1, 41)
    top = np.stack((30 + 230 * t, 25 - 8 * np.sin(np.pi * t)), axis=-1)
    right = np.stack((260 + 7 * np.sin(np.pi * t), 25 + 170 * t), axis=-1)
    bottom = np.stack((260 - 230 * t, 195 + 5 * np.sin(np.pi * t)), axis=-1)
    left = np.stack((30 - 4 * np.sin(np.pi * t), 195 - 170 * t), axis=-1)
    contour = np.concatenate((top[:-1], right[:-1], bottom[:-1], left[:-1]))
    return ContrastOutline(
        contour, np.array([0, 40, 80, 120]), np.zeros((220, 300), bool), {}
    )


def test_complete_coons_mesh_keeps_all_four_curved_sides():
    outline = curved_outline()
    mesh = complete_page_source_mesh(outline, (41, 41))
    expected = outline.contour_xy[outline.corner_indices]
    np.testing.assert_allclose(mesh[[0, 0, -1, -1], [0, -1, -1, 0]], expected)
    assert mesh[0, 20, 1] < 18
    assert mesh[-1, 20, 1] > 199
    assert mesh[20, 0, 0] < 27
    assert mesh[20, -1, 0] > 266
    stiffness, triangles = metric_stiffness(mesh, np.zeros_like(mesh))
    assert stiffness.shape == (41 * 41, 41 * 41)
    assert len(triangles) == 40 * 40 * 2


@pytest.mark.parametrize("shape", [(1, 20), (20, 2), (514, 20)])
def test_bad_complete_page_mesh_sizes_rejected(shape):
    with pytest.raises(ValueError):
        complete_page_source_mesh(curved_outline(), shape)


@pytest.mark.parametrize("method", ["spectral", "isotropic-control"])
def test_non_ml_complete_scanner_replays_original_pixels(method):
    image, _, _ = page_photo(printed=False)
    result = scan_spectral_metric(
        image,
        metric_method=method,
        mesh_hw=(25, 19),
        output_grid_hw=(45, 31),
        maximum_output_edge=512,
    )
    assert result["diagnostics"]["learned_parameters"] == 0
    assert result["diagnostics"]["inference_inputs"] == ["ordinary unmarked RGB"]
    assert result["grid"]["xy"].shape == (45, 31, 2)
    assert result["metric"]["sampled_source_xy"].shape == (25, 19, 2)
    assert result["restoration"].backward.valid.mean() > 0.98
    replay = resample(image, result["restoration"].backward)
    np.testing.assert_array_equal(replay.image, result["restoration"].result.image)
    assert np.isfinite(result["restoration"].illumination).all()
    assert np.isfinite(result["restoration"].corrected).all()


def write_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from oneshotscan.geometry.metric_estimator import MetricEstimator

    configuration = {
        "schema": "oneshotscan-intrinsic-metric-training-v1",
        "base_channels": 8,
        "input_size": 64,
        "training_ids": ["synthetic-training-control"],
    }
    identity = sha256(
        json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    path = tmp_path / "metric.pt"
    torch.save(
        {
            "configuration": configuration,
            "identity_sha256": identity,
            "model": MetricEstimator(8).state_dict(),
        },
        path,
    )
    return path


def test_learned_checkpoint_identity_is_checked(tmp_path):
    path = write_checkpoint(tmp_path)

    with pytest.raises(ValueError, match="selected identity"):
        LearnedMetricScanner(path, device="cpu", expected_sha256="0" * 64)

    scanner = LearnedMetricScanner(path, device="cpu")
    assert scanner.input_size == 64
    assert scanner.training_captures == 1


def test_learned_scanner_pixel_center_transform_and_source_replay(tmp_path):
    torch = pytest.importorskip("torch")
    path = write_checkpoint(tmp_path)
    scanner = LearnedMetricScanner(
        path,
        device="cpu",
        mesh_hw=(25, 19),
        output_grid_hw=(45, 31),
        maximum_output_edge=512,
    )

    class FixedPrediction(torch.nn.Module):
        def forward(self, image):
            coefficients = torch.zeros((1, 2, 64, 64), device=image.device)
            foreground = torch.full((1, 1, 64, 64), -12.0, device=image.device)
            foreground[:, :, 12:53, 15:50] = 12
            return {"log_metric": coefficients, "foreground_logits": foreground}

    # This injected field tests adapter geometry only; it is not trained RGB
    # inference and cannot establish scanner accuracy.
    scanner.model = FixedPrediction()
    photo = np.full((192, 128, 3), 0.5, dtype=np.float32)
    result = scanner(photo)
    expected_small_corners = np.array([[15, 12], [49, 12], [49, 52], [15, 52]])
    expected_source = (expected_small_corners + 0.5) * [2, 3] - 0.5
    actual = result["grid"]["xy"][[0, 0, -1, -1], [0, -1, -1, 0]]
    np.testing.assert_allclose(actual, expected_source, atol=1e-5)
    replay = resample(photo, result["restoration"].backward)
    np.testing.assert_array_equal(replay.image, result["restoration"].result.image)
