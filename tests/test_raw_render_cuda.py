"""Contract tests for the optional raw CUDA renderer, no model weights needed."""

import os

import numpy as np
import pytest

from oneshotscan.cli import parser
from oneshotscan.pipeline.raw_scan import RawScanner, render_raw


@pytest.fixture(scope="module")
def cuda_device():
    try:
        import cupy as cp

        available = not cp.cuda.runtime.is_hip and cp.cuda.runtime.getDeviceCount() > 0
    except (ImportError, RuntimeError) as exc:
        reason = f"CUDA renderer unavailable: {exc}"
    else:
        if available:
            return
        reason = "No NVIDIA CUDA device"

    if os.environ.get("ONESHOTSCAN_REQUIRE_CUDA") == "1":
        pytest.fail(reason)
    pytest.skip(reason)


def curved_grid():
    x, y = np.meshgrid(np.linspace(-1, 13, 7), np.linspace(-0.5, 10, 5))
    return np.stack([x + 0.1 * np.sin(y), y + 0.35 * np.cos(x)], axis=-1)


@pytest.mark.parametrize("alignment", ["endpoints", "opencv"])
@pytest.mark.parametrize("tile_rows", [1, 5, 100])
def test_cuda_preserves_original_float_bits_and_mask(cuda_device, alignment, tile_rows):
    photo = np.random.default_rng(514).random((11, 13, 3), dtype=np.float32)[:, ::-1]
    photo[4, 3] = [0, -0.0, np.finfo(np.float32).smallest_subnormal]
    grid = curved_grid().astype(np.float32)
    shape = (23, 31)

    image, valid = render_raw(photo, grid, shape, alignment=alignment)
    actual, actual_valid = render_raw(
        photo, grid, shape, alignment=alignment, tile_rows=tile_rows, device="cuda"
    )

    assert valid.any() and not valid.all()
    np.testing.assert_array_equal(actual_valid, valid)
    np.testing.assert_array_equal(actual.view(np.uint32), image.view(np.uint32))


@pytest.mark.parametrize("offset", [np.nextafter(-1e-5, -np.inf), -1e-5])
def test_cuda_exact_photo_bounds_tolerance(cuda_device, offset):
    photo = np.full((2, 2, 3), 0.5, dtype=np.float32)
    grid = np.array([[[offset, 0], [1, 0]], [[offset, 1], [1, 1]]])

    image, mask = render_raw(photo, grid, (2, 2))
    actual, actual_mask = render_raw(photo, grid, (2, 2), device="cuda")

    assert mask[:, 0].all() == (offset == -1e-5)
    np.testing.assert_array_equal(actual_mask, mask)
    np.testing.assert_array_equal(actual.view(np.uint32), image.view(np.uint32))


def test_cuda_handles_a_single_source_column_and_integer_grid(cuda_device):
    photo = np.array([[[1, 16, 1024]], [[65535, 16, 0]]], dtype=np.uint16)
    grid = np.array([[[0, 0], [1, 0]], [[0, 1], [1, 1]]])

    image, mask = render_raw(photo, grid, (33, 2))
    actual, actual_mask = render_raw(photo, grid, (33, 2), device="cuda")

    assert mask[:, 0].all() and not mask[:, 1].any()
    np.testing.assert_array_equal(actual_mask, mask)
    np.testing.assert_array_equal(actual.view(np.uint32), image.view(np.uint32))


def test_invalid_grid_rejected_before_accessing_cuda():
    with pytest.raises(ValueError, match="folded"):
        render_raw(np.ones((2, 2, 3)), curved_grid()[:, ::-1], (2, 2), device="cuda")


def test_explicit_cuda_does_not_fall_back(monkeypatch):
    from oneshotscan.pipeline import raw_render_cuda

    def unavailable():
        raise RuntimeError("CUDA unavailable")

    monkeypatch.setattr(raw_render_cuda, "_raw_kernel", unavailable)
    photo = np.ones((2, 2, 3))
    grid = curved_grid()

    render_raw(photo, grid, (2, 2))
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        render_raw(photo, grid, (2, 2), device="cuda")


def test_scan_cli_explicit_render_device_is_separate_from_inference():
    command = ["scan", "--image", "input.png", "--output", "scan", "--device", "cpu"]

    assert parser().parse_args(command).render_device == "cpu"
    custom = parser().parse_args([*command, "--render-device", "cuda"])
    assert custom.device == "cpu" and custom.render_device == "cuda"


def test_raw_scanner_forwards_render_device_without_changing_geometry(monkeypatch):
    from oneshotscan.pipeline import raw_render_cuda

    class FixedPredictor:
        checkpoint_sha256 = "test"

        def predict_frame(self, _analysis):
            return {"xy": curved_grid()}

    def test_renderer(photo, xy, u, v, *, tile_rows):
        np.testing.assert_array_equal(xy, curved_grid())
        return render_raw(photo, xy, (len(v), len(u)), tile_rows=tile_rows)

    monkeypatch.setattr(raw_render_cuda, "render_cuda_tiles", test_renderer)
    scanner = RawScanner.__new__(RawScanner)
    scanner.predictor = FixedPredictor()
    photo = np.full((11, 13, 3), 0.5, dtype=np.float32)

    cpu = scanner.scan(photo, long_edge=32)
    cuda = scanner.scan(photo, long_edge=32, render_device="cuda")

    assert cpu["diagnostics"]["render_device"] == "cpu"
    assert cuda["diagnostics"]["render_device"] == "cuda"
    np.testing.assert_array_equal(cuda["xy"], cpu["xy"])
    np.testing.assert_array_equal(cuda["image"], cpu["image"])
    np.testing.assert_array_equal(cuda["valid"], cpu["valid"])
