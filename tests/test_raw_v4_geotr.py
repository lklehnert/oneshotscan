"""CPU contracts for isolated original DocTr coordinates and safe loading."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from oneshotscan.geometry.equivariant_grid import uv_lattice
from oneshotscan.geometry.resample import bilinear_samples
from oneshotscan.pipeline.raw_scan import check_grid, render_raw, sample_grid
from research.geo_transformer_v4.checkpoint import (
    inspect_checkpoint,
    load_strict,
    sha256,
)
from research.geo_transformer_v4.predictor import (
    MAP_HW,
    GeoTrPredictor,
    align_to_predicted_anchor,
    backward_map,
    prepare_rgb,
)
from research.geo_transformer_v4.vendor.position_encoding import PositionEmbeddingSine


@pytest.fixture(autouse=True)
def bounded_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    yield
    torch.set_num_threads(previous)


def analysis_identity():
    x, y = np.meshgrid(np.arange(288), np.arange(288))
    return np.stack((x, y), axis=-1).astype(np.float32)


def test_preprocessing_matches_original_rgb_float64_resize():
    photo = np.random.default_rng(4).integers(0, 256, (23, 37, 3), dtype=np.uint8)
    expected = (
        cv2.resize(photo / 255.0, (288, 288)).transpose(2, 0, 1).astype(np.float32)
    )
    actual = prepare_rgb(photo)
    assert actual.shape == (1, 3, 288, 288)
    np.testing.assert_array_equal(actual[0].numpy(), expected)


def test_shared_normalized_rgb_transport_preserves_all_decoded_bytes():
    original = np.arange(256, dtype=np.uint8)
    transported = original.astype(np.float32) / 255.0
    restored = np.rint(transported * 255).astype(np.uint8)
    np.testing.assert_array_equal(restored, original)


@pytest.mark.parametrize(
    "photo",
    [np.zeros((3, 4, 3)), np.zeros((3, 4), np.uint8), np.zeros((1, 4, 3), np.uint8)],
)
def test_preprocessing_rejects_ambiguous_input(photo):
    with pytest.raises(ValueError):
        prepare_rgb(photo)


def test_original_normalization_constants_are_not_silently_identity():
    analysis = np.zeros((288, 288, 2), dtype=np.float32)
    analysis[..., 1] = 286.8
    grid = backward_map(analysis, (301, 401))
    np.testing.assert_allclose(grid[..., 0], 2, atol=3e-6)
    np.testing.assert_allclose(grid[..., 1], 298.5, atol=3e-6)


def test_native_half_pixel_blur_then_endpoint_representation():
    analysis = analysis_identity()
    analysis[..., 0] += 2 * np.sin(analysis[..., 1] / 40)
    source_hw = (511, 769)
    normalized = (2 * (analysis / 286.8) - 1) * 0.99
    native = np.stack(
        [
            cv2.blur(cv2.resize(normalized[..., channel], source_hw[::-1]), (3, 3))
            for channel in range(2)
        ],
        axis=-1,
    )
    expected = sample_grid(native, uv_lattice(MAP_HW))
    expected = (expected + 1) * 0.5 * [768, 510]
    actual = backward_map(analysis, source_hw)
    np.testing.assert_allclose(actual, expected, atol=6e-5)
    check_grid(actual)


@pytest.mark.parametrize(
    "analysis", [np.zeros((2, 2, 2)), np.full((288, 288, 2), np.nan)]
)
def test_bad_analysis_coordinates_are_explicit_failures(analysis):
    with pytest.raises(ValueError):
        backward_map(analysis, (31, 47))


@pytest.mark.parametrize("turns", range(4))
def test_registration_uses_only_predicted_anchor_and_never_blends(turns):
    grid = uv_lattice((19, 19)) * [432, 763] + [13, 29]
    grid[..., 0] += 17 * np.sin(grid[..., 1] / 200)
    anchor = np.rot90(grid, turns).copy()
    registered, diagnostic = align_to_predicted_anchor(grid, anchor)
    np.testing.assert_array_equal(registered, anchor)
    assert diagnostic["predicted_anchor_c4_turns_ccw"] == turns
    assert diagnostic["annotation_or_reference_used"] is False
    assert diagnostic["coordinate_blending"] is False


def test_original_rgb_once_renderer_matches_independent_bilinear_oracle():
    photo = np.random.default_rng(8).integers(0, 256, (31, 47, 3), dtype=np.uint8)
    grid = backward_map(analysis_identity(), photo.shape[:2])
    before = photo.copy()
    image, valid = render_raw(photo, grid, (39, 57))
    coordinates = sample_grid(grid, uv_lattice((39, 57)))
    expected, supported = bilinear_samples(photo.astype(np.float32) / 255, coordinates)
    expected[~supported] = 1
    np.testing.assert_array_equal(valid, supported)
    np.testing.assert_array_equal(image, expected.astype(np.float32))
    np.testing.assert_array_equal(photo, before)


@pytest.mark.parametrize("legacy", [False, True])
def test_weights_only_complete_strict_loader_for_both_formats(tmp_path, legacy):
    model = torch.nn.Linear(3, 2)
    state = {"module." + key: value for key, value in model.state_dict().items()}
    path = tmp_path / "state.pt"
    torch.save(state, path, _use_new_zipfile_serialization=not legacy)
    other = torch.nn.Linear(3, 2)
    receipt = load_strict(other, path, sha256(path), "module.")
    assert receipt["strict_state_tensors"] == 2
    for actual, expected in zip(other.parameters(), model.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_loader_rejects_changed_hash_partial_states_and_mixed_prefixes(tmp_path):
    model = torch.nn.Linear(3, 2)
    path = tmp_path / "state.pt"
    torch.save({"module.weight": model.weight.detach()}, path)
    with pytest.raises(ValueError, match="hash"):
        load_strict(model, path, "0" * 64, "module.")

    with pytest.raises(RuntimeError, match="Missing key"):
        load_strict(model, path, sha256(path), "module.")

    torch.save({"weight": model.weight.detach()}, path)
    with pytest.raises(ValueError, match="prefix"):
        load_strict(model, path, sha256(path), "module.")


def test_legacy_metadata_scanner_rejects_unsafe_global_without_execution(tmp_path):
    path = tmp_path / "unsafe-metadata.pt"
    path.write_bytes(b"cos\nsystem\n." + b"N." * 4)
    with pytest.raises(ValueError, match="Unsafe legacy globals"):
        inspect_checkpoint(path)


def test_device_local_positional_encoding_runs_on_cpu():
    result = PositionEmbeddingSine(128, normalize=True)(
        torch.ones((1, 36, 36), dtype=torch.bool)
    )
    assert result.device.type == "cpu" and result.shape == (1, 256, 36, 36)
    assert torch.isfinite(result).all()


def test_published_states_load_completely_and_real_synthetic_forward():
    if not Path("artifacts/raw-v4-geotr/models/geotr.pth").exists():
        pytest.skip("Optional isolated official GeoTr checkpoint not acquired")

    predictor = GeoTrPredictor(device="cpu")
    assert predictor.receipts["geotr"]["strict_state_tensors"] == 329
    assert predictor.receipts["segmentation"]["strict_state_tensors"] == 798
    photo = np.full((41, 59, 3), 180, dtype=np.uint8)
    # Audit-only backend settings avoid this small VM's unavailable primitives.
    with (
        torch.backends.mkldnn.flags(enabled=False),
        torch.backends.nnpack.flags(enabled=False),
    ):
        result = predictor.predict_frame(photo)

    assert result["xy"].shape == (*MAP_HW, 2)
    assert np.isfinite(result["xy"]).all()
    assert result["diagnostics"]["generated_texture"] is False
    assert result["diagnostics"]["illumination_correction"] is False
