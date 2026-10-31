"""Training-only annotation conventions, strict resume and RGB scanner replay."""

import hashlib
import json

import cv2
import numpy as np
import pytest
import torch

from oneshotscan.data.fourier_data import (
    FOURIER_COORDINATES,
    canonical_training_target,
    load_training_pages,
    select_training_captures,
)
from oneshotscan.geometry.fourier_operator import (
    FourierGeometry,
    FourierGeometryConfig,
    load_fourier_geometry,
    save_fourier_geometry,
)
from oneshotscan.geometry.fourier_training import geometry_loss, learning_rate, train
from oneshotscan.geometry.resample import resample_bilinear_tiled
from oneshotscan.pipeline.fourier_scanner import FourierGeometryScanner


def tiny_config():
    return FourierGeometryConfig(
        input_edge=64,
        patch_size=4,
        width=4,
        modes=2,
        layers=1,
        padding=2,
        grid_hw=(9, 7),
    )


@pytest.fixture(autouse=True)
def restore_determinism():
    previous = torch.are_deterministic_algorithms_enabled()

    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous)


def training_entries():
    return [
        {
            "id": f"train-{index}",
            "split": "train",
            "source_dataset": "doc3d" if index < 4 else "uvdoc-raw",
            "geometry_id": (
                "doc3d-conservative-training-group"
                if index < 4
                else f"uvdoc-geometry-{index}"
            ),
        }
        for index in range(8)
    ]


class SyntheticTrainingPages:
    def __init__(self, manifest, split, seed):
        assert split == "train"
        self.entries = training_entries()
        self.rng = np.random.default_rng(seed)
        self.input_hw = (64, 80)
        v, u = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 7), indexing="ij")
        xyz = np.stack((0.21 * u, 0.297 * v, np.zeros_like(u)), axis=-1)
        self.xy = np.stack((10 + 60 * u, 7 + 48 * v), axis=-1)
        self.samples = [{"xyz": xyz.copy()} for _ in self.entries]

    def composition(self, index, *, isotropic_augmentation):
        assert isotropic_augmentation is True
        offset = self.rng.uniform(-2, 2, size=2)
        v, u = np.meshgrid(np.linspace(0, 1, 64), np.linspace(0, 1, 80), indexing="ij")
        photo = np.stack(
            (0.1 + 0.75 * u, 0.1 + 0.75 * v, 0.4 + 0.02 * index + np.zeros_like(u)),
            axis=-1,
        )
        photo = np.clip(photo + offset[0] * 0.01, 0, 1).astype(np.float32)
        return photo, np.ones(self.input_hw, dtype=bool), self.xy + offset


@pytest.fixture
def synthetic_manifest(tmp_path, monkeypatch):
    from oneshotscan.data import rgb_data

    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"synthetic_test": true}\n')
    payload = {
        "samples": training_entries()
        + [{"id": "development-only", "split": "validation"}],
        "input_hw": [64, 80],
    }
    monkeypatch.setattr(rgb_data, "load_rgb_manifest", lambda path: payload)
    monkeypatch.setattr(rgb_data, "RGBPages", SyntheticTrainingPages)
    return manifest


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_material_origin_gauge_and_pixel_centers_preserve_complete_affine_page(turns):
    v, u = np.meshgrid(np.linspace(0, 1, 7), np.linspace(0, 1, 11), indexing="ij")
    xy = np.stack((13 + 96 * u, 17 + 72 * v), axis=-1)
    xyz = np.stack((0.2 * u, 0.4 * v, np.zeros_like(u)), axis=-1)
    grid, ratio = canonical_training_target(
        np.rot90(xy, turns), np.rot90(xyz, turns), (120, 160), (9, 7)
    )
    decoded = np.moveaxis(grid, 0, -1) * [160, 120] - 0.5
    vv, uu = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 7), indexing="ij")
    expected = np.stack((13 + 96 * uu, 17 + 72 * vv), axis=-1)
    np.testing.assert_allclose(decoded, expected, atol=8e-6)
    assert np.exp(ratio) == pytest.approx(0.5)


def test_training_target_rejects_nonfinite_source_dimensions_and_collapsed_material():
    v, u = np.meshgrid(np.linspace(0, 1, 3), np.linspace(0, 1, 3), indexing="ij")
    xy = np.stack((10 + 20 * u, 10 + 20 * v), axis=-1)
    xyz = np.stack((u, v, np.zeros_like(u)), axis=-1)

    with pytest.raises(ValueError, match="Finite"):
        canonical_training_target(xy, xyz, (np.nan, 64))

    with pytest.raises(ValueError, match="positive"):
        canonical_training_target(xy, xyz * 0, (64, 64))


def test_training_selection_requires_unique_permitted_training_captures():
    entries = training_entries()
    indices = select_training_captures(entries, 23, fixed_eight=True)
    assert len(indices) == len(set(indices)) == 8
    assert len({entries[index]["geometry_id"] for index in indices[:4]}) == 1
    assert select_training_captures(entries, 23) == list(range(8))

    with pytest.raises(ValueError, match="Four distinct"):
        select_training_captures(entries[:7], 23, fixed_eight=True)

    entries[0]["split"] = "validation"

    with pytest.raises(ValueError, match="training captures"):
        select_training_captures(entries, 23)


def test_loader_records_actual_conservative_groups_and_no_development_inputs(
    synthetic_manifest,
):
    pages, provenance = load_training_pages(synthetic_manifest, 31, fixed_eight=True)
    assert len(pages.entries) == 8
    assert provenance["training_source_counts"] == {"doc3d": 4, "uvdoc-raw": 4}
    assert provenance["training_geometry_group_counts"] == {"doc3d": 1, "uvdoc-raw": 4}
    assert provenance["development_capture_count"] == 1
    assert provenance["coordinate_convention"] == FOURIER_COORDINATES
    assert "development-only" not in provenance["training_capture_ids"]


def test_loss_uses_prepared_source_scale_tail_and_every_perimeter_side():
    target = torch.zeros(1, 2, 5, 4)
    ratio = torch.zeros(1)
    zero, _, _ = geometry_loss(target, ratio, target, ratio, (64, 80))
    assert float(zero) == 0
    interior = target.clone()
    interior[0, 0, 2, 2] = 0.1
    inside_loss, _, distances = geometry_loss(interior, ratio, target, ratio, (64, 80))
    assert float(distances[0, 2, 2]) == pytest.approx(8)

    for y, x in ((0, 1), (4, 1), (2, 0), (2, 3)):
        boundary = target.clone()
        boundary[0, 0, y, x] = 0.1
        boundary_loss, _, _ = geometry_loss(boundary, ratio, target, ratio, (64, 80))
        assert boundary_loss > inside_loss

    aspect_loss, _, _ = geometry_loss(target, ratio + 0.1, target, ratio, (64, 80))
    assert float(aspect_loss) == pytest.approx(1)


def test_schedule_preserves_warmup_and_nonzero_final_rate():
    assert learning_rate(1, 25000, False) < learning_rate(500, 25000, False)
    assert learning_rate(500, 25000, False) == pytest.approx(3e-4)
    assert learning_rate(25000, 25000, False) == pytest.approx(3e-5)


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_actual_training_checkpoint_resume_is_bit_exact(
    synthetic_manifest,
    tmp_path,
    fixed,
    device,
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")

    options = dict(
        config=tiny_config(),
        steps=4,
        batch_size=2,
        seed=37,
        fixed_eight=fixed,
        device=device,
    )
    direct = tmp_path / "direct"
    segmented = tmp_path / "segmented"
    complete = train(synthetic_manifest, direct, **options)
    partial = train(synthetic_manifest, segmented, **options, segment_steps=2)
    assert partial["complete"] is False
    assert not (segmented / "geometry.pt").exists()
    resumed = train(synthetic_manifest, segmented, **options, resume=True)
    assert complete["complete"] is resumed["complete"] is True
    first, _ = load_fourier_geometry(direct / "geometry.pt")
    second, _ = load_fourier_geometry(segmented / "geometry.pt")

    for name, tensor in first.state_dict().items():
        torch.testing.assert_close(second.state_dict()[name], tensor, rtol=0, atol=0)

    identity = json.loads((direct / "identity.json").read_text())
    expected_hash = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()
    assert expected_hash == complete["identity_sha256"]
    assert complete["qualifies_native_accuracy"] is False
    assert len(resumed["hardware_segments"]) == 2


def test_resume_rejects_changed_hyperparameters_and_completed_trials(
    synthetic_manifest,
    tmp_path,
):
    output = tmp_path / "trial"
    options = dict(
        config=tiny_config(),
        steps=4,
        batch_size=2,
        seed=41,
        device="cpu",
        fixed_eight=True,
    )
    train(synthetic_manifest, output, **options, segment_steps=2)
    original = hashlib.sha256((output / "checkpoint.pt").read_bytes()).hexdigest()

    with pytest.raises(ValueError, match="identity changed"):
        train(synthetic_manifest, output, **dict(options, steps=5), resume=True)

    assert (
        hashlib.sha256((output / "checkpoint.pt").read_bytes()).hexdigest() == original
    )
    train(synthetic_manifest, output, **options, resume=True)

    with pytest.raises(ValueError, match="completed trial"):
        train(synthetic_manifest, output, **options, resume=True)


def test_rgb_only_scanner_decodes_native_centers_and_preserves_exact_replay(tmp_path):
    torch.manual_seed(43)
    model = FourierGeometry(tiny_config()).eval()
    checkpoint = tmp_path / "geometry.pt"
    save_fourier_geometry(
        model, checkpoint, {"training_sources": ["doc3d", "uvdoc-raw"]}
    )
    scanner = FourierGeometryScanner(checkpoint, maximum_output_edge=256)
    photo = np.random.default_rng(43).uniform(0.1, 0.9, (96, 128, 3)).astype(np.float32)
    result = scanner.scan(photo)
    replay = resample_bilinear_tiled(photo, result["restoration"].backward)
    np.testing.assert_array_equal(replay.image, result["restoration"].result.image)
    np.testing.assert_array_equal(replay.valid, result["restoration"].result.valid)
    analysis = cv2.resize(photo, (64, 64), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(np.ascontiguousarray(np.moveaxis(analysis, -1, 0)))[None]

    with torch.no_grad():
        grid, ratio = model(tensor)

    expected = grid.movedim(1, -1).numpy()[0] * [128, 96] - 0.5
    np.testing.assert_allclose(result["grid"]["xy"], expected, atol=2e-5)
    assert result["aspect"]["width_over_height"] == pytest.approx(float(ratio.exp()[0]))
    assert result["diagnostics"]["boundary_refitting_applied"] is False
    assert result["diagnostics"]["source_cue_xy"] == []
    assert result["diagnostics"]["timing_ms"]["geometry_total"] > 0
