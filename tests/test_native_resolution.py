from dataclasses import replace
from pathlib import Path
import shutil

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oneshotscan.markers.augmentation import fixed_validation_exposure
from oneshotscan.cli import parser
from oneshotscan.data.io import load_sample, read_manifest, read_rgb, write_json
from oneshotscan.geometry.grid import resize_points
from oneshotscan.markers.input_encoding import prepare_detector_image
from oneshotscan.markers.losses import detector_loss, make_targets
from oneshotscan.markers.model import DetectorConfig, TinyGridDetector
from oneshotscan.markers.train import (
    GridDataset,
    TrainingConfig,
    backward_detector_batches,
    evaluate_detector,
)


def config(size=64):
    return DetectorConfig(
        rows=2,
        cols=2,
        image_size=size,
        feature_channels=8,
        context_dilations=(1, 2),
        architecture="pyramid",
    )


@pytest.fixture
def actual_uvdoc_subset(tmp_path):
    project = Path(__file__).resolve().parents[1]
    source = project / "data/uvdoc-coded-development-512/manifest.json"

    if not source.is_file():
        pytest.skip("Actual UVDoc development captures are not installed")

    entries = read_manifest(source)
    selected = [
        next(entry for entry in entries if entry["split"] == split)
        for split in ("train", "validation")
    ]
    native_root = tmp_path / "native/samples/uv"
    native_root.mkdir(parents=True)
    copied = []

    for entry in selected:
        name = entry["id"] + ".npz"
        shutil.copyfile(source.parent / entry["path"], tmp_path / name)
        native_name = entry["id"] + ".png"
        shutil.copyfile(
            source.parent / "native/samples/uv" / native_name,
            native_root / native_name,
        )
        copied.append({**entry, "path": name})

    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"schema_version": 1, "samples": copied})
    return manifest, copied


@pytest.mark.parametrize("size", [512, 768, 1200])
def test_native_loader_preserves_real_detail_and_metric_label_frame(
    actual_uvdoc_subset, size
):
    manifest, entries = actual_uvdoc_subset
    entry = next(entry for entry in entries if entry["split"] == "validation")
    stored = load_sample(manifest.parent / entry["path"])
    native = read_rgb(manifest.parent / "native/samples/uv" / (entry["id"] + ".png"))
    model_config = DetectorConfig(image_size=size, architecture="pyramid")
    dataset = GridDataset(manifest, "validation", model_config, native_input=True)
    sample = dataset.samples[0]
    batch = dataset[0]
    expected = prepare_detector_image(native, size)

    np.testing.assert_array_equal(sample.image, expected)
    np.testing.assert_array_equal(batch["image"].numpy().transpose(1, 2, 0), expected)
    np.testing.assert_allclose(
        sample.xy, resize_points(stored.xy, stored.image.shape[:2], (size, size))
    )
    np.testing.assert_allclose(batch["confidence_scale_xy"], [512 / size] * 2)
    assert sample.metric_hw == (512, 512)
    assert not np.array_equal(expected, prepare_detector_image(stored.image, size))


def test_native_evaluation_uses_a_common_frame_and_common_blur(actual_uvdoc_subset):
    manifest, _ = actual_uvdoc_subset

    for size in (512, 1200):
        model_config = DetectorConfig(image_size=size, architecture="pyramid")
        dataset = GridDataset(
            manifest,
            "validation",
            model_config,
            native_input=True,
            degraded_validation=True,
        )
        original = dataset.samples[0]
        received = []

        def predictor(image):
            received.append(image.copy())
            return {
                "xy": original.xy + [size / 512, 0],
                "confidence": np.ones(model_config.spec.count),
            }

        report = evaluate_detector(
            TinyGridDetector(model_config), dataset, predictor=predictor
        )
        expected = fixed_validation_exposure(
            original.image, spatial_scale_xy=(size / 512, size / 512)
        )

        np.testing.assert_array_equal(received[0], expected)
        np.testing.assert_array_equal(
            dataset[0]["image"].numpy().transpose(1, 2, 0), expected
        )
        assert report["summary"]["metric_frame"] == "stored_sample_pixels"
        assert report["summary"]["raw_visible_p95_px"] == pytest.approx(1.0)
        assert report["summary"]["visible_recall_at_tolerance"] == 1.0


def test_native_augmentation_draws_do_not_depend_on_resized_noise_array_size(
    actual_uvdoc_subset, monkeypatch
):
    import oneshotscan.markers.train as training

    manifest, _ = actual_uvdoc_subset
    draws = []

    def photometry_spy(image, rng, *, spatial_scale_xy):
        gain = rng.uniform(0.8, 1.2)
        rng.normal(size=image.shape[:2])
        draws.append((gain, np.asarray(spatial_scale_xy).copy()))
        return np.clip(image * gain, 0, 1).astype(np.float32)

    monkeypatch.setattr(training, "augment_photometry", photometry_spy)

    for size in (512, 1200):
        dataset = GridDataset(
            manifest,
            "train",
            DetectorConfig(image_size=size, architecture="pyramid"),
            native_input=True,
            augmentation_seed=59,
            augmentation_kind="photometric",
        )
        dataset[0]
        dataset[0]

    assert draws[0][0] == draws[2][0]
    assert draws[1][0] == draws[3][0]
    np.testing.assert_allclose(draws[0][1], [1, 1])
    np.testing.assert_allclose(draws[2][1], [1200 / 512] * 2)


def test_missing_native_pixels_fail_instead_of_upscaling_stored_images(
    actual_uvdoc_subset,
):
    manifest, entries = actual_uvdoc_subset
    identifier = next(entry["id"] for entry in entries if entry["split"] == "train")
    (manifest.parent / "native/samples/uv" / (identifier + ".png")).unlink()

    with pytest.raises(FileNotFoundError, match="Native marker image is required"):
        GridDataset(
            manifest,
            "train",
            DetectorConfig(architecture="pyramid"),
            native_input=True,
        )


def test_accumulation_weights_a_short_final_microbatch_by_example_count():
    torch.manual_seed(123)
    full = TinyGridDetector(config()).eval()
    accumulated = TinyGridDetector(config()).eval()
    accumulated.load_state_dict(full.state_dict())
    xy = torch.tensor(
        [[[12.0, 12.0], [48.0, 12.0], [12.0, 48.0], [48.0, 48.0]]]
    ).repeat(3, 1, 1)
    batch = {
        "image": torch.rand(3, 3, 64, 64),
        "xy": xy,
        "visible": torch.ones(3, 4, dtype=torch.bool),
        "confidence_scale_xy": torch.ones(3, 2),
    }
    expected = backward_detector_batches(full, [batch], device=torch.device("cpu"))
    microbatches = [
        {key: value[part] for key, value in batch.items()}
        for part in (slice(0, 2), slice(2, 3))
    ]
    actual = backward_detector_batches(
        accumulated, microbatches, device=torch.device("cpu")
    )

    for (name, first), (other_name, second) in zip(
        full.named_parameters(), accumulated.named_parameters(), strict=True
    ):
        assert name == other_name

        if first.grad is not None:
            torch.testing.assert_close(first.grad, second.grad, rtol=2e-4, atol=2e-5)

    for key, value in expected.items():
        assert actual[key] == pytest.approx(value, rel=2e-5, abs=2e-6)

    with pytest.raises(ValueError, match="nonempty microbatches"):
        backward_detector_batches(full, [], device=torch.device("cpu"))


def test_confidence_success_uses_reference_pixels_at_higher_input_resolution():
    model_config = config()
    truth = torch.tensor([[[10.0, 10.0], [44.0, 10.0], [10.0, 44.0], [44.0, 44.0]]])
    visible = torch.ones(1, 4, dtype=torch.bool)
    target = make_targets(truth, visible, model_config)
    shifted = make_targets(truth + torch.tensor([6.0, 0.0]), visible, model_config)
    cells = model_config.head_size**2
    heatmap = torch.full((1, 4, cells), -20.0)
    heatmap.scatter_(-1, shifted["flat_index"][..., None], 20.0)
    offsets = torch.zeros(1, 2, cells)
    offsets.scatter_(
        -1,
        shifted["flat_index"][:, None].expand(-1, 2, -1),
        shifted["offset"].transpose(1, 2),
    )
    output = (
        heatmap.reshape(1, 4, model_config.head_size, model_config.head_size),
        offsets.reshape(1, 2, model_config.head_size, model_config.head_size),
        torch.full((1, 4), 2.0),
        torch.zeros(1, 4, 4),
    )
    _, unscaled = detector_loss(output, target, model_config)
    _, scaled = detector_loss(
        output, target, model_config, confidence_scale_xy=torch.full((1, 2), 0.5)
    )

    assert unscaled["confidence_bce"] > 2.0
    assert scaled["confidence_bce"] < 0.2

    with pytest.raises(ValueError, match="positive finite batch xy"):
        detector_loss(
            output, target, model_config, confidence_scale_xy=torch.zeros(1, 2)
        )


def test_native_resolution_and_accumulation_are_explicit_opt_in_options():
    defaults = TrainingConfig()
    arguments = parser().parse_args(
        [
            "train",
            "--manifest",
            "unused",
            "--output",
            "unused",
            "--native-input",
            "--accumulation-steps",
            "4",
            "--initial-checkpoint",
            "unused.pt",
            "--allow-resolution-change",
            "--image-size",
            "1200",
        ]
    )

    assert not defaults.native_input and defaults.accumulation_steps == 1
    assert not defaults.allow_resolution_change
    assert arguments.native_input and arguments.allow_resolution_change
    assert arguments.accumulation_steps == 4 and arguments.image_size == 1200

    with pytest.raises(ValueError, match="requires native input"):
        TrainingConfig(allow_resolution_change=True, initial_checkpoint="unused.pt")

    with pytest.raises(ValueError, match="positive"):
        TrainingConfig(accumulation_steps=0)

    with pytest.raises(ValueError, match="positive integer"):
        TrainingConfig(accumulation_steps=1.5)

    with pytest.raises(ValueError, match="photometric-only"):
        TrainingConfig(native_input=True, augment=True)


def test_blur_scales_are_explicit_and_preserve_the_legacy_condition():
    image = np.random.default_rng(19).random((64, 64, 3), dtype=np.float32)
    expected = np.clip(cv2.GaussianBlur(image, (0, 0), 0.35) * 0.75 + 0.03, 0, 1)

    np.testing.assert_array_equal(fixed_validation_exposure(image), expected)

    with pytest.raises(ValueError, match="positive xy"):
        fixed_validation_exposure(image, spatial_scale_xy=(0, 1))


def test_resolution_transfer_keeps_weights_and_regenerates_coordinate_buffers():
    initial = TinyGridDetector(config()).eval()
    larger = TinyGridDetector(replace(config(), image_size=128)).eval()
    larger.load_state_dict(initial.state_dict(), strict=True)

    assert larger.coordinates.shape == (1, 2, 32, 32)
    assert initial.coordinates.shape == (1, 2, 16, 16)
    assert larger(torch.rand(1, 3, 128, 128))[0].shape == (1, 4, 32, 32)
    assert sum(p.numel() for p in initial.parameters()) == sum(
        p.numel() for p in larger.parameters()
    )
