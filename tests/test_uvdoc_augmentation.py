import json

import numpy as np
import pytest

from oneshotscan.markers.augmentation import augment_capture
from oneshotscan.data.io import write_json
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.data.remote_zip import UVDOC_RAW_URL
from oneshotscan.data.uvdoc import create_protocol, interior_lattice, read_protocol


def test_uvdoc_interior_lattice_excludes_remapped_boundary_targets():
    rows, columns = interior_lattice(GridSpec(9, 7))

    np.testing.assert_array_equal(rows, np.arange(9) * 10 + 4)
    np.testing.assert_array_equal(columns, np.arange(7) * 9 + 3)
    assert 0 < rows[0] < rows[-1] < 88
    assert 0 < columns[0] < columns[-1] < 60

    with pytest.raises(ValueError, match="strictly inside"):
        interior_lattice(GridSpec(89, 61))


def test_uvdoc_protocol_locks_sessions_and_groups_cameras(tmp_path):
    index_path = tmp_path / "index.json"
    protocol_path = tmp_path / "protocol.json"
    identifiers = ["00_00000_1", "00_00000_2", "08_00000_1", "12_00000_1"]
    write_json(
        index_path,
        {
            "receipt": {"etag": '"1"', "archive_bytes": 1000},
            "members": [
                {"name": f"UVDoc_raw/samples/grid2d/{identifier}.mat"}
                for identifier in identifiers
            ],
        },
    )
    created = create_protocol(index_path, protocol_path)
    protocol, development = read_protocol(protocol_path, ("train", "validation"))

    assert created == protocol
    assert protocol["url"] == UVDOC_RAW_URL
    assert protocol["counts"] == {"train": 2, "validation": 1, "test": 1}
    assert len(development) == 3
    assert development[0]["geometry_id"] == development[1]["geometry_id"]
    assert all(sample["session"] != "12" for sample in development)

    with pytest.raises(FileExistsError, match="frozen"):
        create_protocol(index_path, protocol_path)

    protocol["samples"][0]["split"] = "test"
    write_json(protocol_path, protocol)

    with pytest.raises(ValueError, match="frozen"):
        read_protocol(protocol_path, ("train",))


def test_uvdoc_protocol_rejects_path_injection(tmp_path):
    from oneshotscan.data.uvdoc import SESSION_SPLITS

    protocol_path = tmp_path / "protocol.json"
    write_json(
        protocol_path,
        {
            "schema_version": 1,
            "url": UVDOC_RAW_URL,
            "session_splits": SESSION_SPLITS,
            "samples": [{"id": "../../injected"}],
        },
    )

    with pytest.raises(ValueError, match="Unsafe"):
        read_protocol(protocol_path, ("train",))


def test_augmentation_is_deterministic_and_does_not_modify_input():
    image = np.full((64, 64, 3), 0.4, dtype=np.float32)
    xy = GridSpec(3, 3).uv() * 63
    visible = np.ones(9, dtype=bool)
    first = augment_capture(image, xy, visible, np.random.default_rng(42))
    second = augment_capture(image, xy, visible, np.random.default_rng(42))

    for left, right in zip(first, second, strict=True):
        np.testing.assert_array_equal(left, right)

    np.testing.assert_array_equal(image, np.full_like(image, 0.4))
    np.testing.assert_array_equal(xy, GridSpec(3, 3).uv() * 63)
    np.testing.assert_array_equal(visible, True)
    assert first[0].dtype == np.float32
    assert first[0].min() >= 0 and first[0].max() <= 1
    assert not np.array_equal(first[1], xy)


def test_augmentation_never_promotes_an_invisible_target():
    image = np.zeros((64, 64, 3), dtype=np.float32)
    xy = GridSpec(3, 3).uv() * 63
    visible = np.zeros(9, dtype=bool)

    for seed in range(10):
        _, coordinates, augmented_visible = augment_capture(
            image, xy, visible, np.random.default_rng(seed)
        )
        assert not augmented_visible.any()
        assert np.isfinite(coordinates).all()


def test_range_groups_exclude_unselected_test_content_and_other_modalities():
    import io
    import zipfile

    from oneshotscan.data.uvdoc import selected_range_groups

    destination = io.BytesIO()
    selected = {
        "UVDoc_raw/samples/uv/00_00000_1.png",
        "UVDoc_raw/samples/uv/08_00000_1.png",
    }

    with zipfile.ZipFile(destination, "w") as archive:
        archive.writestr("UVDoc_raw/samples/uv/00_00000_1.png", b"first")
        archive.writestr("__MACOSX/UVDoc_raw/samples/uv/._00_00000_1.png", b"metadata")
        archive.writestr("UVDoc_raw/samples/uv/12_00000_1.png", b"LOCKED")
        archive.writestr("UVDoc_raw/samples/depth/08_00000_1.mat", b"UNNEEDED")
        archive.writestr("UVDoc_raw/samples/uv/08_00000_1.png", b"second")

    with zipfile.ZipFile(io.BytesIO(destination.getvalue())) as archive:
        groups = selected_range_groups(archive, selected)
        locked_start = archive.getinfo(
            "UVDoc_raw/samples/uv/12_00000_1.png"
        ).header_offset
        assert len(groups) == 2
        assert groups[0][1] == locked_start
        assert set(name for _, _, names in groups for name in names) == selected

        for forbidden in [
            "UVDoc_raw/samples/uv/12_00000_1.png",
            "UVDoc_raw/samples/depth/08_00000_1.mat",
        ]:
            start = archive.getinfo(forbidden).header_offset
            assert all(not left <= start < right for left, right, _ in groups)


def test_uvdoc_resize_preserves_range_at_saturated_sensor_pixels():
    from oneshotscan.geometry.resample import as_float_image
    from oneshotscan.data.uvdoc import resize_capture_rgb

    image = np.zeros((1920, 1080, 3), dtype=np.float32)
    image[:, :, 2] = 1.0
    resized = resize_capture_rgb(image, 512)

    assert resized.shape == (512, 512, 3)
    assert resized.min() == 0.0
    assert resized.max() == 1.0
    np.testing.assert_array_equal(as_float_image(resized), resized)


def test_photometric_augmentation_is_deterministic_and_leaves_geometry_unchanged():
    from oneshotscan.markers.augmentation import augment_photometry

    image = np.linspace(0, 1, 64 * 64 * 3, dtype=np.float32).reshape(64, 64, 3)
    original = image.copy()
    first = augment_photometry(image, np.random.default_rng(42))
    second = augment_photometry(image, np.random.default_rng(42))

    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(image, original)
    assert first.dtype == np.float32
    assert first.min() >= 0 and first.max() <= 1
    assert not np.array_equal(first, original)


def test_photometric_training_options_and_validation_guards_are_explicit():
    pytest.importorskip("torch")

    from oneshotscan.cli import parser
    from oneshotscan.markers.model import DetectorConfig
    from oneshotscan.markers.train import GridDataset, TrainingConfig

    config = TrainingConfig(
        photometric_augment=True, selection_metric="worst_photometric_p95_px"
    )
    arguments = parser().parse_args(
        [
            "train",
            "--manifest",
            "unused",
            "--output",
            "unused",
            "--photometric-augment",
            "--selection-metric",
            "worst_photometric_p95_px",
        ]
    )

    assert config.photometric_augment
    assert arguments.photometric_augment

    with pytest.raises(ValueError, match="not both"):
        TrainingConfig(augment=True, photometric_augment=True)

    with pytest.raises(ValueError, match="validation-only"):
        GridDataset("unused", "train", DetectorConfig(), degraded_validation=True)

    with pytest.raises(ValueError, match="restricted"):
        GridDataset(
            "unused",
            "validation",
            DetectorConfig(),
            augmentation_seed=7,
            augmentation_kind="photometric",
        )


def test_photometric_dataset_preserves_actual_uvdoc_targets(tmp_path):
    from pathlib import Path
    import shutil

    pytest.importorskip("torch")

    from oneshotscan.data.io import read_manifest
    from oneshotscan.markers.model import DetectorConfig
    from oneshotscan.markers.train import GridDataset

    project = Path(__file__).resolve().parents[1]
    manifest = project / "data/uvdoc-coded-development-512/manifest.json"

    if not manifest.is_file():
        pytest.skip("Real coded UVDoc training captures are not installed")

    entry = next(
        entry for entry in read_manifest(manifest) if entry["split"] == "train"
    )
    destination = tmp_path / "capture.npz"
    shutil.copyfile(manifest.parent / entry["path"], destination)
    subset = tmp_path / "manifest.json"
    write_json(
        subset,
        {"schema_version": 1, "samples": [{**entry, "path": destination.name}]},
    )
    model_config = DetectorConfig(architecture="pyramid", feature_channels=128)
    clean = GridDataset(subset, "train", model_config)[0]
    augmented = GridDataset(
        subset,
        "train",
        model_config,
        augmentation_seed=42,
        augmentation_kind="photometric",
    )[0]

    np.testing.assert_array_equal(clean["xy"], augmented["xy"])
    np.testing.assert_array_equal(clean["visible"], augmented["visible"])
    assert not np.array_equal(clean["image"], augmented["image"])


def test_evaluator_predictor_receives_the_fixed_degraded_validation_pixels(tmp_path):
    from pathlib import Path
    import shutil

    pytest.importorskip("torch")

    from oneshotscan.markers.augmentation import fixed_validation_exposure
    from oneshotscan.data.io import read_manifest
    from oneshotscan.markers.model import DetectorConfig, TinyGridDetector
    from oneshotscan.markers.train import GridDataset, evaluate_detector

    project = Path(__file__).resolve().parents[1]
    manifest = project / "data/uvdoc-coded-development-512/manifest.json"

    if not manifest.is_file():
        pytest.skip("Real UVDoc validation captures are not installed")

    entry = next(
        entry for entry in read_manifest(manifest) if entry["split"] == "validation"
    )
    destination = tmp_path / "capture.npz"
    shutil.copyfile(manifest.parent / entry["path"], destination)
    subset = tmp_path / "manifest.json"
    write_json(
        subset,
        {"schema_version": 1, "samples": [{**entry, "path": destination.name}]},
    )
    config = DetectorConfig(architecture="pyramid", feature_channels=8)
    dataset = GridDataset(subset, "validation", config, degraded_validation=True)
    original = dataset.samples[0]
    original_image = original.image.copy()
    received = []

    def predictor(image):
        received.append(image.copy())
        return {"xy": original.xy.copy(), "confidence": np.ones(config.spec.count)}

    evaluate_detector(TinyGridDetector(config), dataset, predictor=predictor)

    assert len(received) == 1
    assert not np.array_equal(received[0], original_image)
    np.testing.assert_array_equal(
        received[0], fixed_validation_exposure(original_image)
    )
    np.testing.assert_array_equal(dataset.samples[0].image, original_image)
    np.testing.assert_array_equal(
        dataset[0]["image"].numpy().transpose(1, 2, 0), received[0]
    )
