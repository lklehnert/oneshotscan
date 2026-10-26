from dataclasses import replace
from pathlib import Path
import shutil

import numpy as np
import pytest

from oneshotscan.markers.local_pitch import dense_pitch_targets


def curved_lattice():
    row, column = np.meshgrid(np.arange(11), np.arange(13), indexing="ij")
    dense = np.stack((3 * column + 0.05 * column**3, 2 * row + 0.1 * row**2), axis=-1)
    rows = np.array([2, 5, 8])
    columns = np.array([2, 6, 10])
    coarse = dense[np.ix_(rows, columns)].reshape(-1, 2)
    return dense, rows, columns, coarse


def test_dense_derivatives_have_local_not_coarse_endpoint_semantics_and_xy_scale():
    dense, rows, columns, coarse = curved_lattice()
    targets, valid = dense_pitch_targets(
        dense, rows, columns, coarse, (100, 200), (200, 100)
    )
    vectors = targets.reshape(3, 3, 2, 2)
    expected_right = (3 + 0.05 * (3 * columns**2 + 1)) * 4 * 0.5
    expected_down = (2 + 0.2 * rows) * 3 * 2

    np.testing.assert_allclose(vectors[:, :, 0, 0], np.tile(expected_right, (3, 1)))
    np.testing.assert_allclose(
        vectors[:, :, 1, 1], np.tile(expected_down[:, None], (1, 3))
    )
    np.testing.assert_array_equal(vectors[:, :, 0, 1], 0)
    np.testing.assert_array_equal(vectors[:, :, 1, 0], 0)
    assert valid.all()
    secant = (coarse.reshape(3, 3, 2)[0, 1] - coarse[0]) * [0.5, 2]
    assert not np.allclose(vectors[0, 0, 0], secant)


def test_dense_derivatives_validate_alignment_and_mask_missing_support():
    dense, rows, columns, coarse = curved_lattice()
    damaged = dense.copy()
    damaged[rows[0], columns[0] + 1] = np.nan
    targets, valid = dense_pitch_targets(
        damaged, rows, columns, coarse, (100, 100), (100, 100)
    )

    assert np.isfinite(targets).all()
    assert not valid[0, 0]
    assert valid[0, 1]

    with pytest.raises(ValueError, match="disagree"):
        dense_pitch_targets(dense, rows, columns, coarse + 1, (100, 100), (100, 100))

    with pytest.raises(ValueError, match="interior"):
        dense_pitch_targets(dense, rows, columns + 0.5, coarse, (100, 100), (100, 100))


def model_config():
    from oneshotscan.markers.model import DetectorConfig

    return DetectorConfig(
        rows=2,
        cols=3,
        image_size=64,
        feature_channels=8,
        context_dilations=(1, 2),
        architecture="pyramid",
        topology_output="local-pitch",
    )


def test_local_pitch_requires_dense_targets_and_backpropagates_without_secant_loss():
    torch = pytest.importorskip("torch")

    from oneshotscan.markers.losses import detector_loss, make_targets
    from oneshotscan.markers.model import TinyGridDetector, decode_torch

    config = model_config()
    model = TinyGridDetector(config)
    xy = torch.tensor(
        [[[10, 10], [30, 10], [50, 10], [10, 50], [30, 50], [50, 50]]]
    ).float()
    visible = torch.ones(1, 6, dtype=torch.bool)
    vectors = torch.tensor([8.0, 0.0, 0.0, 12.0]).expand(1, 6, 4)
    mask = torch.ones(1, 6, 2, dtype=torch.bool)
    mask[0, 0, 0] = False

    with pytest.raises(ValueError, match="requires"):
        make_targets(xy, visible, config)

    target = make_targets(
        xy, visible, config, neighbor_targets=vectors, neighbor_mask=mask
    )
    output = model(torch.rand(1, 3, 64, 64))
    loss, components = detector_loss(output, target, config)
    loss.backward()

    assert components["neighbor_consistency"] == 0.0
    assert components["topology"] > 0.0
    assert torch.isfinite(model.topology_head.weight.grad).all()
    assert model.topology_head.weight.grad.abs().sum() > 0
    assert output[3].shape == (1, 6, 4)
    torch.testing.assert_close(
        decode_torch(output, config)["neighbors_px"], output[3] * 64
    )
    torch.testing.assert_close(target["neighbors"], vectors / 64)
    assert not target["neighbor_mask"][0, 0, 0]
    assert target["neighbor_mask"][0, -1].all()

    with pytest.raises(ValueError, match="overrides"):
        make_targets(
            xy,
            visible,
            replace(config, topology_output="global"),
            neighbor_targets=vectors,
            neighbor_mask=mask,
        )


def test_global_checkpoint_migration_preserves_backbone_and_averages_only_topology(
    tmp_path,
):
    torch = pytest.importorskip("torch")

    from oneshotscan.markers.model import (
        TinyGridDetector,
        load_checkpoint,
        save_checkpoint,
    )
    from oneshotscan.markers.train import initialize_local_pitch

    config = model_config()
    initial = TinyGridDetector(replace(config, topology_output="global"))
    model = TinyGridDetector(config)
    initialize_local_pitch(model, initial)

    for name, value in initial.state_dict().items():
        if not name.startswith("topology_head."):
            torch.testing.assert_close(model.state_dict()[name], value)

    expected_weight = initial.topology_head.weight.reshape(6, 4, 8).mean(0)
    torch.testing.assert_close(model.topology_head.weight[:, :, 0, 0], expected_weight)
    torch.testing.assert_close(
        model.topology_head.bias, initial.topology_head.bias.reshape(6, 4).mean(0)
    )
    checkpoint = tmp_path / "local.pt"
    save_checkpoint(checkpoint, model, {})
    recovered, _ = load_checkpoint(checkpoint)

    assert recovered.config.topology_output == "local-pitch"
    torch.testing.assert_close(
        recovered.topology_head.weight, model.topology_head.weight
    )


def test_local_pitch_dataset_uses_actual_uvdoc_dense_labels_and_photo_preserves_them(
    tmp_path,
):
    pytest.importorskip("torch")

    from oneshotscan.data.io import read_manifest, write_json
    from oneshotscan.markers.train import GridDataset

    project = Path(__file__).resolve().parents[1]
    manifest = project / "data/uvdoc-coded-development-512/manifest.json"

    if not manifest.is_file():
        pytest.skip("Real UVDoc dense development labels are not installed")

    entry = next(
        entry for entry in read_manifest(manifest) if entry["split"] == "train"
    )
    shutil.copyfile(manifest.parent / entry["path"], tmp_path / "capture.npz")
    annotation_root = tmp_path / "dense_annotations"
    annotation_root.mkdir()
    annotation_path = annotation_root / (entry["id"] + ".npz")
    shutil.copyfile(
        manifest.parent / "dense_annotations" / annotation_path.name, annotation_path
    )
    subset = tmp_path / "manifest.json"
    write_json(
        subset, {"schema_version": 1, "samples": [{**entry, "path": "capture.npz"}]}
    )
    config = replace(model_config(), rows=9, cols=7, image_size=512)
    clean = GridDataset(subset, "train", config)[0]
    photo = GridDataset(
        subset, "train", config, augmentation_seed=42, augmentation_kind="photometric"
    )[0]

    np.testing.assert_array_equal(clean["neighbor_targets"], photo["neighbor_targets"])
    np.testing.assert_array_equal(clean["neighbor_mask"], photo["neighbor_mask"])
    assert clean["neighbor_mask"].all()
    assert not np.array_equal(clean["image"], photo["image"])

    with pytest.raises(ValueError, match="photometric"):
        GridDataset(subset, "train", config, augmentation_seed=42)

    annotation_path.unlink()

    with pytest.raises(FileNotFoundError):
        GridDataset(subset, "train", config)


def test_local_pitch_keeps_boundary_derivatives_instead_of_copying_global_endpoints():
    from oneshotscan.geometry.grid import GridSpec
    from oneshotscan.markers.marker_graph import _material_directions

    spec = GridSpec(2, 3)
    coarse = spec.uv() * 100
    neighbors = np.tile([20.0, 0, 0, 30.0], (6, 1))
    neighbors[-1] = [12.0, 1.0, 2.0, 18.0]
    directions = _material_directions(
        coarse,
        neighbors,
        spec,
        np.array([2, 5]),
        np.array([2, 4, 6]),
        neighbors_are_local=True,
    )

    np.testing.assert_allclose(directions[-1], [[2 / 3, 6], [6, 0.5]])


def test_local_pitch_onnx_and_integer_tflite_match_the_four_output_contract(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tensorflow")

    from oneshotscan.markers.export import (
        TFLiteRunner,
        export_onnx,
        export_tflite,
        validate_onnx,
    )
    from oneshotscan.markers.model import TinyGridDetector

    config = model_config()
    model = TinyGridDetector(config).eval()
    rng = np.random.default_rng(4)
    images = [rng.random((1, 64, 64, 3), dtype=np.float32) for _ in range(4)]
    onnx = tmp_path / "local.onnx"
    export_onnx(model, onnx)
    parity = validate_onnx(model, onnx, images[:2])
    integer = tmp_path / "local.tflite"
    report = export_tflite(model, integer, images)
    prediction = TFLiteRunner(integer).predict(images[0][0], config)

    assert max(parity["max_absolute_errors"].values()) < 2e-4
    assert report["graph_audit"]["float_tensor_count"] == 0
    assert report["graph_audit"]["integer_io"]
    assert prediction["neighbors_px"].shape == (6, 2, 2)
    assert prediction["neighbor_semantics"] == "local-pitch"


def test_local_pitch_rejects_incompatible_architectures_and_cli_exposes_mode():
    pytest.importorskip("torch")

    from oneshotscan.cli import parser
    from oneshotscan.markers.model import DetectorConfig

    with pytest.raises(ValueError, match="pyramid"):
        DetectorConfig(topology_output="local-pitch")

    with pytest.raises(ValueError, match="pyramid"):
        replace(model_config(), use_topology=False)

    args = parser().parse_args(
        [
            "train",
            "--manifest",
            "unused",
            "--output",
            "unused",
            "--architecture",
            "pyramid",
            "--topology-output",
            "local-pitch",
        ]
    )

    assert args.topology_output == "local-pitch"


def test_json_dilation_lists_compare_identically_to_tuple_configurations():
    pytest.importorskip("torch")

    from oneshotscan.markers.model import DetectorConfig

    original = DetectorConfig(architecture="pyramid", feature_channels=128)
    restored = DetectorConfig(
        **{**original.to_dict(), "context_dilations": [1, 2, 4, 8, 16, 32]}
    )

    assert restored == original
    assert restored.to_dict() == original.to_dict()
    assert isinstance(restored.context_dilations, tuple)
