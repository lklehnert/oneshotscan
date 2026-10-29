import hashlib
import json

import numpy as np
from PIL import Image
import pytest
import torch

from oneshotscan.evaluation.coupling_capacity import (
    GRID_HW,
    evaluate_capacity,
    load_capacity_labels,
    material_queries,
    run_capacity_probe,
)
from oneshotscan.geometry.coupling_flow import AffineCouplingFlow, CouplingFlowConfig


@pytest.fixture
def training_manifest(tmp_path):
    row, column = np.meshgrid(
        np.linspace(2, 10, 9), np.linspace(2, 14, 7), indexing="ij"
    )
    xy = np.stack((column, row), axis=-1)
    entries = []

    for source in ("doc3d", "uvdoc-raw"):
        for split in ("train", "validation"):
            identifier = f"{source}-{split}"
            path = tmp_path / f"{identifier}.npz"
            np.savez(path, xy=xy, visible=np.ones((12, 16), dtype=bool))
            entries.append(
                {
                    "id": identifier,
                    "geometry_id": identifier,
                    "source_dataset": source,
                    "split": split,
                    "path": path.name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "native_rgb_hw": [36, 48],
                }
            )

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"samples": entries}))
    return manifest


def test_labels_use_only_training_geometries_and_exact_native_resize(training_manifest):
    labels, boxes, records = load_capacity_labels(training_manifest, per_source=1)
    repeated, repeated_boxes, repeated_records = load_capacity_labels(
        training_manifest, per_source=1
    )

    assert labels.shape == (2, *GRID_HW, 2)
    assert {record["source"] for record in records} == {"doc3d", "uvdoc-raw"}
    assert all(record["split"] == "train" for record in records)
    assert all("validation" not in record["id"] for record in records)
    torch.testing.assert_close(labels, repeated)
    torch.testing.assert_close(boxes, repeated_boxes)
    assert records == repeated_records

    expected = material_queries().reshape(1, *GRID_HW, 2).expand_as(labels)
    torch.testing.assert_close(labels, expected, atol=2e-7, rtol=0)


@pytest.mark.parametrize("shift", [0.0, 0.25])
def test_conservative_geometry_groups_keep_distinct_capture_labels(
    training_manifest, shift
):
    manifest = json.loads(training_manifest.read_text())

    for source in ("doc3d", "uvdoc-raw"):
        entry = next(
            item
            for item in manifest["samples"]
            if item["source_dataset"] == source and item["split"] == "train"
        )
        with np.load(training_manifest.parent / entry["path"]) as arrays:
            xy = arrays["xy"] + shift
            visible = arrays["visible"]

        path = training_manifest.parent / f"{source}-second.npz"
        np.savez(path, xy=xy, visible=visible)
        manifest["samples"].append(
            {
                **entry,
                "id": f"{source}-second",
                "path": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )

    training_manifest.write_text(json.dumps(manifest))

    if shift == 0:
        with pytest.raises(ValueError, match="repeat coordinate labels"):
            load_capacity_labels(training_manifest, per_source=2)
    else:
        labels, _, records = load_capacity_labels(training_manifest, per_source=2)
        assert len(labels) == len(records) == 4
        assert len({record["id"] for record in records}) == 4
        assert len({record["geometry_id"] for record in records}) == 2
        assert len({record["coordinate_label_sha256"] for record in records}) == 2


def prepare_native_index(training_manifest):
    manifest = json.loads(training_manifest.read_text())
    entry = next(
        item
        for item in manifest["samples"]
        if item["source_dataset"] == "doc3d" and item["split"] == "train"
    )
    del entry["native_rgb_hw"]
    image_path = training_manifest.parent / "original.png"
    Image.new("RGB", (48, 36), (100, 120, 140)).save(image_path)
    image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
    entry["source_sha256"] = {"image": image_hash}
    training_manifest.write_text(json.dumps(manifest))
    index_path = training_manifest.parent / "native-index.json"
    index_path.write_text(
        json.dumps(
            {
                "source_dataset": "doc3d",
                "samples": [
                    {"image": image_path.name, "source_sha256": {"img": image_hash}}
                ],
            }
        )
    )
    return index_path, image_path


@pytest.mark.parametrize("changed_image", [False, True])
def test_missing_dimensions_require_hash_matched_native_image(
    training_manifest, changed_image
):
    index_path, image_path = prepare_native_index(training_manifest)

    if changed_image:
        image_path.write_bytes(image_path.read_bytes() + b"changed")
        with pytest.raises(
            ValueError, match="differs from its prepared-label identity"
        ):
            load_capacity_labels(
                training_manifest, per_source=1, native_indexes=[index_path]
            )
    else:
        _, _, records = load_capacity_labels(
            training_manifest, per_source=1, native_indexes=[index_path]
        )
        doc3d = next(record for record in records if record["source"] == "doc3d")
        assert doc3d["native_hw"] == [36, 48]
        provenance = doc3d["native_dimensions_provenance"]
        assert provenance["kind"] == "hash_matched_original_image"
        assert (
            provenance["image_sha256"]
            == hashlib.sha256(image_path.read_bytes()).hexdigest()
        )


def test_missing_dimensions_without_index_are_rejected(training_manifest):
    prepare_native_index(training_manifest)

    with pytest.raises(ValueError, match="require a matching image index"):
        load_capacity_labels(training_manifest, per_source=1)


def test_changed_npz_is_rejected_before_fitting(training_manifest):
    path = training_manifest.parent / "doc3d-train.npz"
    path.write_bytes(path.read_bytes() + b"changed")

    with pytest.raises(ValueError, match="labels have changed"):
        load_capacity_labels(training_manifest, per_source=1)


def test_capacity_scores_retain_unsupported_predictions(training_manifest):
    labels, boxes, records = load_capacity_labels(training_manifest, per_source=1)
    config = CouplingFlowConfig(layers=4, knots=5, translation_limit=0.5)
    flow = AffineCouplingFlow(config)
    coefficients = torch.zeros(2, *config.parameter_shape)
    coefficients[:, :, 1] = 10
    summary, predicted, reference = evaluate_capacity(
        flow, coefficients, material_queries(), labels, boxes, records
    )

    assert predicted.shape == reference.shape == (2, *GRID_HW, 2)
    assert all(record["unsupported_points"] > 0 for record in summary["per_capture"])
    assert summary["guarded_native_px"]["maximum"] == pytest.approx(np.hypot(36, 48))


def test_capacity_scores_penalize_discrete_grid_rejections(training_manifest):
    labels, boxes, records = load_capacity_labels(training_manifest, per_source=1)

    def reflected_flow(coefficients, queries):
        return torch.stack((1 - queries[..., 0], queries[..., 1]), dim=-1).expand(
            2, -1, -1
        )

    summary, _, _ = evaluate_capacity(
        reflected_flow, None, material_queries(), labels, boxes, records
    )

    assert summary["raw_grid_rejected"] == 2
    assert summary["guarded_native_px"]["median"] == pytest.approx(np.hypot(36, 48))


@pytest.mark.parametrize("learning_rate", [0, float("nan"), True])
def test_capacity_probe_rejects_invalid_learning_rate_before_io(
    tmp_path, learning_rate
):
    with pytest.raises(ValueError, match="learning rate"):
        run_capacity_probe(
            tmp_path / "absent.json",
            tmp_path / "output",
            steps=1,
            learning_rate=learning_rate,
            device="cpu",
        )


def test_capacity_probe_smoke_preserves_diagnostic_scope_and_refuses_replay(
    training_manifest, tmp_path
):
    output = tmp_path / "capacity"
    deterministic = torch.are_deterministic_algorithms_enabled()
    threads = torch.get_num_threads()
    config = CouplingFlowConfig(layers=2, knots=5)

    try:
        with torch.random.fork_rng(devices=[]):
            report = run_capacity_probe(
                training_manifest,
                output,
                config=config,
                steps=1,
                per_source=1,
                device="cpu",
            )
    finally:
        torch.use_deterministic_algorithms(deterministic)
        torch.set_num_threads(threads)

    assert report["qualifies_end_to_end_target"] is False
    assert report["summary"]["captures"] == 2
    assert all(
        record["split"] == "train" for record in report["summary"]["per_capture"]
    )
    assert (output / "native-label-fit.npz").is_file()
    assert (output / "coefficients.pt").is_file()

    with pytest.raises(FileExistsError):
        run_capacity_probe(
            training_manifest, output, steps=1, per_source=1, device="cpu"
        )
