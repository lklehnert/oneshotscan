import numpy as np
import pytest
import torch

from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import file_hash
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.geometry.rgb_rectification import rectify_rgb
from oneshotscan.lighting.paired_data import (
    SCHEMA,
    LightingBatchOrder,
    PredictedLightingPairs,
    load_pair_manifest,
    validate_pair_arrays,
    validation_batches,
)
from oneshotscan.lighting.prepare_pairs import prepare_pair_arrays, save_pair


def predicted_pair(*, landscape=False):
    row, column = np.mgrid[:320, :320]
    texture = np.stack(
        (0.65 + 0.1 * (column % 7 == 0), 0.7 + row / 4000, 0.8 - column / 5000),
        axis=-1,
    ).astype(np.float32)
    illumination = np.full_like(texture, 0.6)
    photo = texture * illumination
    mask = np.zeros((320, 320), dtype=bool)
    height, width = (150, 230) if landscape else (230, 150)
    top, left = (320 - height) // 2, (320 - width) // 2
    mask[top : top + height, left : left + width] = True
    uv = GridSpec(9, 7).uv().reshape(9, 7, 2)
    xy = uv * [width - 1, height - 1] + [left, top]
    shape = np.concatenate((uv, np.zeros((9, 7, 1))), axis=-1)
    restored = rectify_rgb(photo, {"mask": mask}, {"xy": xy}, width / height)
    prediction = {
        "restoration": restored,
        "grid": {"xy": xy, "shape_canonical": shape},
        "roi": {"heatmap": mask.astype(np.float32) * 0.4, "positive_floor": 1e-4},
    }
    reference = {
        "target_rgb": 0.97 * texture,
        "illumination_rgb": illumination,
        "support": mask.copy(),
        "scope": "known numerical composition fixture",
    }
    return photo, prediction, reference


def prepared_arrays(*, landscape=False):
    photo, prediction, reference = predicted_pair(landscape=landscape)
    arrays, receipt = prepare_pair_arrays(photo, prediction, reference)
    return arrays, receipt


def cache_manifest(tmp_path, *, rejected=True):
    samples = []

    for split, landscape in (("train", False), ("train", True), ("validation", False)):
        arrays, receipt = prepared_arrays(landscape=landscape)
        identifier = f"{split}-fixture-{len(samples)}"
        relative = f"pairs/{identifier}.npz"
        path = tmp_path / relative
        size = save_pair(path, arrays, 64 * 1024**2)
        samples.append(
            {
                "id": identifier,
                "capture_id": identifier,
                "geometry_id": identifier,
                "split": split,
                "status": "ok",
                "path": relative,
                "sha256": file_hash(path),
                "bytes": size,
                **receipt,
            }
        )

    if rejected:
        samples.append(
            {
                "id": "validation-rejected-fixture",
                "capture_id": "rejected-fixture",
                "geometry_id": "rejected-fixture",
                "split": "validation",
                "status": "rejected_upstream",
                "reason": "intentional geometry rejection fixture",
            }
        )

    payload = {
        "schema": SCHEMA,
        "complete": True,
        "configuration": {
            "capture_inputs": ["unmarked RGB photograph"],
            "training_sources": ["uvdoc-raw"],
            "ground_truth_in_conditioning_inputs": False,
        },
        "samples": samples,
    }
    path = tmp_path / "manifest.json"
    write_json(path, payload)
    return path, payload


@pytest.mark.parametrize("landscape", [False, True])
def test_pairs_keep_predicted_inputs_independent_from_reference_labels(landscape):
    photo, prediction, reference = predicted_pair(landscape=landscape)
    original = photo.copy()
    first, receipt = prepare_pair_arrays(photo, prediction, reference)
    alternative = {**reference, "target_rgb": reference["target_rgb"] * 0.8}
    second, _ = prepare_pair_arrays(photo, prediction, alternative)

    for name in ("original_rgb", "image", "scan_valid", "geometry", "roi"):
        np.testing.assert_array_equal(first[name], second[name])

    np.testing.assert_array_equal(photo, original)
    np.testing.assert_array_equal(first["original_rgb"], original)
    assert not np.array_equal(first["target"], second["target"])
    assert receipt["work_hw"] == ([224, 320] if landscape else [320, 224])
    assert np.all(first["roi"][first["scan_valid"]] > 0)
    assert np.all(first["roi"][~first["scan_valid"]] == 0)
    assert receipt["supervised_pixels"] >= 64
    assert not receipt["geometry"]["metric_3d_reconstruction"]


def test_pairs_reject_invalid_roi_and_missing_supervision():
    arrays, receipt = prepared_arrays()
    arrays["roi"][arrays["scan_valid"]] = 0

    with pytest.raises(ValueError, match="positive inside"):
        validate_pair_arrays(arrays, receipt["work_hw"])

    arrays, receipt = prepared_arrays()
    arrays["supervision_valid"][:] = False

    with pytest.raises(ValueError, match="at least 64"):
        validate_pair_arrays(arrays, receipt["work_hw"])


def test_pair_manifest_tracks_failures_and_rejects_changes_or_geometry_leakage(
    tmp_path,
):
    path, payload = cache_manifest(tmp_path)
    loaded = load_pair_manifest(path)
    assert len(loaded["samples"]) == 4
    dataset = PredictedLightingPairs(path, "validation")
    assert len(dataset) == 1
    assert len(dataset.rejected) == 1
    sample = dataset[0]
    assert sample["original_rgb"].shape == (3, 320, 320)
    assert sample["geometry"].shape == (8, 320, 224)
    assert sample["roi"].shape == (1, 320, 224)
    assert sample["scan_valid"].dtype == torch.bool
    assert sample["valid"].dtype == torch.bool
    payload["samples"][2]["geometry_id"] = payload["samples"][0]["geometry_id"]
    write_json(path, payload)

    with pytest.raises(ValueError, match="disjoint geometries"):
        load_pair_manifest(path)

    payload["samples"][2]["geometry_id"] = "validation-restored"
    payload["samples"][0]["sha256"] = "changed"
    write_json(path, payload)

    with pytest.raises(ValueError, match="changed"):
        load_pair_manifest(path)


def test_exposure_augmentation_is_replayable_and_keeps_targets_fixed(tmp_path):
    path, _ = cache_manifest(tmp_path)
    first = PredictedLightingPairs(path, "train", seed=71)
    second = PredictedLightingPairs(path, "train", seed=71)
    original = PredictedLightingPairs(path, "train", augment=False)[0]
    sample = first[0]
    repeated = second[0]

    for name, value in sample.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, repeated[name], rtol=0, atol=0)

    torch.testing.assert_close(sample["target"], original["target"], rtol=0, atol=0)
    assert not torch.equal(sample["original_rgb"], original["original_rgb"])
    assert sample["valid"].sum() >= 64
    assert all(len(indices) == 1 for indices in validation_batches(first, batch_size=2))


def test_bucket_order_recovery_keeps_orientations_and_exact_query_sequence():
    entries = [{"work_hw": shape} for shape in [[320, 224]] * 3 + [[224, 320]] * 2]
    order = LightingBatchOrder(entries, 2, 43)

    for _ in range(5):
        indices = order.next_indices()
        assert len({tuple(entries[index]["work_hw"]) for index in indices}) == 1

    state = order.state_dict()
    expected = [order.next_indices() for _ in range(15)]
    restored = LightingBatchOrder(entries, 2, 999)
    restored.load_state_dict(state)
    assert [restored.next_indices() for _ in range(15)] == expected
    changed = LightingBatchOrder(entries[:-1], 2, 43)

    with pytest.raises(ValueError, match="changed"):
        changed.load_state_dict(state)


def test_cache_storage_budget_never_leaves_an_unapproved_large_pair(tmp_path):
    arrays, _ = prepared_arrays()
    path = tmp_path / "pair.npz"

    with pytest.raises(ValueError, match="storage budget"):
        save_pair(path, arrays, 1)

    assert not path.exists()
    assert not path.with_suffix(".tmp").exists()
    assert save_pair(path, arrays, 64 * 1024**2) > 1

    with pytest.raises(FileExistsError, match="overwrite"):
        save_pair(path, arrays, 64 * 1024**2)


def test_preparation_calls_geometry_with_only_photo_and_retains_rejection(
    tmp_path, monkeypatch
):
    import oneshotscan.lighting.prepare_pairs as module

    photo, prediction, reference = predicted_pair()
    received = []
    installed = []

    class Pages:
        def __init__(self, manifest, split, root):
            self.frame_receipts = [{"id": split + "-fixture", "source_hw": [320, 320]}]
            self.entries = [
                {"id": split + "-fixture", "geometry_id": split + "-geometry"}
            ]

            if split == "validation":
                self.entries.append({"id": "rejected", "geometry_id": "rejected"})

        def composition(self, index, *, return_reference):
            image = photo.copy()

            if index == 1:
                image[0, 0, 0] = 0.123

            return image, None, None, reference

    class Scanner:
        def __init__(self, assets, *, device):
            installed.append(assets)
            self.hashes = {"grid": "numerical conditioning fixture"}

        def scan(self, image):
            received.append(image)

            if image[0, 0, 0] == np.float32(0.123):
                raise ValueError("intentional failed geometry fixture")

            return prediction

    monkeypatch.setattr(module, "CaptureRGBPages", Pages)
    monkeypatch.setattr(module, "GeometryScanner", Scanner)
    manifest = tmp_path / "source.json"
    manifest.write_text("{}")
    output = tmp_path / "pairs"
    result = module.prepare_lighting_pairs(
        manifest,
        tmp_path,
        output,
        device="cpu",
        train_variants=1,
        model_directory=tmp_path,
    )
    assert len(installed) == 1
    assert set(vars(installed[0])) == {"boundary", "aspect", "grid", "roi"}
    assert result["samples"] == 3
    assert result["accepted"] == 2
    assert result["rejected_or_unavailable"] == 1
    assert len(received) == 3
    assert all(
        isinstance(image, np.ndarray) and image.shape == (320, 320, 3)
        for image in received
    )
    payload = load_pair_manifest(output / "manifest.json")
    assert not payload["configuration"]["ground_truth_in_conditioning_inputs"]
    assert payload["configuration"]["capture_inputs"] == ["unmarked RGB photograph"]


def test_storage_encoding_bounds_every_float_field_error(tmp_path):
    arrays, _ = prepared_arrays()
    path = tmp_path / "compact-pair.npz"
    save_pair(path, arrays, 64 * 1024**2)

    with np.load(path, allow_pickle=False) as stored:
        for name, expected in arrays.items():
            actual = stored[name]

            if np.issubdtype(expected.dtype, np.floating):
                assert np.abs(actual.astype(np.float32) - expected).max() <= 1e-3
            else:
                np.testing.assert_array_equal(actual, expected)

        assert stored["original_rgb"].dtype == np.float16
        assert stored["scan_valid"].dtype == np.bool_
