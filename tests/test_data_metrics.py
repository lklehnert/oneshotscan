import numpy as np
import pytest
from scipy.io import savemat

from oneshotscan.data.io import (
    Sample,
    convert_annotation_coordinates,
    load_mat_array,
    load_sample,
    read_manifest,
    save_sample,
    subsample_indexed_grid,
    write_json,
)
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.evaluation.metrics import (
    detection_metrics,
    edit_distance,
    line_straightness,
    ms_ssim,
    ocr_metrics,
)


def test_canonical_sample_round_trip_without_pickle(tmp_path):
    spec = GridSpec(3, 3)
    image = np.random.default_rng(0).random((32, 32, 3), dtype=np.float32)
    sample = Sample(
        spec,
        image,
        image,
        spec.uv() * 31,
        np.ones(spec.count, dtype=bool),
        {"geometry_id": "shape-1", "mode": "material", "marker_input": True},
    )
    path = tmp_path / "sample.npz"
    save_sample(path, sample)
    recovered = load_sample(path)

    assert recovered.spec == spec
    np.testing.assert_allclose(recovered.image, image, atol=0.5 / 255 + 1e-7)
    np.testing.assert_allclose(recovered.xy, sample.xy)

    with pytest.raises(FileExistsError):
        save_sample(path, sample)


def manifest_entry(identifier, geometry, split, source="synthetic-strip"):
    return {
        "id": identifier,
        "geometry_id": geometry,
        "split": split,
        "path": identifier + ".npz",
        "source_dataset": source,
    }


def test_manifest_rejects_geometry_leakage_and_test_source_training(tmp_path):
    path = tmp_path / "manifest.json"
    entries = [
        manifest_entry("a", "same-shape", "train"),
        manifest_entry("b", "same-shape", "test"),
    ]
    write_json(path, {"schema_version": 1, "samples": entries})

    with pytest.raises(ValueError, match="leakage"):
        read_manifest(path, require_files=False)

    write_json(
        path,
        {
            "schema_version": 1,
            "samples": [manifest_entry("a", "1", "train", "docunet")],
        },
    )

    with pytest.raises(ValueError, match="test-only"):
        read_manifest(path, require_files=False)


def test_manifest_path_cannot_escape_dataset_root(tmp_path):
    entry = manifest_entry("a", "1", "test")
    entry["path"] = "../outside.npz"
    path = tmp_path / "manifest.json"
    write_json(path, {"schema_version": 1, "samples": [entry]})

    with pytest.raises(ValueError, match="inside"):
        read_manifest(path, require_files=False)


def test_coordinate_conventions_are_explicit_and_distinguishable():
    point = np.array([[1.0, 2.0]])
    zero = convert_annotation_coordinates(
        point, (10, 20), (10, 20), convention="zero-center"
    )
    one = convert_annotation_coordinates(
        point, (10, 20), (10, 20), convention="one-center"
    )
    edge = convert_annotation_coordinates(
        point, (10, 20), (10, 20), convention="pixel-edge"
    )

    np.testing.assert_array_equal(zero, [[1, 2]])
    np.testing.assert_array_equal(one, [[0, 1]])
    np.testing.assert_array_equal(edge, [[0.5, 1.5]])


def test_mat_loader_and_uvdoc_subsampling(tmp_path):
    source_spec = GridSpec(89, 61)
    values = source_spec.uv().reshape(89, 61, 2) * [640, 480]
    path = tmp_path / "grid.mat"
    savemat(path, {"grid2d": values})
    loaded = load_mat_array(path, "grid2d")
    selected, rows, columns = subsample_indexed_grid(loaded, GridSpec(9, 7))

    np.testing.assert_allclose(selected, GridSpec(9, 7).uv() * [640, 480])
    np.testing.assert_array_equal(rows, np.arange(0, 89, 11))
    np.testing.assert_array_equal(columns, np.arange(0, 61, 10))

    with pytest.raises(ValueError, match="existing markers"):
        subsample_indexed_grid(loaded, GridSpec(17, 13))


def test_detection_metrics_report_periodic_index_errors():
    spec = GridSpec(3, 3)
    target = spec.uv() * 100
    permuted = np.roll(target, 1, axis=0)
    result = detection_metrics(
        permuted, np.ones(spec.count), target, np.ones(spec.count, bool)
    )

    assert result["index_errors"] == spec.count
    assert result["index_error_rate_among_spatial_matches"] == 1.0
    assert result["visible_recall_at_tolerance"] == 0.0


def test_detection_metrics_count_rejections_and_false_confidence():
    target = np.array([[10, 10], [20, 20], [30, 30]], dtype=float)
    result = detection_metrics(
        target,
        np.array([1.0, 0.0, 1.0]),
        target,
        np.array([True, True, False]),
    )

    assert result["visible_recall_at_tolerance"] == 0.5
    assert result["precision_at_tolerance"] == 0.5
    assert result["brier_score"] == pytest.approx(2 / 3)
    assert result["occluded_coordinate_guess_rate"] == 1.0


def test_ocr_ed_is_edit_distance_not_a_line_metric():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("折り目", "折目") == 1
    assert ocr_metrics("abc", "adc")["character_error_rate"] == pytest.approx(1 / 3)
    assert ocr_metrics("", "text")["character_error_rate"] is None
    assert ocr_metrics("", "")["character_error_rate"] == 0.0


def test_line_straightness_uses_perpendicular_coordinate():
    line = np.c_[np.arange(10), np.full(10, 4)]

    assert line_straightness([line], "horizontal") == 0.0
    assert line_straightness([], "horizontal") is None


def test_ms_ssim_identity_and_change():
    rng = np.random.default_rng(4)
    image = rng.random((192, 192, 3))

    assert ms_ssim(image, image) == pytest.approx(1.0)
    assert ms_ssim(image, np.ones_like(image)) < 0.9

    with pytest.raises(ValueError, match="176"):
        ms_ssim(image[:64, :64], image[:64, :64])
