import json

import cv2
import numpy as np
import pytest

from oneshotscan.data.rgb_data import file_hash
from oneshotscan.geometry.content_retrieval import (
    TrainingContentLibrary,
    fit_content_registration,
    sift_features,
)


def test_registration_recovers_full_affine_page_with_outliers():
    v, u = np.meshgrid(
        np.linspace(0.03, 0.97, 8), np.linspace(0.03, 0.97, 7), indexing="ij"
    )
    material = np.stack((u, v), axis=-1).reshape(-1, 2)
    linear = np.array([[310, 15], [-12, 410]])
    source = material @ linear.T + [80, 55]
    source[::11] += [160, -90]
    result = fit_content_registration(
        material, source, (600, 500), 0.7, template_id="training-page"
    )
    gv, gu = np.meshgrid(np.linspace(0, 1, 89), np.linspace(0, 1, 61), indexing="ij")
    expected = np.stack((gu, gv), axis=-1) @ linear.T + [80, 55]
    np.testing.assert_allclose(result.mapping, expected, atol=1e-5)
    assert result.material_hull_area > 0.8
    assert len(result.inlier_source_xy) < len(material)
    assert result.aspect == 0.7


def test_small_matched_fragment_cannot_stand_for_the_whole_page():
    rng = np.random.default_rng(17)
    material = 0.2 + 0.1 * rng.random((40, 2))
    source = material * [400, 500] + [25, 30]

    with pytest.raises(ValueError, match="cover enough"):
        fit_content_registration(
            material, source, (600, 500), 0.7, template_id="fragment"
        )


def test_collinear_content_matches_are_rejected():
    axis = np.linspace(0, 1, 30)
    material = np.column_stack((axis, axis))

    with pytest.raises(ValueError):
        fit_content_registration(
            material, material * 400, (500, 500), 1, template_id="degenerate"
        )


def printed_fixture():
    image = np.full((384, 288, 3), 245, dtype=np.uint8)
    rng = np.random.default_rng(112)

    for row in range(13):
        letters = "".join(rng.choice(list("ABCDEFGHIJKLMNPQRSTUVWXYZ23456789"), 24))
        cv2.putText(
            image,
            letters,
            (10, 24 + 27 * row),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (20, 25, 30),
            1,
            cv2.LINE_AA,
        )

    return image


def library_fixture(tmp_path):
    photo = printed_fixture()
    points, descriptors = sift_features(photo, maximum_edge=384, maximum_features=256)
    coordinates = points / [photo.shape[1] - 1, photo.shape[0] - 1]
    path = tmp_path / "features.npz"
    np.savez_compressed(
        path,
        descriptors=descriptors,
        material_uv=coordinates,
        template_index=np.zeros(len(points), dtype=np.int32),
    )
    report = {
        "schema": "oneshotscan-training-content-library-v1",
        "complete": True,
        "validation_templates_indexed": 0,
        "training_captures": 1,
        "features_sha256": file_hash(path),
        "templates": [
            {"id": "training-only", "split": "train", "log_aspect": np.log(0.75)}
        ],
    }
    (tmp_path / "library.json").write_text(json.dumps(report))
    return photo, report


def test_known_training_content_is_retrieved_from_rgb_without_a_query_template(
    tmp_path,
):
    photo, _ = library_fixture(tmp_path)
    library = TrainingContentLibrary(tmp_path)
    result = library.register(photo)
    gv, gu = np.meshgrid(np.linspace(0, 1, 89), np.linspace(0, 1, 61), indexing="ij")
    expected = np.stack((gu * 287, gv * 383), axis=-1)
    np.testing.assert_allclose(result.mapping, expected, atol=0.03)
    assert result.template_id == "training-only"


def test_unknown_blank_content_is_rejected_instead_of_returning_a_default_map(tmp_path):
    _, _ = library_fixture(tmp_path)
    library = TrainingContentLibrary(tmp_path)

    with pytest.raises(ValueError, match="too few"):
        library.register(np.full((480, 640, 3), 0.8, dtype=np.float32))


def test_held_out_template_declaration_is_rejected(tmp_path):
    _, report = library_fixture(tmp_path)
    report["templates"][0]["split"] = "validation"
    (tmp_path / "library.json").write_text(json.dumps(report))

    with pytest.raises(ValueError, match="malformed"):
        TrainingContentLibrary(tmp_path)


def test_changed_descriptor_archive_is_rejected(tmp_path):
    _, _ = library_fixture(tmp_path)

    with (tmp_path / "features.npz").open("ab") as handle:
        handle.write(b"changed")

    with pytest.raises(ValueError, match="identity"):
        TrainingContentLibrary(tmp_path)


def test_complete_scanner_replays_source_pixels_and_retains_illumination(tmp_path):
    from oneshotscan.geometry.resample import resample_bilinear_tiled
    from oneshotscan.pipeline.content_retrieval_scanner import ContentRetrievalScanner

    photo, _ = library_fixture(tmp_path)
    scanner = ContentRetrievalScanner(tmp_path, maximum_output_edge=512)
    result = scanner.scan(photo)
    restoration = result["restoration"]
    replay = resample_bilinear_tiled(photo, restoration.backward)
    np.testing.assert_array_equal(replay.image, restoration.result.image)
    assert restoration.illumination.shape == replay.image.shape
    assert restoration.corrected.shape == replay.image.shape
    assert result["diagnostics"]["uses_learned_weights"] is False
    assert result["diagnostics"]["geometry_annotation_access"] is False
    assert scanner.receipt["validation_templates_indexed"] == 0
    assert len(result["diagnostics"]["source_cue_xy"]) >= 24

    with pytest.raises(TypeError):
        scanner.scan(photo, intrinsics=np.eye(3))
