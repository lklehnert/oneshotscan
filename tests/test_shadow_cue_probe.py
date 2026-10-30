from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from oneshotscan.data.io import read_rgb, write_rgb
from oneshotscan.evaluation import shadow_cue_probe as probe
from oneshotscan.geometry.cast_shadows import cast_shadow_evidence


def blank_page_fixture():
    photo = np.full((128, 160, 3), 0.6, dtype=np.float32)
    photo[25:105, 30:135] = 0.9
    x, y = np.meshgrid(np.linspace(30, 134, 9), np.linspace(25, 104, 11))
    return photo, np.stack((x, y), axis=-1)


def test_no_shadow_cues_keep_full_grid_distance_penalties():
    photo, xy = blank_page_fixture()
    evidence = cast_shadow_evidence(photo, contour_nodes=128)
    record, distances = probe.post_inference_diagnostic(evidence, xy, photo.shape[:2])
    assert record["mapping_error_measured"] is False
    assert record["shadow_correspondence_correctness_measured"] is False
    assert record["full_boundary_within_two_px_of_selected_page_point_fraction"] == 0
    assert record["selected_pairs_nearest_material_side_counts"] == {
        "top": 0,
        "right": 0,
        "bottom": 0,
        "left": 0,
    }
    np.testing.assert_allclose(distances, np.hypot(128, 160))
    assert len(distances) == 177 * 121


def test_scoring_does_not_modify_rgb_selected_evidence_or_labels():
    photo, xy = blank_page_fixture()
    evidence = cast_shadow_evidence(photo, contour_nodes=128)
    original_points = evidence.page_points.copy()
    original_labels = xy.copy()
    probe.post_inference_diagnostic(evidence, xy, photo.shape[:2])
    np.testing.assert_array_equal(evidence.page_points, original_points)
    np.testing.assert_array_equal(xy, original_labels)


def test_annotation_boundary_scoring_densifies_without_extrapolating():
    _, xy = blank_page_fixture()
    boundary, side_indices = probe.dense_label_boundary(xy)
    assert len(boundary) == len(side_indices)
    assert set(side_indices) == {0, 1, 2, 3}
    assert bool((boundary >= [30, 25]).all())
    assert bool((boundary <= [134, 104]).all())
    step = np.linalg.norm(boundary - np.roll(boundary, 1, axis=0), axis=-1)
    assert step.max() <= 0.25 + 1e-10


def test_native_example_export_keeps_dimensions_and_shared_input_pixels(tmp_path):
    photo, _ = blank_page_fixture()
    evidence = cast_shadow_evidence(photo, contour_nodes=128)
    reference = tmp_path / "reference"
    probe.save_example(reference, "08_00010_1", photo, evidence)
    output = tmp_path / "new"
    result = probe.save_example(
        output, "08_00010_1", photo, evidence, reference_gallery=reference
    )
    assert result["native_hw"] == [128, 160]
    assert result["image_resizing_for_export"] is False
    assert result["input_pixels_identical_to_earlier_gallery"] is True
    assert read_rgb(output / "08_00010_1-actual-score-locations.png").shape == (
        128,
        160,
        3,
    )

    altered = read_rgb(reference / "08_00010_1-input.png")
    altered[0, 0] = 0
    write_rgb(reference / "08_00010_1-input.png", altered)

    with pytest.raises(ValueError, match="Shared-case input pixels differ"):
        probe.save_example(
            tmp_path / "different",
            "08_00010_1",
            photo,
            evidence,
            reference_gallery=reference,
        )


def test_mocked_all_failure_protocol_retains_all_126_captures(tmp_path, monkeypatch):
    photo = np.full((64, 80, 3), 0.5, dtype=np.float32)
    x, y = np.meshgrid(np.linspace(15, 65, 5), np.linspace(10, 55, 7))
    xy = np.stack((x, y), axis=-1)
    manifest = tmp_path / "mock-manifest.json"
    manifest.write_text("{}")
    original_hash = probe.file_hash

    class MockPages:
        def __init__(self, path, split):
            assert Path(path) == manifest
            assert split == "validation"
            self.entries = [
                {"id": f"mock-unit-fixture-{index}"} for index in range(126)
            ]

        def __len__(self):
            return len(self.entries)

    def composition(pages, index, native_root, *, isotropic_augmentation):
        assert isotropic_augmentation is True
        return photo, np.ones(photo.shape[:2]), xy, {"mock_fixture": index}

    def checked_hash(path):
        return probe.MANIFEST_SHA256 if Path(path) == manifest else original_hash(path)

    monkeypatch.setattr(probe, "RGBPages", MockPages)
    monkeypatch.setattr(probe, "native_validation_composition", composition)
    monkeypatch.setattr(probe, "file_hash", checked_hash)
    report = probe.screen(manifest, tmp_path, tmp_path / "unit-output")
    assert report["captures"] == 126
    assert report["captures_without_selected_associations"] == 126
    assert report["page_not_found"] == 126
    assert report["qualifying_scanner_result"] is False
    assert report["mapping_error_measured"] is False
    assert report["summary"]["boundary_candidate_fraction"]["maximum"] == 0
    assert len(report["records"]) == 126


def test_screen_uses_real_native_rgb_compositor_without_camera_data(
    tmp_path, monkeypatch
):
    photo = np.full((96, 64, 3), 0.7, dtype=np.float32)
    capture_id = probe.COMMON_IDS[0]
    photo_path = tmp_path / f"{capture_id}.png"
    write_rgb(photo_path, photo)
    manifest = tmp_path / "contract-manifest.json"
    manifest.write_text("{}")
    original_hash = probe.file_hash
    x, y = np.meshgrid(np.linspace(90, 230, 7), np.linspace(70, 250, 9))
    xy = np.stack((x, y), axis=-1)
    pages = SimpleNamespace(
        split="validation",
        entries=[
            {
                "id": capture_id if index == 0 else f"unselected-{index}",
                "source_dataset": "uvdoc-raw",
                "source_rgb_sha256": original_hash(photo_path),
            }
            for index in range(126)
        ],
        samples=[{"xy": xy}] * 126,
        texture_pixels=[np.full((32, 24, 3), 0.8, dtype=np.float32)],
        textures=[{"sha256": "unit-test-texture"}],
    )

    # Keep the real compositor and detector; only replace on-disk dataset loading.
    class Dataset:
        entries = pages.entries
        samples = pages.samples
        texture_pixels = pages.texture_pixels
        textures = pages.textures
        split = pages.split

        def __len__(self):
            return 126

    def checked_hash(path):
        if Path(path) == manifest:
            return probe.MANIFEST_SHA256

        return original_hash(path)

    def load_dataset(path, split):
        assert Path(path) == manifest
        assert split == "validation"
        return Dataset()

    monkeypatch.setattr(probe, "RGBPages", load_dataset)
    monkeypatch.setattr(probe, "file_hash", checked_hash)
    report = probe.screen(
        manifest, tmp_path, tmp_path / "real-api-output", common_only=True
    )
    assert report["captures"] == 1
    assert report["fixed_complete_126"] is False
    assert report["records"][0]["id"] == capture_id
    assert report["records"][0]["composition"]["isotropic_augmentation"] is True
    assert report["records"][0]["composition"]["source_rgb_hw"] == [96, 64]
    assert report["qualifying_scanner_result"] is False
