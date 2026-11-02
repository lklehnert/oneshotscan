"""Training-only selection, fine labels and immutable RGB reuse."""

import hashlib
import json

import cv2
import numpy as np
import pytest

from oneshotscan.data.fixed_training import canonical_target
from oneshotscan.data.source_graph_data import (
    SCHEMA,
    graph_arrays,
    load_training_data,
    replay_composition,
    selected_rows,
)
from oneshotscan.evaluation.photo_geometry import sample_grid, unit_lattice
from oneshotscan.geometry.source_graph import SourceGraphConfig
from oneshotscan.geometry.source_regions import pixel_coordinates, source_overview


def records():
    output = []

    for source in ("doc3d", "uvdoc-raw"):
        for capture in range(6):
            for view in range(2):
                output.append(
                    {
                        "row": len(output),
                        "id": f"{source}-{capture}",
                        "view": view,
                        "source_dataset": source,
                    }
                )

    return output


def test_fixed_selection_is_balanced_distinct_seeded_and_training_only():
    selected = selected_rows(records(), fixed_eight=True, seed=13)
    assert selected == selected_rows(records(), fixed_eight=True, seed=13)
    assert len(selected) == len({entry["id"] for entry in selected}) == 8
    assert all(entry["view"] == 0 for entry in selected)
    assert sum(entry["source_dataset"] == "doc3d" for entry in selected) == 4
    assert selected != selected_rows(records(), fixed_eight=True, seed=17)


def test_full_selection_keeps_both_authorized_sources_and_requested_views():
    assert len(selected_rows(records(), views=1)) == 12
    assert len(selected_rows(records(), views=2)) == 24
    unavailable = [entry for entry in records() if entry["source_dataset"] == "doc3d"]

    with pytest.raises(ValueError, match="Both authorized"):
        selected_rows(unavailable)


def test_source_graph_labels_follow_an_exact_affine_page_and_keep_fine_targets():
    image = np.full((64, 64, 3), 0.2, dtype=np.float32)
    image[8:56, 12:52] = 0.9
    uv = unit_lattice((9, 7))
    xy = uv * [40, 48] + [12, 8]
    config = SourceGraphConfig(image_edge=64, region_size=8)
    arrays = graph_arrays(image, xy, image.shape[:2], np.log(1.2), config)
    node_pixels = pixel_coordinates(arrays["points"], image.shape[:2])
    expected_uv = (node_pixels - [12, 8]) / [40, 48]
    np.testing.assert_allclose(arrays["uv"], expected_uv, atol=1e-6)
    assert arrays["reference_xy"].shape == (9, 7, 2)
    assert arrays["neighbors"].dtype == np.uint16
    assert arrays["faces"].dtype == np.uint16
    assert 0 < arrays["foreground"].mean() < 1


def replay_fixture():
    uv = unit_lattice((9, 7))
    photo = np.full((64, 64, 3), 0.5, dtype=np.float32)
    photo[8:56, 12:52] = 0.9
    xy = uv * [40, 48] + [12, 8]
    xyz = np.concatenate((uv * [1.2, 1], np.zeros((*uv.shape[:2], 1))), axis=-1)
    canonical, aspect = canonical_target(xy, xyz)
    target = cv2.resize(canonical, (25, 33), interpolation=cv2.INTER_LINEAR)
    target = target.reshape(-1, 2).astype(np.float32) / 63
    encoded = np.rint(source_overview(photo) * 255).astype(np.uint8)
    arrays = {
        "images": encoded.transpose(2, 0, 1)[None],
        "targets": target[None].astype(np.float32),
        "log_aspect": np.array([np.log(aspect)], dtype=np.float32),
    }
    row = {
        "row": 0,
        "composed_analysis_rgb_sha256": hashlib.sha256(photo.tobytes()).hexdigest(),
    }
    report = {"identity": {"seed": 71}}

    class Pages:
        samples = [{"xyz": xyz}]

        def composition(self, index, *, isotropic_augmentation=False):
            assert index == 0 and isotropic_augmentation is True
            return photo, np.zeros(photo.shape[:2]), xy

    return Pages(), row, report, arrays, canonical


def test_fine_composition_replay_reuses_exact_cached_rgb_and_aspect():
    pages, row, report, arrays, canonical = replay_fixture()
    image, fine, image_hw, aspect = replay_composition(pages, 0, row, report, arrays)
    np.testing.assert_array_equal(image, arrays["images"][0].transpose(1, 2, 0))
    np.testing.assert_array_equal(fine, canonical)
    assert image_hw == (64, 64)
    assert np.isclose(aspect, arrays["log_aspect"][0])


def test_coarse_cache_verification_does_not_replace_fine_edge_labels():
    pages, row, report, arrays, canonical = replay_fixture()
    _, fine, _, _ = replay_composition(pages, 0, row, report, arrays)
    exact_sites = sample_grid(canonical, unit_lattice((33, 25))) / 63
    historical = arrays["targets"][0].reshape(33, 25, 2)
    assert not np.allclose(exact_sites, historical, atol=1e-5)
    np.testing.assert_array_equal(fine[[0, -1]], canonical[[0, -1]])


@pytest.mark.parametrize("corruption", ["composition", "image", "geometry", "aspect"])
def test_composition_replay_rejects_changed_inputs(corruption):
    pages, row, report, arrays, _ = replay_fixture()

    if corruption == "composition":
        row["composed_analysis_rgb_sha256"] = "0" * 64
    elif corruption == "image":
        arrays["images"][0, 0, 0, 0] += 1
    elif corruption == "geometry":
        arrays["targets"] += 0.01
    else:
        arrays["log_aspect"] += 0.1

    with pytest.raises(ValueError):
        replay_composition(pages, 0, row, report, arrays)


def test_loader_rejects_graph_path_escape_before_access(monkeypatch, tmp_path):
    import oneshotscan.data.source_graph_data as implementation

    cache = tmp_path / "rgb-cache"
    cache.mkdir()
    cache_report = cache / "report.json"
    cache_report.write_text("{}")
    report = {
        "complete": True,
        "identity": {
            "schema": SCHEMA,
            "rgb_cache": {
                "path": str(cache),
                "report_sha256": hashlib.sha256(cache_report.read_bytes()).hexdigest(),
            },
        },
        "records": [{"graph": {"path": "../outside.npz", "sha256": "0" * 64}}],
    }
    output = tmp_path / "graphs"
    output.mkdir()
    (output / "report.json").write_text(json.dumps(report))
    monkeypatch.setattr(
        implementation, "load_cache", lambda path: ({}, {"images": None})
    )

    with pytest.raises(ValueError, match="local named files"):
        load_training_data(output)
