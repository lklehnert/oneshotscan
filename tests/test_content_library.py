import copy
import json

import numpy as np
import pytest

from oneshotscan.evaluation import content_library as implementation
from oneshotscan.geometry.content_retrieval import TrainingContentLibrary

from test_content_retrieval import printed_fixture


@pytest.fixture
def library_source(tmp_path, monkeypatch):
    payload = {
        "samples": [
            {"id": "doc", "split": "train", "source_dataset": "doc3d", "sha256": "a"},
            {
                "id": "uv",
                "split": "train",
                "source_dataset": "uvdoc-raw",
                "sha256": "b",
            },
            {
                "id": "heldout",
                "split": "validation",
                "source_dataset": "uvdoc-raw",
                "sha256": "c",
            },
        ]
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(payload))
    identity = implementation.stream_hash(manifest)
    report = {
        "identity": {
            "manifest_sha256": identity,
            "training_ids": ["doc", "uv"],
            "validation_ids": ["heldout"],
            "configuration": {"grid_hw": [5, 5], "analysis_edge": 384},
        },
        "training_validation_capture_overlap": 0,
        "training_captures_by_source": {"doc3d": 1, "uvdoc-raw": 1},
        "records": [
            {
                "row": 0,
                "id": "doc",
                "view": 0,
                "source_dataset": "doc3d",
                "prepared_sample_sha256": "a",
            },
            {
                "row": 1,
                "id": "uv",
                "view": 0,
                "source_dataset": "uvdoc-raw",
                "prepared_sample_sha256": "b",
            },
        ],
    }
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "report.json").write_text(json.dumps(report))
    image = printed_fixture()
    v, u = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 5), indexing="ij")
    field = np.stack((u, v), axis=-1).reshape(-1, 2)
    arrays = {
        "images": np.stack((image.transpose(2, 0, 1), image.transpose(2, 0, 1))),
        "targets": np.stack((field, field)),
        "log_aspect": np.full(2, np.log(0.75)),
    }
    monkeypatch.setattr(implementation, "MANIFEST_SHA256", identity)
    monkeypatch.setattr(implementation, "load_rgb_manifest", lambda path: payload)
    monkeypatch.setattr(implementation, "load_cache", lambda path: (report, arrays))
    return cache, manifest, report, payload, identity


def test_training_capture_coverage_and_zero_held_out_templates(
    library_source, tmp_path
):
    cache, manifest, report, payload, identity = library_source
    output = tmp_path / "library"
    result = implementation.prepare(cache, manifest, output, maximum_features=128)
    assert result["training_captures"] == 2
    assert result["validation_templates_indexed"] == 0
    assert {row["id"] for row in result["templates"]} == {"doc", "uv"}
    assert result["features"] > 24
    assert result["feature_storage_bytes"] < 192 * 1024**2
    TrainingContentLibrary(output)

    with pytest.raises(FileExistsError):
        implementation.prepare(cache, manifest, output)


@pytest.mark.parametrize("field", ["training_ids", "validation_ids", "manifest_sha256"])
def test_changed_cache_identity_is_rejected_before_indexing(library_source, field):
    cache, manifest, report, payload, identity = library_source
    changed = copy.deepcopy(report)
    changed["identity"][field] = (
        "changed" if field == "manifest_sha256" else ["foreign"]
    )

    with pytest.raises(ValueError, match="provenance"):
        implementation.validate_training_rows(changed, payload, identity)


def test_a_held_out_cache_row_cannot_enter_the_library(library_source):
    cache, manifest, report, payload, identity = library_source
    changed = copy.deepcopy(report)
    changed["records"][0]["id"] = "heldout"

    with pytest.raises(ValueError, match="row violates"):
        implementation.validate_training_rows(changed, payload, identity)


def test_missing_training_capture_is_not_silently_dropped(library_source):
    cache, manifest, report, payload, identity = library_source
    changed = copy.deepcopy(report)
    changed["records"] = changed["records"][:1]

    with pytest.raises(ValueError, match="every training"):
        implementation.validate_training_rows(changed, payload, identity)
