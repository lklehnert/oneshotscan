import json

import numpy as np
import pytest

from oneshotscan.evaluation import content_library
from oneshotscan.evaluation import content_retrieval_control as implementation

from test_content_library import library_source


def test_selection_is_balanced_and_fixed_before_query_results():
    templates = [
        {"id": "doc-low", "source_dataset": "doc3d", "descriptors": 140},
        {"id": "doc-first", "source_dataset": "doc3d", "descriptors": 180},
        {"id": "doc-second", "source_dataset": "doc3d", "descriptors": 250},
        {"id": "uv-first", "source_dataset": "uvdoc-raw", "descriptors": 151},
    ]
    selected = implementation.choose_templates(templates, per_source=1)
    assert [row["id"] for row in selected] == ["doc-first", "uv-first"]

    with pytest.raises(ValueError, match="too few"):
        implementation.choose_templates(templates, per_source=2)


def configure(library_source, tmp_path, monkeypatch):
    cache, manifest, report, payload, identity = library_source
    library = tmp_path / "library"
    content_library.prepare(cache, manifest, library, maximum_features=256)
    monkeypatch.setattr(implementation, "MANIFEST_SHA256", identity)
    monkeypatch.setattr(
        implementation, "load_rgb_manifest", content_library.load_rgb_manifest
    )
    monkeypatch.setattr(implementation, "load_cache", content_library.load_cache)
    return library, cache, manifest


def test_end_to_end_control_keeps_both_sources_and_is_not_qualification(
    library_source, tmp_path, monkeypatch
):
    library, cache, manifest = configure(library_source, tmp_path, monkeypatch)
    output = tmp_path / "control"
    result = implementation.evaluate(
        library, cache, manifest, output, per_source=1, minimum_features=24
    )
    assert result["complete"]
    assert result["qualifies_scanner_accuracy"] is False
    assert result["captures"] == 2
    assert result["accepted"] + result["rejected"] == 2
    assert set(result["identity"]["selected_ids"]) == {"doc", "uv"}
    assert np.isfinite(result["cached_photo_mapping_px_including_failures"]["p95"])
    assert json.loads((output / "identity.json").read_text()) == result["identity"]

    with pytest.raises(FileExistsError):
        implementation.evaluate(library, cache, manifest, output, per_source=1)


def test_all_selected_failures_remain_in_the_score(
    library_source, tmp_path, monkeypatch
):
    library, cache, manifest = configure(library_source, tmp_path, monkeypatch)

    def reject(self, photo):
        raise ValueError("intentional retrieval rejection")

    monkeypatch.setattr(implementation.TrainingContentLibrary, "register", reject)
    output = tmp_path / "rejected"
    result = implementation.evaluate(
        library, cache, manifest, output, per_source=1, minimum_features=24
    )
    assert result["accepted"] == 0
    assert result["rejected"] == 2
    expected_penalty = np.linalg.norm([384, 288])
    assert (
        result["cached_photo_mapping_px_including_failures"]["median"]
        == expected_penalty
    )
    assert all(
        row["reason"] == "intentional retrieval rejection"
        for row in result["per_sample"]
    )
