import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/update_illumination_examples.py"
specification = importlib.util.spec_from_file_location("lighting_examples", SCRIPT)
examples = importlib.util.module_from_spec(specification)
specification.loader.exec_module(examples)


def test_feature_overlay_uses_cached_sample_coordinates_without_changing_source(
    monkeypatch,
):
    source = np.full((30, 20, 3), 0.6, dtype=np.float32)
    marker = np.zeros_like(source)
    original = source.copy()
    centers = np.array([[255.5, 255.5]])
    monkeypatch.setattr(examples, "detect_coded_references", lambda image: [])
    preview, count, codes = examples.feature_overlay(source, marker, centers)
    pixels = np.asarray(preview)

    assert preview.size == (20, 30)
    assert count == 1 and codes == []
    np.testing.assert_array_equal(pixels[14, 9], [255, 0, 190])
    np.testing.assert_array_equal(pixels[0, 0], [153, 153, 153])
    np.testing.assert_array_equal(source, original)
    np.testing.assert_array_equal(centers, [[255.5, 255.5]])


def test_export_refuses_an_unknown_gallery_schema_before_loading_evaluation(
    tmp_path, monkeypatch
):
    root = tmp_path / "docs/examples"
    root.mkdir(parents=True)
    path = root / "provenance.json"
    path.write_text(json.dumps({"schema": "unrecognized"}))
    original = path.read_bytes()
    monkeypatch.setattr(examples, "PROJECT", tmp_path)

    with pytest.raises(ValueError, match="full-page gallery"):
        examples.export(Path("missing"), Path("missing"))

    assert path.read_bytes() == original
