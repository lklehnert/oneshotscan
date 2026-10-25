import ast
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from oneshotscan.data import read_rgb
from oneshotscan.grid import GridSpec, resize_points
import oneshotscan.macro_directions as macro


def coarse_fixture():
    row, column = np.meshgrid(macro.MACRO_ROWS, macro.MACRO_COLUMNS, indexing="ij")
    xy = np.stack((24 + 8 * column, 24 + 8 * row), axis=-1).reshape(63, 2)
    # The native global head predicts full coarse intervals, not fine-dot pitch.
    vectors = np.tile([[9 * 8, 0], [0, 10 * 8]], (63, 1, 1)).astype(float)
    return xy.astype(float), np.ones(63), vectors


def test_inverse_tps_preserves_xy_axes_and_native_pixel_units():
    row, column = np.meshgrid(np.arange(5), np.arange(4), indexing="ij")
    nominal = np.stack((row, column), axis=-1).reshape(-1, 2).astype(float)
    matrix = np.array([[2.0, 7.0], [8.0, 1.0]])
    centers = [30, 20] + nominal @ matrix
    queries = np.array([[44.3, 36.7], [55.1, 40.2]])
    directions, stable = macro.inverse_tps_directions(
        queries, centers, nominal, (160, 256)
    )

    assert stable.all()
    np.testing.assert_allclose(directions, np.tile(matrix, (2, 1, 1)), atol=1e-10)


def test_blank_or_missing_macro_evidence_never_asserts_directions():
    xy, confidence, vectors = coarse_fixture()
    image = np.zeros((760, 540, 3), dtype=np.float32)

    for markers in (np.empty((0, 2)), xy):
        directions, receipt = macro.observed_macro_directions(
            image, markers, xy, confidence, vectors
        )

        assert directions.shape == (len(markers), 2, 2)
        assert not directions.any()
        assert receipt["macro_hypotheses"] == 0
        assert receipt["stable_derivatives"] == 0
        assert not receipt["hypotheses_are_reference_proofs"]


def test_singular_macro_geometry_fails_closed(monkeypatch):
    xy, confidence, vectors = coarse_fixture()
    image = np.zeros((760, 540, 3), dtype=np.float32)
    selected = np.arange(63) < 12
    centers = np.zeros((63, 2))
    monkeypatch.setattr(
        macro, "observed_macro_hypotheses", lambda *args: (selected, centers)
    )
    directions, receipt = macro.observed_macro_directions(
        image, xy, xy, confidence, vectors
    )

    assert not directions.any()
    assert receipt["stable_derivatives"] == 0
    assert "reason" in receipt


def test_nonfinite_or_invalid_confidence_is_rejected_before_matching():
    xy, confidence, vectors = coarse_fixture()
    image = np.zeros((760, 540, 3), dtype=np.float32)

    for invalid in (np.full(63, np.nan), np.full(63, 1.1)):
        with pytest.raises(ValueError, match="finite native RGB/grid"):
            macro.observed_macro_directions(image, xy, xy, invalid, vectors)

    with pytest.raises(ValueError, match="finite native RGB/grid"):
        macro.observed_macro_directions(image, xy, xy, confidence, vectors[:2])


def test_profile_is_explicit_and_rejects_incompatible_geometry_or_centroids():
    spec = GridSpec(9, 7)
    rows, columns = macro.MACRO_ROWS, macro.MACRO_COLUMNS
    macro.validate_direction_mode(
        "macro-tps", "coded", "components", spec, rows, columns
    )
    macro.validate_direction_mode("neural", "contour", "peaks", spec, rows, columns)

    for reference, centroid, selected_rows in (
        ("contour", "components", rows),
        ("coded", "peaks", rows),
        ("coded", "components", rows + 1),
    ):
        with pytest.raises(ValueError, match="hierarchical 9x7"):
            macro.validate_direction_mode(
                "macro-tps", reference, centroid, spec, selected_rows, columns
            )

    with pytest.raises(ValueError, match="Direction mode"):
        macro.validate_direction_mode(
            "unknown", "coded", "components", spec, rows, columns
        )


def test_native_coarse_intervals_match_the_measured_validation_prototype(tmp_path):
    project = Path(__file__).resolve().parents[1]
    root = project / "artifacts/uvdoc-hierarchical-pyramid-native-12000"
    dataset = project / "data/uvdoc-hierarchical-development-512"
    identifier = "08_00032_1"
    cache = (
        root
        / "detection-hierarchical-validation-components-float"
        / (identifier + ".npz")
    )
    recipe = root / "probe_macro_direction_field.py"

    if not cache.is_file() or not recipe.is_file():
        pytest.skip("The completed UVDoc development experiment is not installed")

    # Frozen experiment files retain their original package name. Translate
    # imports in private test copies, preserving their numerical expressions
    # and the immutable historical files on disk.
    original_hashes = {}

    for name in ("probe_macro_direction_field.py", "probe_macro_seeds.py"):
        historical = root / name
        original_hashes[name] = hashlib.sha256(historical.read_bytes()).hexdigest()
        tree = ast.parse(historical.read_text(), filename=str(historical))

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module is not None:
                if node.module == "flatscan" or node.module.startswith("flatscan."):
                    node.module = "oneshotscan" + node.module[len("flatscan") :]
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "flatscan" or alias.name.startswith("flatscan."):
                        alias.name = "oneshotscan" + alias.name[len("flatscan") :]

        (tmp_path / name).write_text(ast.unparse(tree))

    image = read_rgb(dataset / "native/samples/uv" / (identifier + ".png"))
    specification = importlib.util.spec_from_file_location(
        "macro_prototype_contract", tmp_path / recipe.name
    )
    prototype = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(prototype)

    for name, expected_hash in original_hashes.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected_hash

    with np.load(cache, allow_pickle=False) as arrays:
        cached = {key: arrays[key].copy() for key in arrays.files}

    selected, centers = prototype.seed_module.seed_hypotheses(image, cached)
    markers = resize_points(cached["detected_xy"], (512, 512), image.shape[:2])
    expected, stable = prototype.macro_directions(
        markers, selected, centers, image.shape[:2]
    )
    coarse_xy = resize_points(cached["raw_xy"], (512, 512), image.shape[:2])
    # This is the exact quality.py boundary: only image scaling occurs here.
    native_coarse_vectors = cached["raw_neighbors_px"].reshape(63, 2, 2)
    native_coarse_vectors = native_coarse_vectors * np.asarray(image.shape[1::-1]) / 512
    actual, receipt = macro.observed_macro_directions(
        image, markers, coarse_xy, cached["raw_confidence"], native_coarse_vectors
    )

    assert receipt["macro_hypotheses"] == int(selected.sum())
    assert receipt["macro_hypotheses"] >= 50
    assert receipt["stable_derivatives"] == int(stable.sum())
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0)
