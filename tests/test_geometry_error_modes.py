"""Numerical controls for annotation-assisted error decomposition."""

import numpy as np
import pytest

from oneshotscan.evaluation.error_modes import (
    fit_global_alignment,
    oracle_error_modes,
    project_points,
)
from oneshotscan.evaluation.photo_geometry import unit_lattice


@pytest.mark.parametrize("mode", ["translation", "affine", "projective"])
def test_exact_global_transform_is_removed(mode):
    source = unit_lattice((11, 9)).reshape(-1, 2) * [1300, 1900] + [100, 200]
    matrix = np.eye(3)
    matrix[:2, 2] = [13, -7]

    if mode != "translation":
        matrix[:2, :2] = [[1.2, 0.04], [-0.03, 0.9]]

    if mode == "projective":
        matrix[2, :2] = [0.0001, -0.00002]

    target = project_points(source, matrix)
    fitted = fit_global_alignment(source, target, mode)
    np.testing.assert_allclose(project_points(source, fitted), target, atol=1e-8)


def test_four_point_homography_has_the_correct_null_space():
    source = unit_lattice((2, 2)).reshape(-1, 2)
    matrix = np.array([[1, 0.2, 0.3], [0.1, 1.3, 0.4], [0.2, 0.1, 1]])
    target = project_points(source, matrix)
    fitted = fit_global_alignment(source, target, "projective")
    np.testing.assert_allclose(project_points(source, fitted), target, atol=1e-12)


@pytest.mark.parametrize("mode", ["affine", "projective"])
def test_collinear_correspondences_are_rejected(mode):
    source = np.column_stack((np.arange(8), np.arange(8)))

    with pytest.raises(ValueError, match="collinear|degenerate"):
        fit_global_alignment(source, source + 1, mode)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_correspondences_are_rejected(bad):
    source = unit_lattice((3, 3)).reshape(-1, 2)
    target = source.copy()
    target[0, 0] = bad

    with pytest.raises(ValueError, match="finite"):
        fit_global_alignment(source, target, "projective")


def test_projective_horizon_is_rejected():
    matrix = np.eye(3)
    matrix[2] = [1, 0, -1]

    with pytest.raises(ValueError, match="horizon"):
        project_points(np.array([[1, 2]]), matrix)


def test_oracle_alignment_is_explicit_and_does_not_mutate_predictions():
    reference = unit_lattice((89, 61)) * [1200, 1700] + [25, 50]
    prediction = reference + [11, -8]
    original = prediction.copy()
    errors, matrices = oracle_error_modes(prediction, reference)
    np.testing.assert_array_equal(prediction, original)
    np.testing.assert_allclose(errors["raw"], np.hypot(11, 8), atol=1e-9)

    for mode in ("translation", "affine", "projective"):
        assert errors[mode].max() < 1e-8
        assert np.asarray(matrices[mode]).shape == (3, 3)

    assert errors["reference_planarity"].max() < 1e-8


def test_global_alignment_retains_nonrigid_local_errors():
    reference = unit_lattice((89, 61)) * [1200, 1700]
    prediction = reference.copy()
    prediction[..., 0] += 20 * np.sin(4 * np.pi * unit_lattice((89, 61))[..., 1])
    errors, _ = oracle_error_modes(prediction, reference)
    assert np.quantile(errors["projective"], 0.95) > 10


def test_unknown_alignment_is_rejected():
    points = unit_lattice((3, 3)).reshape(-1, 2)

    with pytest.raises(ValueError, match="Unknown"):
        fit_global_alignment(points, points, "deformable")


def test_native_audit_uses_loader_tuple_and_retains_rejections(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    script = Path(__file__).parents[1] / "scripts/audit_geometry_error_modes.py"
    specification = importlib.util.spec_from_file_location("error_modes_audit", script)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    image = np.zeros((8, 12, 3), dtype=np.float32)
    reference = unit_lattice((3, 3)) * [10, 6]
    pages = SimpleNamespace(
        entries=[{"id": str(index)} for index in range(126)],
        samples=[{"xyz": np.zeros((3, 3, 3))} for _ in range(126)],
    )

    class FakePages:
        entries = pages.entries
        samples = pages.samples

        def __len__(self):
            return 126

    class FakeModel:
        def eval(self):
            return self

    calls = []

    def predict(model, photo, boundary):
        assert photo is image
        assert boundary == {"from_rgb": True}
        calls.append(True)

        if len(calls) == 1:
            raise ValueError("Deliberate inference rejection")

        return {"xy": reference.copy()}

    monkeypatch.setattr(module, "RGBPages", lambda *args: FakePages())
    monkeypatch.setattr(module, "load_dense_checkpoint", lambda path: (FakeModel(), {}))
    monkeypatch.setattr(
        module, "load_boundary_checkpoint", lambda path: (FakeModel(), {})
    )
    monkeypatch.setattr(
        module, "predict_boundary", lambda model, photo: {"from_rgb": True}
    )
    monkeypatch.setattr(module, "predict_backward_map", predict)
    monkeypatch.setattr(module, "METRIC_HW", (5, 5))
    monkeypatch.setattr(
        module,
        "native_validation_composition",
        lambda *args, **kwargs: (image, None, reference, {"source": "test"}),
    )
    monkeypatch.setattr(
        module,
        "mapping_region_masks",
        lambda *args: {"fold": np.ones(25, dtype=bool)},
    )
    monkeypatch.setattr(
        module,
        "oracle_error_modes",
        lambda *args: (
            {
                mode: np.ones(25)
                for mode in (
                    "raw",
                    "translation",
                    "affine",
                    "projective",
                    "reference_planarity",
                )
            },
            {},
        ),
    )
    input_path = tmp_path / "placeholder"
    input_path.write_text("test input")
    report = module.audit(
        input_path, input_path, input_path, tmp_path, tmp_path / "audit"
    )
    assert len(calls) == 126
    assert report["captures"] == 126
    assert report["rejected"] == 1
    assert report["qualifies_end_to_end_target"] is False
    assert report["oracle_alignment_available_to_scanner"] is False

    for mode in report["source_px"]:
        assert report["source_px"][mode]["all"]["maximum"] == np.hypot(8, 12)

    assert (tmp_path / "audit/report.json").is_file()

    with pytest.raises(FileExistsError):
        module.audit(input_path, input_path, input_path, tmp_path, tmp_path / "audit")
