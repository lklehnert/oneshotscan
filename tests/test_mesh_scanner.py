"""Exact source-pixel rendering and RGB-only API for the non-learned sheet mesh."""

import inspect

import cv2
import numpy as np
import pytest

from oneshotscan.evaluation.new_method_geometry import save_prediction
from oneshotscan.geometry.developable_mesh import SheetMeshCamera, material_lattice
from oneshotscan.geometry.heuristic_evidence import PageEvidence
from oneshotscan.geometry.mesh_fitting import SheetMeshFit
from oneshotscan.geometry.resample import resample_bilinear_tiled
from oneshotscan.pipeline import mesh_scanner


def rendering_fixture():
    uv = material_lattice((5, 5))
    vertices = np.dstack(
        (uv[..., 0] - 0.5, (uv[..., 1] - 0.5) * 1.2, np.full((5, 5), 2.5))
    )
    camera = SheetMeshCamera(vertices, 440, 1.2, (360, 480))
    grid = camera.grid((33, 33))
    corners = np.array([grid[0, 0], grid[0, -1], grid[-1, -1], grid[-1, 0]])
    sides = (grid[0], grid[:, -1], grid[-1, ::-1], grid[::-1, 0])
    mask = np.zeros(camera.image_hw, dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(corners).astype(np.int32), 1)
    evidence = PageEvidence(
        corners=corners,
        sides=sides,
        contour=np.concatenate(sides),
        mask=mask.astype(bool),
        traces=(),
        diagnostics={"fixture": True},
    )
    fitted = SheetMeshFit(camera, np.empty(0), {"fixture": True})
    return camera, evidence, fitted


def test_mesh_renderer_projects_exact_triangles_and_replays_original_float_source():
    camera, evidence, fitted = rendering_fixture()
    photo = (
        np.random.default_rng(372)
        .uniform(0.1, 0.9, (*camera.image_hw, 3))
        .astype(np.float32)
    )
    result = mesh_scanner.render_mesh_prediction(photo, fitted, evidence)
    restoration = result["restoration"]
    actual = restoration.backward
    expected_xy = camera.grid(actual.valid.shape).astype(np.float32)
    np.testing.assert_array_equal(actual.xy, expected_xy)
    replay = resample_bilinear_tiled(photo, actual)
    np.testing.assert_array_equal(replay.image, restoration.result.image)
    np.testing.assert_array_equal(replay.valid, restoration.result.valid)
    np.testing.assert_array_equal(
        result["grid"]["xy"], camera.grid((177, 121)).astype(np.float32)
    )
    assert result["aspect"]["width_over_height"] == pytest.approx(1 / 1.2)
    assert result["diagnostics"]["uses_learned_weights"] is False
    assert actual.diagnostics["full_page_extent"].startswith(
        "complete fitted material rectangle"
    )


def test_mesh_renderer_does_not_quantize_float_source_through_feature_rgb():
    camera, evidence, fitted = rendering_fixture()
    value = np.float32(0.5) + np.float32(1e-7)
    photo = np.full((*camera.image_hw, 3), value, dtype=np.float32)
    result = mesh_scanner.render_mesh_prediction(photo, fitted, evidence)
    restoration = result["restoration"]
    np.testing.assert_allclose(
        restoration.result.image[restoration.result.valid], value, rtol=0, atol=1e-7
    )


def test_mesh_examples_preserve_physical_parameters_and_raw_illumination(tmp_path):
    camera, evidence, fitted = rendering_fixture()
    photo = np.full((*camera.image_hw, 3), 0.7, dtype=np.float32)
    result = mesh_scanner.render_mesh_prediction(photo, fitted, evidence)
    output = tmp_path / "mesh"
    save_prediction(output, photo, result)

    with np.load(output / "geometry.npz", allow_pickle=False) as payload:
        np.testing.assert_array_equal(
            payload["sheet_vertices_camera_xyz"], camera.vertices
        )
        assert float(payload["sheet_focal_px"]) == camera.focal
        assert float(payload["sheet_height_to_width"]) == camera.height
        np.testing.assert_array_equal(payload["sheet_source_hw"], camera.image_hw)
        np.testing.assert_array_equal(
            payload["illumination"], result["restoration"].illumination
        )


def test_mesh_scanner_accepts_only_rgb_and_has_no_checkpoint(monkeypatch):
    camera, evidence, fitted = rendering_fixture()
    photo = np.full((*camera.image_hw, 3), 0.7, dtype=np.float32)
    calls = []

    def extract(image, *, maximum_analysis_edge):
        np.testing.assert_array_equal(image, photo)
        calls.append(("evidence", maximum_analysis_edge))
        return evidence

    def fit(observed, image_hw, **options):
        assert observed is evidence
        assert image_hw == camera.image_hw
        calls.append(("fit", options["device"]))
        return fitted

    monkeypatch.setattr(mesh_scanner, "extract_mesh_evidence", extract)
    monkeypatch.setattr(mesh_scanner, "fit_isometric_sheet", fit)
    scanner = mesh_scanner.MeshGeometryScanner(feature_edge=600)
    result = scanner.scan(photo)
    assert calls == [("evidence", 600), ("fit", "cpu")]
    assert scanner.receipt["learned_parameters"] == 0
    assert scanner.receipt["checkpoint_sha256"] is None
    assert scanner.model_hashes == {}
    assert list(inspect.signature(scanner.scan).parameters) == ["photo"]
    assert result["diagnostics"]["timing_ms"]["geometry_total"] > 0

    with pytest.raises(TypeError):
        mesh_scanner.MeshGeometryScanner(checkpoint="forbidden.pt")


@pytest.mark.parametrize("invalid_coordinate", [np.nan, np.inf, 1e12, -1e12])
def test_mesh_renderer_rejects_invalid_projection_before_topology_or_output_size(
    monkeypatch, invalid_coordinate
):
    camera, evidence, fitted = rendering_fixture()
    photo = np.full((*camera.image_hw, 3), 0.7, dtype=np.float32)

    def invalid_grid(self, output_hw):
        return np.full((*output_hw, 2), invalid_coordinate, dtype=np.float64)

    def unexpected_topology(self):
        pytest.fail("Projection validation must run before topology checks")

    monkeypatch.setattr(type(camera), "grid", invalid_grid)
    monkeypatch.setattr(type(camera), "topology", unexpected_topology)

    with pytest.raises(ValueError, match="projection is non-finite or unbounded"):
        mesh_scanner.render_mesh_prediction(photo, fitted, evidence)


@pytest.mark.parametrize(
    "options",
    [
        {"feature_edge": 64},
        {"maximum_output_edge": 64},
        {"maximum_iterations": 0},
    ],
)
def test_invalid_mesh_scanner_settings_fail_before_image_processing(options):
    with pytest.raises(ValueError, match="Invalid classical mesh scanner"):
        mesh_scanner.MeshGeometryScanner(**options)
