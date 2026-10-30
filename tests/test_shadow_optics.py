import numpy as np
import pytest
import torch

from oneshotscan.evaluation.shadow_ambiguity import ambiguity_witness, save_witness
from oneshotscan.geometry.shadow_optics import pinhole_project, point_light_shadows


def shadow_fixture():
    points = torch.tensor([[2.0, 1.0, 2.0], [-1.0, 2.0, 4.0]], dtype=torch.float64)
    light = torch.tensor([0.0, 0.0, 10.0], dtype=torch.float64)
    plane = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float64)
    return points, light, plane


def test_shadow_matches_analytic_point_light_projection():
    points, light, plane = shadow_fixture()
    shadow, valid = point_light_shadows(points, light, plane)
    expected = torch.tensor([[2.5, 1.25, 0], [-5 / 3, 10 / 3, 0]], dtype=torch.float64)
    torch.testing.assert_close(shadow, expected)
    assert bool(valid.all())
    cross = torch.linalg.cross(points - light, shadow - light)
    torch.testing.assert_close(cross, torch.zeros_like(cross), atol=1e-12, rtol=0)


@pytest.mark.parametrize("coefficient_scale", [-7.0, -1.0, 3.0])
def test_supporting_plane_coefficient_scale_and_sign_are_irrelevant(coefficient_scale):
    points, light, plane = shadow_fixture()
    expected, expected_valid = point_light_shadows(points, light, plane)
    actual, actual_valid = point_light_shadows(points, light, plane * coefficient_scale)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_valid, expected_valid)


def test_light_may_illuminate_the_other_side_of_the_plane():
    points, light, plane = shadow_fixture()
    expected, _ = point_light_shadows(points, light, plane)
    points[:, 2] *= -1
    light[2] *= -1
    actual, valid = point_light_shadows(points, light, plane)
    torch.testing.assert_close(actual, expected)
    assert bool(valid.all())


def test_plane_offset_and_shared_points_broadcast_over_lights():
    points, _, _ = shadow_fixture()
    points[:, 2] += 2
    lights = torch.tensor([[0, 0, 12], [1, 2, 15]], dtype=torch.float64)
    planes = torch.tensor([[0, 0, 1, -2], [0, 0, -4, 8]], dtype=torch.float64)
    shadow, valid = point_light_shadows(points, lights, planes)
    assert shadow.shape == (2, 2, 3)
    assert bool(valid.all())
    torch.testing.assert_close(
        shadow[..., 2], torch.full((2, 2), 2.0, dtype=torch.float64)
    )


def test_impossible_and_contact_intersections_stay_unsupported():
    points = torch.tensor(
        [[1, 1, 0], [1, 1, -1], [1, 1, 10], [1, 1, 11]], dtype=torch.float64
    )
    light = torch.tensor([0, 0, 10], dtype=torch.float64)
    plane = torch.tensor([0, 0, 1, 0], dtype=torch.float64)
    shadow, valid = point_light_shadows(points, light, plane)
    assert not bool(valid.any())
    torch.testing.assert_close(shadow, torch.zeros_like(shadow))
    shadow, valid = point_light_shadows(points, light * 0, plane)
    assert not bool(valid.any())
    assert bool(torch.isfinite(shadow).all())


def test_renderer_has_finite_correct_derivatives():
    points, light, plane = shadow_fixture()
    points.requires_grad_()
    light.requires_grad_()
    plane.requires_grad_()
    assert torch.autograd.gradcheck(
        lambda surface, source, support: point_light_shadows(surface, source, support)[
            0
        ],
        (points, light, plane),
    )


def test_pinhole_projection_keeps_visibility_separate():
    points = torch.tensor([[1, 2, 2], [1, 2, -2]], dtype=torch.float64)
    intrinsics = torch.tensor(
        [[400, 0, 100], [0, 300, 80], [0, 0, 1]], dtype=torch.float64
    )
    xy, valid = pinhole_project(
        points,
        intrinsics,
        torch.eye(3, dtype=torch.float64),
        torch.zeros(3, dtype=torch.float64),
    )
    torch.testing.assert_close(xy[0], torch.tensor([300, 380], dtype=torch.float64))
    assert valid.tolist() == [True, False]
    torch.testing.assert_close(xy[1], torch.zeros(2, dtype=torch.float64))


@pytest.mark.parametrize("fault", ["nan", "zero_plane", "integer", "bad_shape"])
def test_invalid_shadow_inputs_are_rejected(fault):
    points, light, plane = shadow_fixture()

    if fault == "nan":
        points[0, 0] = torch.nan
    elif fault == "zero_plane":
        plane[:] = 0
    elif fault == "integer":
        points = points.to(torch.int64)
    else:
        light = torch.zeros(4, dtype=torch.float64)

    with pytest.raises(ValueError):
        point_light_shadows(points, light, plane)


def test_shadow_boundary_constraints_leave_material_geometry_ambiguous():
    report, arrays = ambiguity_witness()
    assert report["qualifying_scanner_result"] is False
    assert report["benchmark_captures_evaluated"] == 0
    assert report["all_rectification_points_inside_synthetic_source"] is True
    assert report["page_projection_difference_source_px"]["maximum"] < 1e-9
    assert report["cast_shadow_projection_difference_source_px"]["maximum"] < 1e-9
    assert report["correct_rectification_difference_source_px"]["p95"] > 2
    assert arrays["correct_rectification_0"].shape == (177, 121, 2)
    assert (
        report["variants"][0]["paper_aspect_width_over_height"]
        != report["variants"][1]["paper_aspect_width_over_height"]
    )
    np.testing.assert_allclose(
        arrays["correct_rectification_0"][[0, 0, -1, -1], [0, -1, -1, 0]],
        arrays["correct_rectification_1"][[0, 0, -1, -1], [0, -1, -1, 0]],
        atol=1e-10,
    )


def test_material_arc_length_quadrature_is_numerically_resolved():
    _, first = ambiguity_witness(integration_points=16385)
    _, second = ambiguity_witness(integration_points=32769)
    for index in range(2):
        delta = (
            first[f"correct_rectification_{index}"]
            - second[f"correct_rectification_{index}"]
        )
        assert np.max(np.linalg.norm(delta, axis=-1)) < 1e-4


def test_optical_witness_outputs_are_fresh_and_keep_numeric_arrays(tmp_path):
    output = tmp_path / "new-shadow-witness"
    report = save_witness(output)
    assert len(report["witness_sha256"]) == 64
    assert (output / "report.json").is_file()
    with np.load(output / "witness.npz", allow_pickle=False) as arrays:
        assert arrays["correct_rectification_0"].shape == (177, 121, 2)

    with pytest.raises(FileExistsError):
        save_witness(output)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_new_shadow_renderer_cuda_derivatives():
    points, light, plane = (tensor.cuda() for tensor in shadow_fixture())
    points.requires_grad_()
    shadow, valid = point_light_shadows(points, light, plane)
    assert bool(valid.all())
    shadow.square().sum().backward()
    assert bool(torch.isfinite(points.grad).all())
    assert float(points.grad.norm()) > 0
