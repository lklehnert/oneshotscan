import numpy as np
import pytest


torch = pytest.importorskip("torch")

from oneshotscan.evaluation import radiance_identifiability as probe


def test_reference_geometry_has_valid_reciprocal_transport_and_positive_lighting():
    facets, transport = probe.convex_cylinder_facets(1, columns=7, rows=5)
    assert len(facets.centers) == 48
    assert bool((transport >= 0).all())
    assert bool((transport.sum(dim=1) < 1).all())
    weighted = facets.areas[:, None] * transport
    torch.testing.assert_close(weighted, weighted.T)
    lighting = probe.illumination_basis(facets, transport)
    assert lighting.shape == (48, 4)
    assert bool((lighting > 0).all())


def test_height_changes_preserve_projection_and_change_intrinsic_mapping():
    reference, _ = probe.convex_cylinder_facets(1, columns=5, rows=3)
    changed, _ = probe.convex_cylinder_facets(2, columns=5, rows=3)
    torch.testing.assert_close(reference.centers[:, :2], changed.centers[:, :2])
    assert not torch.equal(reference.centers[:, 2], changed.centers[:, 2])
    first = probe.intrinsic_source_mapping(1)
    second = probe.intrinsic_source_mapping(2)
    assert first.shape == (*probe.MATERIAL_HW, 2)
    np.testing.assert_allclose(first[:, 0], second[:, 0])
    np.testing.assert_allclose(first[:, -1], second[:, -1])
    assert np.quantile(np.linalg.norm(second - first, axis=-1), 0.95) > 2


def test_material_mapping_is_inside_synthetic_source_and_integral_converges():
    full = probe.intrinsic_source_mapping(2)
    half = probe.intrinsic_source_mapping(2, integration_points=16385)
    assert np.linalg.norm(full - half, axis=-1).max() < 1e-4
    assert full[..., 0].min() >= 0
    assert full[..., 1].min() >= 0
    assert full[..., 0].max() < probe.SOURCE_HW[1]
    assert full[..., 1].max() < probe.SOURCE_HW[0]
    assert bool((np.diff(full[0, :, 0]) > 0).all())


def test_true_geometry_and_reflectance_allow_exact_lighting_fit():
    facets, transport = probe.convex_cylinder_facets(1, columns=5, rows=3)
    lighting = probe.illumination_basis(facets, transport)
    basis = probe.render_basis(transport, lighting, 0.8)
    powers = torch.tensor([[0.3], [0.4], [0.1], [0.04]], dtype=torch.float64)
    observed = (basis @ powers).numpy()
    result = probe.profile_lighting(transport, lighting, observed, [0.6, 0.8, 0.95])
    assert result["reflectance"] == 0.8
    assert result["rmse_linear_radiance"] < 1e-12
    np.testing.assert_allclose(result["predicted"], observed, atol=1e-12)
    assert bool((np.asarray(result["light_powers"]) >= 0).all())


@pytest.mark.parametrize("scale", [0, -1, np.nan, np.inf, 0.49, 2.01])
def test_geometry_outside_declared_visibility_domain_is_rejected(scale):
    with pytest.raises(ValueError, match="height scale"):
        probe.convex_cylinder_facets(scale, columns=3, rows=3)


def test_empty_reflectance_search_is_rejected():
    facets, transport = probe.convex_cylinder_facets(1, columns=3, rows=3)
    lighting = probe.illumination_basis(facets, transport)

    with pytest.raises(ValueError, match="reflectance candidate"):
        probe.profile_lighting(transport, lighting, np.ones((8, 3)), [])


def test_screen_reports_diagnostic_scope_and_preserves_existing_output(tmp_path):
    output = tmp_path / "radiometry"
    report = probe.screen(output, columns=3, rows=3)
    assert report["benchmark_captures_evaluated"] == 0
    assert report["qualifying_scanner_result"] is False
    assert report["candidate_projected_facet_locations_identical"] is True
    assert len(report["records"]) == 10
    assert report["facets"] == 8
    assert (output / "report.json").is_file()
    assert (output / "radiance-candidates.npz").is_file()
    control = next(item for item in report["records"] if item["height_scale"] == 1)
    assert control["known_reflectance"]["rmse_linear_radiance"] < 1e-12
    assert control["profiled_reflectance"]["rmse_linear_radiance"] < 1e-12
    original = (output / "report.json").read_bytes()

    with pytest.raises(FileExistsError):
        probe.screen(output, columns=3, rows=3)

    assert (output / "report.json").read_bytes() == original


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_geometry_and_radiance_match_cpu():
    cpu_facets, cpu_transport = probe.convex_cylinder_facets(1.5, columns=7, rows=5)
    gpu_facets, gpu_transport = probe.convex_cylinder_facets(
        1.5, columns=7, rows=5, device="cuda"
    )
    torch.testing.assert_close(cpu_transport, gpu_transport.cpu())
    cpu = probe.render_basis(
        cpu_transport, probe.illumination_basis(cpu_facets, cpu_transport), 0.8
    )
    gpu = probe.render_basis(
        gpu_transport, probe.illumination_basis(gpu_facets, gpu_transport), 0.8
    )
    torch.testing.assert_close(cpu, gpu.cpu())
