import numpy as np
import pytest

from oneshotscan.geometry.camera import Camera, triangulate
from oneshotscan.geometry.interpolation import BackwardMap
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.geometry.render import Mesh, intersect_mesh, rasterize
from oneshotscan.geometry.resample import (
    bilinear_samples,
    interpolate_visible_dots,
    resample,
)
from oneshotscan.markers.synthetic import generate_sample, strip_mesh


def plane():
    spec = GridSpec(2, 2)
    xyz = np.c_[spec.uv() - 0.5, np.zeros(spec.count)]
    mesh = Mesh(xyz, spec.uv(), spec.triangles())
    intrinsics = np.array([[40, 0, 31.5], [0, 40, 31.5], [0, 0, 1]])
    camera = Camera(intrinsics, np.eye(3), np.array([0, 0, 1]), (64, 64))
    return mesh, camera


def test_rasterization_uv_is_perspective_correct_on_plane():
    mesh, camera = plane()
    raster = rasterize(mesh, camera)

    assert raster.valid[32, 32]
    np.testing.assert_allclose(raster.uv[32, 32], [0.5125, 0.5125], atol=1e-7)
    assert raster.depth[32, 32] == 1.0
    assert not raster.valid[0, 0]


def test_ray_triangle_hits_and_misses_are_explicit():
    mesh, camera = plane()
    origin, directions = camera.rays(np.array([[31.5, 31.5], [0, 0]]))
    xyz, uv, distance = intersect_mesh(mesh, origin, directions)

    np.testing.assert_allclose(xyz[0], [0, 0, 0], atol=1e-14)
    np.testing.assert_allclose(uv[0], [0.5, 0.5])
    assert np.isnan(xyz[1]).all()
    assert np.isinf(distance[1])


def test_strip_edges_preserve_intrinsic_metric():
    spec = GridSpec(9, 7)
    mesh, metadata = strip_mesh(5, spec)
    grid = mesh.xyz.reshape(spec.rows, spec.cols, 3)

    np.testing.assert_allclose(
        np.linalg.norm(np.diff(grid, axis=1), axis=-1),
        metadata["width_m"] / (spec.cols - 1),
    )
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(grid, axis=0), axis=-1),
        metadata["height_m"] / (spec.rows - 1),
    )


def test_synthetic_samples_are_reproducible_and_source_is_separate():
    first = generate_sample(10, image_hw=(128, 128), occlusion_probability=0.0)
    second = generate_sample(10, image_hw=(128, 128), occlusion_probability=0.0)

    np.testing.assert_array_equal(first.image, second.image)
    np.testing.assert_array_equal(first.xy, second.xy)
    assert np.any(first.image != first.source_rgb)
    assert first.visible.sum() > 30
    assert not first.metadata["source_contains_markers"]


def test_projected_grid_uses_projector_not_material_indices():
    sample = generate_sample(7, image_hw=(128, 128), mode="projected")
    present = np.isfinite(sample.node_xyz).all(axis=-1)
    result = triangulate(
        sample.camera,
        sample.projector,
        sample.xy[present],
        sample.projector_xy[present],
        max_ray_gap=1e-4,
    )

    assert result.valid.all()
    np.testing.assert_allclose(result.xyz, sample.node_xyz[present], atol=1e-10)
    assert not np.allclose(sample.material_uv[present], GridSpec().uv()[present])


def test_bilinear_sampling_preserves_subpixel_values():
    image = np.arange(12, dtype=float).reshape(3, 4)
    samples, valid = bilinear_samples(image, np.array([[1.25, 1.5], [-1, 0]]))

    assert valid.tolist() == [True, False]
    assert samples[0] == pytest.approx(7.25)


@pytest.mark.parametrize("filter_name", ["bilinear", "anisotropic"])
def test_identity_resampling_is_exact(filter_name):
    image = np.random.default_rng(1).random((24, 32, 3), dtype=np.float32)
    x, y = np.meshgrid(np.arange(32), np.arange(24))
    backward = BackwardMap(
        np.stack((x, y), axis=-1), np.ones((24, 32), bool), np.ones((24, 32)), {}
    )
    output = resample(image, backward, filter_name=filter_name)

    np.testing.assert_array_equal(output.image, image)
    assert output.valid.all()


def test_anisotropic_filter_reduces_minification_aliasing():
    source = np.tile(np.arange(180) % 2, (40, 1)).astype(np.float32)
    x, y = np.meshgrid(8.0 * np.arange(20) + 4.25, np.arange(20) + 10.0)
    backward = BackwardMap(
        np.stack((x, y), axis=-1), np.ones((20, 20), bool), np.ones((20, 20)), {}
    )
    bilinear = resample(source, backward)
    filtered = resample(source, backward, filter_name="anisotropic")

    assert np.mean(np.abs(filtered.image - 0.5)) < np.mean(np.abs(bilinear.image - 0.5))
    assert filtered.diagnostics["maximum_taps"] > 1


def test_invalid_output_is_masked_not_filled_with_content():
    source = np.zeros((3, 3, 3), dtype=np.float32)
    xy = np.array([[[1, 1], [20, 20]]], dtype=np.float32)
    backward = BackwardMap(xy, np.ones((1, 2), bool), np.ones((1, 2)), {})
    output = resample(source, backward)

    np.testing.assert_array_equal(output.valid, [[True, False]])
    np.testing.assert_array_equal(output.image[0, 1], [1, 1, 1])


def test_classical_dot_interpolation_changes_only_the_declared_mask():
    source = np.full((32, 32, 3), 0.9, dtype=np.float32)
    mask = np.zeros((32, 32), dtype=bool)
    mask[14:17, 14:17] = True
    source[mask] = 0.0
    output, changed = interpolate_visible_dots(source, mask)

    np.testing.assert_array_equal(output[~mask], source[~mask])
    np.testing.assert_array_equal(changed, mask)
    assert output[mask].mean() > 0.5
