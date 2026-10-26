import inspect

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oneshotscan.lighting.conditioned_illumination import (
    ConditionedCorrectionNet,
    LightingStages,
)
from oneshotscan.lighting.illumination_paper import PaperShadowConfig
from oneshotscan.pipeline.scanner import PhotoScanner, ScanModelAssets
from oneshotscan.lighting.spherical_lighting import (
    SphericalLightingNet,
    fit_reference_coefficients,
    geometry_context,
    real_sh_basis,
    render_irradiance,
)


def plane_grid():
    row, column = np.meshgrid(np.arange(9), np.arange(7), indexing="ij")
    xy = np.stack((column * 2.0, row * 2.0), axis=-1).astype(np.float32)
    shape = np.stack((column / 7, row / 7, np.zeros_like(row)), axis=-1)
    return {"xy": xy, "shape_canonical": shape.astype(np.float32)}


def test_material_normal_frame_and_real_sh_dc_are_consistent():
    geometry, diagnostics = geometry_context(plane_grid(), (9, 7))
    normals = geometry[..., :3]
    expected = np.zeros_like(normals)
    expected[..., 2] = 1
    np.testing.assert_allclose(normals, expected, atol=1e-7)
    tensor = torch.from_numpy(normals.transpose(2, 0, 1).copy())[None]
    basis = real_sh_basis(tensor)

    assert basis.shape == (1, 9, 9, 7)
    assert diagnostics["normal_supported_fraction"] == 1
    assert not diagnostics["metric_3d_reconstruction"]
    coefficients = torch.zeros(1, 3, 9)
    coefficients[:, :, 0] = torch.tensor([0.1, 0.5, 0.9]) / 0.2820947918
    field = render_irradiance(coefficients, tensor)
    expected_field = torch.tensor([0.1, 0.5, 0.9])[None, :, None, None]
    torch.testing.assert_close(field, expected_field.expand_as(field))


def test_sh_fit_reconstructs_a_known_field_and_handles_empty_weight():
    rng = np.random.default_rng(3)
    normals = rng.normal(size=(1, 3, 20, 30)).astype(np.float32)
    tensor = torch.from_numpy(normals)
    coefficients = torch.zeros(1, 3, 9)
    coefficients[:, :, 0] = 1.6
    coefficients[:, :, 1:4] = 0.08
    field = render_irradiance(coefficients, tensor)
    valid = torch.ones(1, 20, 30, dtype=torch.bool)
    recovered = fit_reference_coefficients(field, tensor, valid, ridge=1e-6)
    torch.testing.assert_close(recovered, coefficients, rtol=1e-3, atol=1e-3)
    empty = fit_reference_coefficients(field, tensor, torch.zeros_like(valid))
    torch.testing.assert_close(empty, torch.zeros_like(empty), rtol=0, atol=0)


def test_geometry_features_have_declared_frame_and_grid_derivatives():
    geometry, diagnostics = geometry_context(plane_grid(), (31, 23))
    expected = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.float32)

    assert geometry.shape == (31, 23, 8)
    np.testing.assert_allclose(geometry, np.broadcast_to(expected, geometry.shape))
    assert not diagnostics["physical_lighting_direction_identifiable"]

    with pytest.raises(ValueError, match="requires predicted relative surface"):
        geometry_context({"xy": plane_grid()["xy"]}, (31, 23))


class ConstantPaperField(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = PaperShadowConfig()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, image, prior, support):
        return torch.full_like(image, 0.5) + self.anchor * 0


def test_conditioning_starts_from_frozen_field_and_trains_its_residual():
    model = ConditionedCorrectionNet(ConstantPaperField())
    image = torch.full((1, 3, 24, 32), 0.4)
    prior = torch.full_like(image, 0.5)
    support = torch.ones((1, 1, 24, 32))
    geometry = torch.zeros((1, 8, 24, 32))
    coefficients = torch.zeros((1, 3, 9))
    coefficients[:, :, 0] = 0.6 / 0.2820947918
    output = model(image, prior, support, geometry, coefficients)
    torch.testing.assert_close(output, prior, rtol=0, atol=0)
    torch.nn.functional.l1_loss(output, torch.full_like(output, 0.7)).backward()

    assert model.head.weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.paper.parameters())
    assert all(not parameter.requires_grad for parameter in model.paper.parameters())


class FixedSH(torch.nn.Module):
    def forward(self, image, normals, valid):
        coefficients = torch.zeros((len(image), 3, 9), device=image.device)
        coefficients[:, :, 0] = 0.5 / 0.2820947918
        return coefficients


def test_lighting_stages_apply_reproducible_gain_and_preserve_invalid_pixels():
    stages = LightingStages.__new__(LightingStages)
    stages.device = torch.device("cpu")
    stages.sh = FixedSH()
    stages.correction = ConditionedCorrectionNet(ConstantPaperField()).eval()
    stages.hashes = {"lighting": "numerical fixture", "correction": "numerical fixture"}
    image = np.full((25, 33, 3), 0.4, dtype=np.float32)
    original = image.copy()
    valid = np.ones(image.shape[:2], dtype=bool)
    valid[0] = False
    result, coefficients = stages.correct(image, valid, plane_grid())

    assert coefficients.shape == (3, 9)
    assert result.image.shape == image.shape
    np.testing.assert_array_equal(result.image[~valid], image[~valid])
    np.testing.assert_allclose(result.image[valid], 0.776, atol=1e-6)
    np.testing.assert_allclose(result.image, image * result.gain, atol=1e-7)
    np.testing.assert_array_equal(image, original)
    assert not result.diagnostics["geometry_changed"]
    assert not result.diagnostics["content_generation"]
    assert result.diagnostics["spherical_harmonic_basis"][0] == "Y00"


def test_capture_api_has_only_photo_and_missing_models_fail(tmp_path):
    assert list(inspect.signature(PhotoScanner.scan).parameters) == [
        "self",
        "photo",
    ]

    with pytest.raises(FileNotFoundError, match="Trained scanner assets are missing"):
        PhotoScanner(ScanModelAssets.from_directory(tmp_path))


def test_photo_only_profile_is_installation_configuration():
    assets = ScanModelAssets()

    assert assets.grid.parent.name == "oneshotscan-forward-uniform-8000-v2"
    assert assets.aspect.parent.name == "oneshotscan-image-aspect-6000-v2"
    assert assets.correction.parent.name == "oneshotscan-raw-sh-roi-correction-8000"
    assert all(path.name == "best.pt" for path in vars(assets).values())
    assert list(inspect.signature(PhotoScanner.scan).parameters) == [
        "self",
        "photo",
    ]


def test_sh_backward_is_finite_without_rgb_output():
    model = SphericalLightingNet()
    image = torch.rand(2, 3, 32, 24)
    normals = torch.zeros_like(image)
    normals[:, 2] = 1
    valid = torch.ones(2, 1, 32, 24)
    coefficients = model(image, normals, valid)
    field = model.field(coefficients, normals)
    loss = (field - 0.4).abs().mean()
    loss.backward()

    assert coefficients.shape == (2, 3, 9)
    assert torch.isfinite(model.head.weight.grad).all()
    assert model.head.weight.grad.abs().sum() > 0


def test_geometry_and_complete_installations_resolve_their_own_assets(tmp_path):
    from oneshotscan.pipeline.scanner import ModelAssets

    geometry = ModelAssets.from_directory(tmp_path)
    complete = ScanModelAssets.from_directory(tmp_path)
    assert set(vars(geometry)) == {"boundary", "aspect", "grid", "roi"}
    assert set(vars(complete)) == {
        "boundary",
        "aspect",
        "grid",
        "roi",
        "lighting",
        "correction",
    }

    for name, path in vars(geometry).items():
        assert path == tmp_path / (name + ".pt")
        assert getattr(complete, name) == path
