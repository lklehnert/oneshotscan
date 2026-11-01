"""Geometry, source-pixel and split controls for new physical training views."""

import copy

import numpy as np
import pytest
import torch

from oneshotscan.data.physical_rebend import (
    PhysicalBendPairs,
    RuledSheet,
    flat_sheet,
    projected_sheet_is_regular,
    render_source_sheet,
    sample_sheet,
    shared_camera,
    sheet_target,
)
from oneshotscan.geometry.camera import Camera
from oneshotscan.geometry.render import rasterize
from oneshotscan.geometry.resample import bilinear_samples
from test_counterfactual_rgb import fake_training_pages


def sheet_example(seed=31):
    return sample_sheet(0.21, 0.297, np.random.default_rng(seed))


def test_strip_segments_and_rulings_preserve_intrinsic_lengths():
    sheet = sheet_example()
    mesh = sheet.mesh()
    xyz = mesh.xyz.reshape(-1, 2, 3)
    lengths = np.linalg.norm(np.diff(xyz[:, 0], axis=0), axis=-1)
    np.testing.assert_allclose(lengths, np.diff(sheet.positions), atol=1e-14)
    ruling = xyz[:, 1] - xyz[:, 0]
    np.testing.assert_allclose(ruling, np.broadcast_to(ruling[0], ruling.shape))
    tangent = np.diff(xyz[:, 0], axis=0)
    np.testing.assert_allclose((tangent * ruling[:-1]).sum(axis=-1), 0, atol=1e-15)
    assert np.ptp(sheet.directions) > 0.2


def test_flat_sheet_preserves_material_distances_at_arbitrary_axis():
    sheet = flat_sheet(sheet_example())
    rng = np.random.default_rng(73)
    uv = rng.random((100, 2))
    material = uv * [sheet.width, sheet.height]
    projected = sheet.xyz(uv)
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(projected, axis=0), axis=-1),
        np.linalg.norm(np.diff(material, axis=0), axis=-1),
        atol=1e-14,
    )
    np.testing.assert_allclose(projected[:, 2], 0)


@pytest.mark.parametrize("seed", [1, 6, 31, 45, 70])
def test_perspective_raster_uv_and_sheet_projection_agree(seed):
    sheet = sheet_example(seed)
    camera = shared_camera(sheet, 128, (1920, 1080), np.random.default_rng(80))
    assert projected_sheet_is_regular(sheet, camera)
    raster = rasterize(sheet.mesh(), camera)
    inside = raster.valid & (raster.uv >= 0).all(-1) & (raster.uv <= 1).all(-1)
    assert inside.sum() > 300
    reconstructed = sheet.xyz(raster.uv[inside])
    xy, _ = camera.project(reconstructed)
    y, x = np.nonzero(inside)
    np.testing.assert_allclose(xy, np.stack((x, y), axis=-1), atol=3e-5)
    np.testing.assert_allclose(reconstructed, raster.xyz[inside], atol=5e-8)
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    corners, _ = camera.project(sheet.xyz(uv))
    assert (corners >= 0).all() and (corners < 127).all()


def test_render_is_a_source_pixel_lookup_with_no_replacement_content():
    sheet = sheet_example()
    camera = shared_camera(sheet, 128, (128, 128), np.random.default_rng(9))
    y, x = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    photo = np.stack((x / 63, y / 63, np.full_like(x, 0.5, dtype=float)), -1)
    v, u = np.meshgrid(np.linspace(0, 1, 17), np.linspace(0, 1, 13), indexing="ij")
    source_xy = np.stack((10 + 40 * u, 9 + 44 * v), -1)
    image, visible = render_source_sheet(photo, source_xy, sheet, camera, [0.2] * 3)
    raster = rasterize(sheet.mesh(), camera)
    expected = np.stack(
        (
            (10 + 40 * raster.uv[..., 0]) / 63,
            (9 + 44 * raster.uv[..., 1]) / 63,
            np.full((128, 128), 0.5),
        ),
        axis=-1,
    )
    np.testing.assert_allclose(image[visible], expected[visible], atol=1e-7)
    np.testing.assert_allclose(image[~visible], 0.2)


def test_foreground_only_sampling_matches_full_frame_reference():
    sheet = sheet_example()
    camera = shared_camera(sheet, 128, (128, 128), np.random.default_rng(9))
    rng = np.random.default_rng(327)
    photo = rng.random((64, 64, 3), dtype=np.float32)
    v, u = np.meshgrid(np.linspace(0, 1, 17), np.linspace(0, 1, 13), indexing="ij")
    source_xy = np.stack((10 + 40 * u, 9 + 44 * v), -1)
    image, supported = render_source_sheet(photo, source_xy, sheet, camera, [0.2] * 3)
    raster = rasterize(sheet.mesh(), camera)
    material = raster.uv
    visible = raster.valid & (material >= 0).all(-1) & (material <= 1).all(-1)
    uv = np.nan_to_num(material, nan=0.5)
    chart_coordinates = uv * np.array(source_xy.shape[1::-1]) - uv
    source, chart_support = bilinear_samples(source_xy, chart_coordinates)
    colors, source_support = bilinear_samples(photo, source)
    expected_support = visible & chart_support & source_support
    expected = np.full((128, 128, 3), 0.2)
    expected[expected_support] = colors[expected_support]
    np.testing.assert_array_equal(supported, expected_support)
    np.testing.assert_array_equal(image, expected.astype(np.float32))


def test_bent_and_flat_pairs_share_randomness_but_change_geometry():
    pages = fake_training_pages()
    bent = PhysicalBendPairs(
        pages, geometry_regime="physical-bend", edge=128, grid_hw=(13, 9)
    )
    flat = PhysicalBendPairs(
        pages, geometry_regime="flat-render", edge=128, grid_hw=(13, 9)
    )
    original = copy.deepcopy(pages.samples)
    rendered = 0
    natural = 0

    for step in range(8):
        bend_record = bent.pair(0, step, intervene=False)
        flat_record = flat.pair(0, step, intervene=False)
        repeated = bent.pair(0, step, intervene=False)
        np.testing.assert_array_equal(bend_record["rgb"], repeated["rgb"])
        assert bend_record["rgb"].shape == (2, 3, 128, 128)
        assert np.isfinite(bend_record["rgb"]).all()
        assert 0 <= bend_record["rgb"].min() <= bend_record["rgb"].max() <= 1
        assert 0 < bend_record["xy_unit"].min() < bend_record["xy_unit"].max() < 1

        if bend_record["geometry_view"] == "natural":
            natural += 1
            np.testing.assert_array_equal(bend_record["rgb"], flat_record["rgb"])
            np.testing.assert_array_equal(
                bend_record["xy_unit"], flat_record["xy_unit"]
            )
        else:
            rendered += 1
            assert flat_record["geometry_view"] == "flat-render"
            assert np.abs(bend_record["xy_unit"] - flat_record["xy_unit"]).max() > 0.001
            assert bend_record["rendered_page_pixels"] > 300

    assert min(natural, rendered) > 0

    for before, after in zip(original, pages.samples, strict=True):
        for name in before:
            np.testing.assert_array_equal(before[name], after[name])


def test_validation_assets_and_appearance_interventions_are_refused():
    pages = fake_training_pages()
    pages.entries[0]["split"] = "validation"

    with pytest.raises(ValueError, match="training split"):
        PhysicalBendPairs(pages, geometry_regime="physical-bend")

    pages.entries[0]["split"] = "train"
    pairs = PhysicalBendPairs(pages, geometry_regime="physical-bend", edge=128)

    with pytest.raises(ValueError, match="original appearance"):
        pairs.pair(0, 0, intervene=True)

    with pytest.raises(ValueError, match="Unknown physical"):
        PhysicalBendPairs(pages, geometry_regime="unknown")


@pytest.mark.parametrize("seed", [7, 21, 39, 54])
def test_targets_project_requested_lattice_and_exact_intrinsic_aspect(seed):
    sheet = sheet_example(seed)
    camera = shared_camera(sheet, 128, (1920, 1080), np.random.default_rng(seed))
    target, log_aspect = sheet_target(sheet, camera, (13, 9))
    corner_uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    corners, _ = camera.project(sheet.xyz(corner_uv))
    origin = int(np.argmin(corners.sum(axis=-1)))
    dense_v, dense_u = np.meshgrid(
        np.linspace(0, 1, 25), np.linspace(0, 1, 25), indexing="ij"
    )
    material = np.stack((dense_u, dense_v), axis=-1)
    rotated = np.rot90(material, origin)[::2, ::3]
    projected, _ = camera.project(sheet.xyz(rotated))
    recovered = target.transpose(1, 2, 0) * 128 - 0.5
    np.testing.assert_allclose(recovered, projected, atol=1e-5)
    expected = sheet.width / sheet.height

    if origin % 2:
        expected = 1 / expected

    np.testing.assert_allclose(np.exp(log_aspect), expected, atol=1e-14)


def test_actual_trainer_records_regime_counts_and_rgb_only_replay(
    tmp_path, monkeypatch
):
    import json

    from oneshotscan.geometry import appearance_training as training
    from oneshotscan.geometry.appearance_invariant_map import AppearanceMapConfig
    from oneshotscan.geometry.resample import resample_bilinear_tiled
    from oneshotscan.pipeline.appearance_scanner import AppearanceInvariantScanner

    pages = fake_training_pages()
    manifest = tmp_path / "manifest.json"
    payload = {"samples": pages.entries}
    manifest.write_text(json.dumps(payload))
    monkeypatch.setattr("oneshotscan.data.rgb_data.RGBPages", lambda *a, **k: pages)
    monkeypatch.setattr(
        "oneshotscan.data.rgb_data.load_rgb_manifest", lambda path: payload
    )
    monkeypatch.setattr(training, "source_hashes", lambda: {"fixture": "physical-v1"})
    configuration = AppearanceMapConfig(
        input_edge=128, grid_rows=13, grid_cols=9, base_channels=16
    )
    monkeypatch.setattr(training, "AppearanceMapConfig", lambda **kw: configuration)
    initial = []

    for regime in ("flat-render", "physical-bend"):
        output = tmp_path / regime
        summary = training.train(
            manifest,
            output,
            arm="natural-control",
            steps=2,
            groups=2,
            seed=10931,
            edge=128,
            device="cpu",
            fixed_eight=True,
            geometry_regime=regime,
        )
        identity = summary["identity"]
        initial.append(identity["initial_state_sha256"])
        assert identity["physical_geometry_regime"] == regime
        assert sum(summary["geometry_views"].values()) == 4
        assert not summary["qualifies_native_scanner_accuracy"]
        state = torch.load(output / "last.pt", weights_only=True)
        assert state["geometry_views"] == summary["geometry_views"]
        scanner = AppearanceInvariantScanner(
            output / "last.pt", maximum_output_edge=128
        )
        photo = pages.samples[0]["rgb"].astype(np.float32) / 255
        result = scanner.scan(photo)
        restoration = result["restoration"]
        replay = resample_bilinear_tiled(photo, restoration.backward)
        np.testing.assert_array_equal(replay.image, restoration.result.image)
        assert (
            scanner.receipt["training_identity"]["physical_geometry_regime"] == regime
        )

    assert initial[0] == initial[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_physical_training_batch_has_finite_cuda_gradients():
    from oneshotscan.geometry.appearance_invariant_map import (
        AppearanceInvariantMap,
        AppearanceMapConfig,
    )
    from oneshotscan.geometry.appearance_training import pair_loss, tensor_batch

    torch.manual_seed(10931)
    model = AppearanceInvariantMap(
        AppearanceMapConfig(input_edge=128, grid_rows=13, grid_cols=9, base_channels=16)
    ).cuda()
    pages = fake_training_pages()
    pairs = PhysicalBendPairs(
        pages, geometry_regime="physical-bend", edge=128, grid_hw=(13, 9)
    )
    records = [pairs.pair(index, 17, intervene=False) for index in (0, 4)]
    pixels, target, aspect = tensor_batch(records, "cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)

    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        predicted, log_aspect = model(pixels)
        loss, _, errors = pair_loss(
            predicted, log_aspect, target, aspect, edge=128, consistency=0
        )
        assert torch.isfinite(loss) and torch.isfinite(errors).all()
        loss.backward()

        for parameter in model.parameters():
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()

        optimizer.step()

    assert any(
        parameter.grad.abs().max() > 0 for parameter in model.encoder.parameters()
    )


def test_training_render_audit_journals_both_arms_and_preserves_existing_output(
    tmp_path, monkeypatch
):
    import json

    from oneshotscan.evaluation import physical_bend_audit

    pages = fake_training_pages()

    class AuditPages:
        entries = pages.entries
        samples = pages.samples
        texture_pixels = pages.texture_pixels

        def __len__(self):
            return len(self.entries)

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"samples": pages.entries}))
    monkeypatch.setattr(physical_bend_audit, "RGBPages", lambda *a, **k: AuditPages())
    output = tmp_path / "audit"
    report = physical_bend_audit.audit(manifest, output, edge=128, limit=2)
    assert not report["qualifies_scanner_accuracy"]
    assert report["training_captures"] == 2
    assert sum(report["counts"].values()) == 4
    assert not report["failures"]
    records = [
        json.loads(line) for line in (output / "records.jsonl").read_text().splitlines()
    ]
    assert len(records) == 4
    assert {record["regime"] for record in records} == {"flat-render", "physical-bend"}
    before = (output / "report.json").read_bytes()

    with pytest.raises(ValueError, match="existing audit"):
        physical_bend_audit.audit(manifest, output, edge=128, limit=2)

    assert (output / "report.json").read_bytes() == before


@pytest.mark.parametrize("mutation", ["directions", "coverage", "nonfinite"])
def test_invalid_sheet_geometry_is_rejected(mutation):
    sheet = sheet_example()
    positions = sheet.positions.copy()
    directions = sheet.directions.copy()

    if mutation == "directions":
        directions[0] = 1.2
    elif mutation == "coverage":
        positions *= 0.5
    else:
        positions[3] = np.nan

    with pytest.raises(ValueError):
        RuledSheet(sheet.width, sheet.height, sheet.angle, positions, directions)


def test_hidden_training_sheet_is_rejected_before_rendering():
    sheet = sheet_example()
    camera = Camera(np.eye(3), np.eye(3), np.array([0, 0, -2.0]), (128, 128))
    assert not projected_sheet_is_regular(sheet, camera)

    with pytest.raises(ValueError, match="hides material"):
        render_source_sheet(
            np.ones((64, 64, 3)), np.zeros((13, 9, 2)), sheet, camera, [0.1] * 3
        )
