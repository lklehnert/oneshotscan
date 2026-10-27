import importlib.util
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oneshotscan.aspect.data import boundary_from_mask
from oneshotscan.aspect.image import ImageAspectConfig, ImageAspectNet
from oneshotscan.deployment.runtime import StageInputs, export_stage, model_resources
from oneshotscan.geometry.foreground import isolate_foreground
from oneshotscan.geometry.forward_query import ForwardQueryConfig, ImageToPaperNet
from oneshotscan.geometry.recurrent import RecurrentBackwardNet, RecurrentMapConfig
from oneshotscan.geometry.rgb_rectification import rectify_rgb
from oneshotscan.lighting.raw_sh import RawRGBLightingNet, RawSHConfig
from oneshotscan.roi.model import ForegroundROINet, ROIConfig


PROJECT = Path(__file__).resolve().parents[1]


def load_script(name):
    path = PROJECT / "scripts" / (name + ".py")
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def rejection_fixture_geometry(photo):
    height, width = photo.shape[:2]
    row, column = np.meshgrid(
        np.linspace(10, height - 10, 7),
        np.linspace(10, width - 10, 5),
        indexing="ij",
    )
    xy = np.stack((column, row), axis=-1)
    xyz = np.stack((column / width, row / height, np.zeros_like(row)), axis=-1)
    return xy, xyz


@pytest.mark.parametrize(
    "pyramid_context,fold_latent,spatial_refinement",
    [
        (False, 0, False),
        (True, 0, False),
        (True, 16, False),
        (False, 0, True),
        (True, 16, True),
    ],
)
def test_cached_query_exports_partition_parameters_and_match_full_forward(
    tmp_path, pyramid_context, fold_latent, spatial_refinement
):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    module = load_script("export_photo_models")
    model = ImageToPaperNet(
        ForwardQueryConfig(
            input_size=128,
            pyramid_context=pyramid_context,
            fold_latent=fold_latent,
            spatial_refinement=spatial_refinement,
        )
    ).eval()
    if model.spatial_refiner is not None:
        with torch.no_grad():
            model.spatial_refiner.head.weight.normal_(std=0.01)

    encoder = module.QueryEncoder(model).eval()
    decoder = module.QueryDecoder(model).eval()
    rgb = torch.rand(1, 3, 128, 128)
    mask = torch.ones(1, 1, 128, 128)
    xy = torch.rand(1, 97, 2)

    with torch.inference_mode():
        encoded = encoder(rgb, mask)
        decoder_inputs = (*encoded[:2], xy, *encoded[2:])
        split = decoder(*decoder_inputs)
        complete = model(rgb, mask, xy)

    for actual, expected in zip(split, complete, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    encoder_ids = {id(value) for value in encoder.parameters()}
    decoder_ids = {id(value) for value in decoder.parameters()}
    assert not encoder_ids & decoder_ids
    assert encoder_ids | decoder_ids == {id(value) for value in model.parameters()}
    encoded_names = ("condition", "local_features")
    decoder_names = (*encoded_names, "image_xy")

    if spatial_refinement:
        encoded_names += ("coordinate_refinement",)
        decoder_names += ("coordinate_refinement",)

    stages = (
        StageInputs(
            "encode",
            encoder,
            (rgb, mask),
            ("foreground_rgb", "mask"),
            encoded_names,
        ),
        StageInputs(
            "decode",
            decoder,
            decoder_inputs,
            decoder_names,
            ("paper_uv", "shape"),
        ),
    )
    counts = []

    for stage in stages:
        counts.append(model_resources(stage)["parameters"])
        report = export_stage(stage, tmp_path / (stage.name + ".onnx"))
        assert report["parity"]["result"] == "pass"

    assert sum(counts) == sum(parameter.numel() for parameter in model.parameters())


@pytest.mark.parametrize("backend", ["forward", "recurrent"])
def test_photo_only_export_prepares_current_geometry_and_raw_rgb_signatures(backend):
    module = load_script("export_photo_models")
    photo = np.full((140, 100, 3), 0.8, dtype=np.float32)
    mask = np.zeros(photo.shape[:2], dtype=bool)
    mask[20:120, 15:85] = True
    boundary = boundary_from_mask(mask)
    query = (
        RecurrentBackwardNet(
            RecurrentMapConfig(input_size=128, grid_rows=13, grid_cols=9, iterations=2)
        )
        if backend == "recurrent"
        else ImageToPaperNet(ForwardQueryConfig(input_size=128))
    ).eval()
    roi_size = 256 if backend == "recurrent" else 128
    prepared = isolate_foreground(photo, boundary, input_size=128)
    local = np.array([[0.3, 0.4, 1], [0.6, 0.7, 1]], dtype=np.float32)
    projected = local @ prepared.unit_to_photo.T
    photo_queries = projected[:, :2] / projected[:, 2:]
    scanner = SimpleNamespace(
        geometry=SimpleNamespace(
            grid_backend=backend,
            boundary=torch.nn.Conv2d(3, 1, 1),
            aspect=ImageAspectNet(ImageAspectConfig(input_size=128, width=8)),
            roi=ForegroundROINet(ROIConfig(input_size=roi_size, width=8)),
            grid=SimpleNamespace(model=query),
        ),
        lighting=SimpleNamespace(sh=RawRGBLightingNet(RawSHConfig(input_size=128))),
    )
    stages = module.geometry_stages(
        scanner,
        photo,
        {"boundary": boundary, "grid": {"image_query_xy": photo_queries}},
    )
    mapping_names = (
        ["recurrent-mapping"]
        if backend == "recurrent"
        else ["query-encoder", "query-decoder"]
    )
    assert [stage.name for stage in stages] == [
        "boundary",
        "aspect",
        "roi",
    ] + mapping_names
    assert stages[2].inputs[0].shape[-2:] == (roi_size, roi_size)
    assert stages[1].input_names == (
        "foreground_rgb",
        "foreground_mask",
        "boundary_features",
    )
    if backend == "recurrent":
        assert stages[-1].input_names == ("foreground_rgb", "foreground_mask")
        assert stages[-1].output_names == ("source_xy", "relative_shape")
        assert stages[-1].inputs[0].shape[-2:] == (128, 128)
        resources = model_resources(stages[-1])
        assert resources["parameters"] == sum(p.numel() for p in query.parameters())
        assert resources["conv_linear_macs"] > 0
        assert resources["output_shapes"] == [[1, 2, 13, 9], [1, 3, 13, 9]]
    else:
        torch.testing.assert_close(
            stages[-1].inputs[-1][0], torch.from_numpy(local[:, :2])
        )

    raw = module.raw_lighting_stage(scanner, photo)
    assert raw.input_names == ("original_photo",)
    np.testing.assert_array_equal(raw.inputs[0][0].numpy().transpose(1, 2, 0), photo)
    assert "intrinsics" not in inspect.signature(module.export_models).parameters


def test_quality_tool_distinguishes_native_and_normalized_source_errors():
    module = load_script("evaluate_photo_scanner")
    photo = np.full((140, 100, 3), 0.8, dtype=np.float32)
    mask = np.zeros(photo.shape[:2], dtype=bool)
    mask[20:120, 15:85] = True
    row, column = np.meshgrid(
        np.linspace(20, 119, 9), np.linspace(15, 84, 7), indexing="ij"
    )
    truth = np.stack((column, row), axis=-1)
    predicted = truth + [1, 2]
    xyz = np.stack((column / 100, row / 100, np.zeros_like(row)), axis=-1)
    restored = rectify_rgb(photo, {"mask": mask}, {"xy": predicted}, 69 / 99)
    illumination = SimpleNamespace(
        image=restored.result.image.copy(),
        gain=np.ones_like(restored.result.image),
        valid=restored.result.valid,
    )
    result = {
        "grid": {"xy": predicted},
        "aspect": {"width_over_height": 69 / 99},
        "boundary": {"mask": mask},
        "restoration": restored,
        "illumination": illumination,
        "diagnostics": {"timing_ms": {"complete_pipeline": 1.0}},
    }
    record, errors = module.score_prediction(result, photo, mask, truth, xyz, None)
    assert record["grid_error_source_px"]["median"] == pytest.approx(
        np.sqrt(5), abs=1e-5
    )
    expected = np.linalg.norm(np.array([1, 2]) * [320 / 100, 320 / 140])
    assert record["grid_error_320eq_px"]["median"] == pytest.approx(expected, abs=1e-5)
    assert record["source_pixel_replay_exact"]
    assert record["illumination_gain_replay_exact"]
    assert len(errors["dense_source"]) == np.prod(module.METRIC_HW)


def test_quality_tool_keeps_rejected_photos_and_passes_only_rgb(tmp_path, monkeypatch):
    module = load_script("evaluate_photo_scanner")
    photo = np.full((140, 100, 3), 0.8, dtype=np.float32)
    received = []
    annotation_xy, xyz = rejection_fixture_geometry(photo)

    class Pages:
        entries = [{"id": "development-fixture"}]
        samples = [{"xyz": xyz}]

        def __len__(self):
            return 1

        def composition(self, index, *, return_reference):
            assert index == 0 and return_reference
            return photo, np.ones(photo.shape[:2]), annotation_xy, None

    class Scanner:
        def __init__(self, assets, *, device, grid_backend):
            self.geometry = SimpleNamespace(hashes={})
            self.lighting = SimpleNamespace(hashes={})

        def scan(self, image):
            received.append(image)
            raise ValueError("intentional rejection fixture")

    monkeypatch.setattr(module, "RGBPages", lambda *args: Pages())
    monkeypatch.setattr(module, "PhotoScanner", Scanner)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    report = module.evaluate(manifest, tmp_path / "evaluation")
    assert len(received) == 1 and received[0] is photo
    assert report["protocol"]["input_contract"] == ["unmarked RGB photograph"]
    assert not report["protocol"]["camera_intrinsics_used"]
    assert report["captures"] == report["rejected"] == 1
    assert report["accepted"] == 0
    assert report["all_capture_map_recall_3_source_px"] == 0
    assert report["relative_aspect_error_all_captures"]["median"] == 24
    assert not report["all_source_replay_exact"]
    assert "camera_metadata" not in inspect.signature(module.evaluate).parameters


def test_geometry_evaluator_counts_boundary_failures_without_lighting(
    tmp_path, monkeypatch
):
    module = load_script("evaluate_query_geometry")
    photo = np.full((140, 100, 3), 0.8, dtype=np.float32)
    received = []
    annotation_xy, xyz = rejection_fixture_geometry(photo)

    class Pages:
        entries = [{"id": "geometry-fixture"}]
        samples = [{"xyz": xyz}]

        def __len__(self):
            return 1

        def composition(self, index):
            return photo, np.ones(photo.shape[:2]), annotation_xy

    class Scanner:
        def __init__(self, assets, *, device, grid_backend):
            assert grid_backend == "forward"
            self.hashes = {"grid": "numerical rejection fixture"}

        def scan(self, image):
            received.append(image)
            raise ValueError("intentional folded-grid rejection")

    monkeypatch.setattr(module, "validation_pages", lambda *args: Pages())
    monkeypatch.setattr(module, "GeometryScanner", Scanner)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    report = module.evaluate(manifest, tmp_path / "geometry", frame="square-stress")
    assert len(received) == 1 and received[0] is photo
    assert report["rejected"] == report["captures"] == 1
    assert report["accepted"] == 0
    assert report["protocol"]["complete_validation_split"]
    assert not report["protocol"]["illumination_applied"]
    assert not report["protocol"]["camera_intrinsics_used"]
    assert report["relative_aspect_error_all_captures"]["median"] == 24
    assert report["material_lines"]["rejected_captures"] == 1


def test_raw_sh_and_roi_correction_float_exports_match_outputs(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from oneshotscan.lighting.mobile_correction import MobileCorrectionConfig
    from oneshotscan.lighting.roi_correction import ROICorrectionNet

    raw = RawRGBLightingNet(RawSHConfig(input_size=128, width=8)).eval()
    correction = ROICorrectionNet(
        config=MobileCorrectionConfig(width=8, detail_width=4)
    ).eval()
    image = torch.rand(1, 3, 96, 64)
    geometry = torch.rand(1, 8, 96, 64)
    stages = (
        StageInputs("raw-sh", raw, (image,), ("original_photo",), ("coefficients",)),
        StageInputs(
            "roi-correction",
            correction,
            (
                image,
                torch.full_like(image, 0.7),
                torch.ones(1, 1, 96, 64),
                geometry,
                torch.rand(1, 3, 9),
                torch.rand(1, 1, 96, 64),
            ),
            ("scan", "prior", "support", "geometry", "coefficients", "roi"),
            ("illumination_field",),
        ),
    )

    for stage in stages:
        report = export_stage(stage, tmp_path / (stage.name + ".onnx"))
        assert report["parity"]["result"] == "pass"
        assert not report["phone_delegate_validated"]
        assert not report["integer_quantization_validated"]


def test_high_resolution_lighting_bounds_network_work_and_preserves_native_gain(
    monkeypatch,
):
    import oneshotscan.lighting.roi_correction as module
    from oneshotscan.lighting.mobile_correction import MobileCorrectionConfig

    received = {}
    monkeypatch.setattr(module, "MAX_CORRECTION_EDGE", 64)

    class SH(torch.nn.Module):
        config = RawSHConfig(input_size=128, width=8)

        def forward(self, image):
            received["raw"] = tuple(image.shape)
            return image.new_ones((1, 3, 9))

    class Correction(torch.nn.Module):
        config = MobileCorrectionConfig(width=8, detail_width=4)

        def forward(self, image, prior, support, geometry, coefficients, roi):
            received["correction"] = tuple(image.shape)
            received["geometry"] = tuple(geometry.shape)
            received["roi"] = tuple(roi.shape)
            return torch.full_like(image, 0.6)

    lighting = module.RawLightingStages.__new__(module.RawLightingStages)
    lighting.sh = SH().eval()
    lighting.correction = Correction().eval()
    lighting.device = torch.device("cpu")
    lighting.hashes = {"purpose": "work-resolution regression fixture"}
    raw = np.full((151, 113, 3), 0.7, dtype=np.float32)
    image = np.full((137, 95, 3), 0.4, dtype=np.float32)
    image_before = image.copy()
    valid = np.ones(image.shape[:2], dtype=bool)
    valid[:2] = False
    roi = valid.astype(np.float32) * 0.3
    row, column = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 7), indexing="ij")
    shape = np.stack((column, row, np.zeros_like(row)), axis=-1)
    result, coefficients = lighting.correct(
        raw,
        image,
        valid,
        {"xy": shape[..., :2] * 100 + 10, "shape_canonical": shape},
        roi,
    )

    assert received["raw"] == (1, 3, 128, 128)
    assert max(received["correction"][-2:]) == 64
    assert received["geometry"][-2:] == received["correction"][-2:]
    assert received["roi"][-2:] == received["correction"][-2:]
    assert result.image.shape == result.gain.shape == image.shape
    assert result.diagnostics["maximum_field_network_edge"] == 64
    assert result.diagnostics["gain_application_hw"] == [137, 95]
    assert coefficients.shape == (3, 9)
    np.testing.assert_array_equal(image, image_before)
    np.testing.assert_array_equal(result.image[~valid], image[~valid])
    np.testing.assert_array_equal(result.gain[~valid], 1)
    np.testing.assert_array_equal(result.image, np.clip(image * result.gain, 0, 1))


def test_high_resolution_output_sizing_has_no_1200_pixel_cap():
    from oneshotscan.geometry.rgb_rectification import automatic_output_shape
    from oneshotscan.lighting.roi_correction import lighting_work_size

    row, column = np.meshgrid(
        np.linspace(10, 5860, 9), np.linspace(10, 4146, 7), indexing="ij"
    )
    grid = np.stack((column, row), axis=-1)
    shape = automatic_output_shape(210 / 297, grid)
    assert max(shape) == 5850
    assert (shape[1] - 1) / (shape[0] - 1) == pytest.approx(210 / 297, abs=1e-4)
    assert max(lighting_work_size(shape)) == 1200
