import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oneshotscan.geometry.compact_grid import CompactGridConfig, CompactGridNet
from oneshotscan.lighting.conditioned_illumination import ConditionedCorrectionNet
from oneshotscan.deployment.runtime import (
    StageInputs,
    benchmark_stage,
    compare_outputs,
    export_stage,
    model_resources,
)
from oneshotscan.lighting.spherical_lighting import SphericalLightingNet


PROJECT = Path(__file__).resolve().parents[1]


class CountedLayers(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(2, 4, 3, padding=1, bias=False)
        self.transpose = torch.nn.ConvTranspose2d(4, 3, 2, stride=2, bias=False)
        self.linear = torch.nn.Linear(3, 5, bias=False)

    def forward(self, image):
        image = self.transpose(self.conv(image))
        return self.linear(image.mean(dim=(2, 3)))


def test_resource_counts_include_transposed_input_contributions():
    model = CountedLayers().train()
    stage = StageInputs(
        "counted", model, (torch.ones(1, 2, 4, 5),), ("image",), ("output",)
    )
    report = model_resources(stage)

    assert report["mac_breakdown"] == {
        "conv2d": 1 * 4 * 4 * 5 * 2 * 3 * 3,
        "conv_transpose2d": 1 * 4 * 4 * 5 * 3 * 2 * 2,
        "linear": 5 * 3,
    }
    assert report["conv_linear_macs"] == sum(report["mac_breakdown"].values())
    assert report["parameters"] == 4 * 2 * 3 * 3 + 4 * 3 * 2 * 2 + 5 * 3
    assert report["largest_observed_module_output_tensor_bytes"] == 1 * 3 * 8 * 10 * 4
    assert model.training

    timing = benchmark_stage(stage, warmup=0, repetitions=2)

    assert timing["repetitions"] == 2
    assert timing["median_ms"] >= 0
    assert not timing["mobile_latency_measured"]

    with pytest.raises(ValueError, match="positive repetitions"):
        benchmark_stage(stage, repetitions=0)


def test_export_comparison_preserves_failures_and_rejects_nonfinite_values():
    reference = (torch.zeros(1, 2),)
    passed = compare_outputs(reference, [np.zeros((1, 2))], ("coordinates",))
    failed = compare_outputs(reference, [np.ones((1, 2))], ("coordinates",))

    assert passed["result"] == "pass"
    assert failed["result"] == "fail"
    assert failed["outputs"]["coordinates"]["max_absolute_error"] == 1

    with pytest.raises(FloatingPointError, match="Nonfinite"):
        compare_outputs(reference, [np.array([[np.nan, 0]])], ("coordinates",))

    with pytest.raises(ValueError, match="shape"):
        compare_outputs(reference, [np.zeros(2)], ("coordinates",))

    with pytest.raises(ValueError, match="count"):
        compare_outputs(reference, [], ("coordinates",))


def test_grid_sh_and_conditioned_correction_export_the_actual_forward_contract(
    tmp_path,
):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    torch.manual_seed(31)
    image = torch.rand(1, 3, 32, 40)
    normals = torch.zeros_like(image)
    normals[:, 2] = 1
    present = torch.ones(1, 1, 32, 40)
    geometry = torch.cat((normals, torch.zeros(1, 5, 32, 40)), dim=1)
    coefficients = torch.zeros(1, 3, 9)
    coefficients[:, :, 0] = 1.8
    stages = (
        StageInputs(
            "grid",
            CompactGridNet(CompactGridConfig(width=8, detail=True)).eval(),
            (torch.rand(1, 4, 256, 256),),
            ("page",),
            ("xy", "shape"),
        ),
        StageInputs(
            "lighting",
            SphericalLightingNet().eval(),
            (image, normals, present),
            ("rgb", "normals", "valid"),
            ("coefficients",),
        ),
        StageInputs(
            "correction",
            ConditionedCorrectionNet().eval(),
            (image, torch.full_like(image, 0.6), present, geometry, coefficients),
            ("rgb", "prior", "support", "geometry", "coefficients"),
            ("field",),
        ),
    )

    for stage in stages:
        path = tmp_path / (stage.name + ".onnx")
        report = export_stage(stage, path)

        assert report["parity"]["result"] == "pass"
        assert path.stat().st_size == report["bytes"]
        assert not report["phone_delegate_validated"]
        assert not report["integer_quantization_validated"]

        with pytest.raises(FileExistsError, match="fresh"):
            export_stage(stage, path)


def test_workload_buckets_validate_size_and_orientation():
    specification = importlib.util.spec_from_file_location(
        "export_photo_models", PROJECT / "scripts/export_photo_models.py"
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)

    assert module.parse_bucket("1200x848") == (1200, 848)
    assert module.parse_bucket("848x1200") == (848, 1200)

    for invalid in ("1201x848", "1200x847", "0x0", "1200", "x", "64x1216"):
        with pytest.raises(argparse.ArgumentTypeError):
            module.parse_bucket(invalid)
