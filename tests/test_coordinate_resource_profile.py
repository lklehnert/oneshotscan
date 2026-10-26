"""Resource reports must partition the cached coordinate-network workload."""

import importlib.util
from pathlib import Path

import pytest
import torch

from oneshotscan.geometry.forward_query import ForwardQueryConfig


@pytest.fixture
def profiler(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(directory))
    specification = importlib.util.spec_from_file_location(
        "profile_geometry_variants", directory / "profile_geometry_variants.py"
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_profile_partitions_cached_work_and_keeps_decoder_cost_resolution_independent(
    profiler,
):
    reports = []

    for input_size in (128, 256):
        config = ForwardQueryConfig(
            input_size=input_size, pyramid_context=True, spatial_refinement=True
        )
        reports.append(
            profiler.profile_variant(config, "cpu", queries=23, repetitions=1)
        )

    small, large = reports

    for stages in reports:
        encoder = stages["cached-encoder"]["resources"]
        decoder = stages["query-decoder"]["resources"]
        combined = stages["combined-network"]["resources"]

        for quantity in ("parameters", "parameter_bytes", "conv_linear_macs"):
            assert encoder[quantity] + decoder[quantity] == combined[quantity]

        assert len(encoder["output_shapes"]) == 3
        assert decoder["output_shapes"] == [[1, 23, 2], [1, 23, 3]]
        assert not stages["combined-network"]["desktop_runtime"][
            "mobile_latency_measured"
        ]

    assert (
        small["combined-network"]["resources"]["parameters"]
        == large["combined-network"]["resources"]["parameters"]
    )
    assert (
        small["query-decoder"]["resources"]["conv_linear_macs"]
        == large["query-decoder"]["resources"]["conv_linear_macs"]
    )
    assert (
        small["cached-encoder"]["resources"]["conv_linear_macs"]
        < large["cached-encoder"]["resources"]["conv_linear_macs"]
    )


@pytest.mark.parametrize("queries,repetitions", [(0, 1), (True, 1), (1, 0)])
def test_profile_rejects_invalid_workloads_before_output_creation(
    profiler, tmp_path, queries, repetitions
):
    output = tmp_path / "invalid.json"

    with pytest.raises(ValueError, match="positive"):
        profiler.profile(output, device="cpu", queries=queries, repetitions=repetitions)

    assert not output.exists()
