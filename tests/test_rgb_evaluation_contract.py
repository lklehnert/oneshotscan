import numpy as np
import pytest

from oneshotscan.evaluation.rgb_scanner import (
    make_rgb_scanner,
    save_rgb_example,
    target_status,
)
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


def test_saved_examples_preserve_actual_sampling_cues_and_raw_illumination(tmp_path):
    photo = np.full((180, 240, 3), 0.9, dtype=np.float32)
    y, x = np.meshgrid(np.linspace(20, 159, 9), np.linspace(20, 219, 7), indexing="ij")
    grid = np.stack((x, y), axis=-1)
    cues = [[20.0, 20.0], [219.0, 159.0]]
    result = render_geometry_prediction(
        photo,
        grid,
        1.4,
        diagnostics={"source_cue_xy": cues, "timing_ms": {"geometry_total": 1.0}},
        maximum_output_edge=256,
    )
    output = tmp_path / "example"
    save_rgb_example(output, photo, result)

    with np.load(output / "geometry.npz", allow_pickle=False) as arrays:
        assert (
            arrays["source_sample_counts"].sum()
            == result["restoration"].backward.valid.sum()
        )
        np.testing.assert_array_equal(
            arrays["illumination"], result["restoration"].illumination
        )
        np.testing.assert_array_equal(
            arrays["backward_xy"], result["restoration"].backward.xy
        )
        np.testing.assert_array_equal(arrays["constraint_cue_source_xy"], cues)

    for filename in (
        "input.png",
        "sampled-points.png",
        "source-sampling-density.png",
        "constraint-cue-density.png",
        "scan.png",
        "illumination.png",
        "corrected.png",
    ):
        assert (output / filename).is_file()


@pytest.mark.parametrize(
    "captures, complete, median, p95, achieved",
    [
        (126, True, 0.9, 1.9, True),
        (3, False, 0.01, 0.02, False),
        (126, False, 0.1, 0.2, False),
        (126, True, 1.0, 1.9, False),
        (126, True, 0.9, 2.0, False),
    ],
)
def test_native_target_keeps_strict_bounds_and_complete_split(
    captures, complete, median, p95, achieved
):
    report = {
        "captures": captures,
        "protocol": {"complete_validation_split": complete},
        "map_error_source_px_all_captures": {"median": median, "p95": p95},
    }
    assert target_status(report)["achieved"] is achieved


@pytest.mark.parametrize("method", ["cylinder", "cylinder-boundary"])
def test_weight_free_methods_reject_checkpoint_before_loading_any_file(method):
    with pytest.raises(ValueError, match="does not accept a checkpoint"):
        make_rgb_scanner(method, checkpoint="missing.pt")


def test_state_space_requires_an_explicit_checkpoint():
    with pytest.raises(ValueError, match="requires a checkpoint"):
        make_rgb_scanner("state-space")


def test_cylinder_factory_preserves_the_control_setting():
    assert make_rgb_scanner("cylinder").use_content is True
    assert make_rgb_scanner("cylinder-boundary").use_content is False
