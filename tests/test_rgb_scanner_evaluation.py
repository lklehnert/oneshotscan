import numpy as np
import pytest

from oneshotscan.evaluation.rgb_scanner import save_rgb_example, target_status
from oneshotscan.pipeline.whitespace_scanner import WhitespaceGeometryScanner


def test_example_arrays_preserve_actual_samples_and_raw_illumination(tmp_path):
    photo = np.full((180, 240, 3), 0.15, dtype=np.float32)
    photo[20:160, 20:220] = 0.9
    scanner = WhitespaceGeometryScanner(analysis_edge=128, maximum_output_edge=128)
    result = scanner.scan(photo)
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

    for filename in (
        "input.png",
        "sampled-points.png",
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
def test_native_target_requires_strict_bounds_and_the_complete_split(
    captures, complete, median, p95, achieved
):
    report = {
        "captures": captures,
        "protocol": {"complete_validation_split": complete},
        "map_error_source_px_all_captures": {"median": median, "p95": p95},
    }
    assert target_status(report)["achieved"] is achieved
