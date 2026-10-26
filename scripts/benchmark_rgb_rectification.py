"""Measure classical resampling on a known synthetic page."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import cv2
import numpy as np

from oneshotscan.data.io import write_json
from oneshotscan.geometry.resample import bilinear_samples
from oneshotscan.geometry.rgb_rectification import rectify_rgb


PROJECT = Path(__file__).resolve().parents[1]


def fixture(long_edge):
    """Keep a known page rectangle and fine rules inside a contrasting background."""
    if not isinstance(long_edge, int) or not 128 <= long_edge <= 8192:
        raise ValueError("Fixture long edge must be an integer from 128 to 8192")

    page_height = long_edge + 1
    page_width = round(long_edge * 210 / 297) + 1
    margin = 40
    height, width = page_height + 2 * margin, page_width + 2 * margin
    photo = np.full((height, width, 3), [255, 0, 255], dtype=np.uint8)
    mask = np.zeros((height, width), dtype=bool)
    mask[margin:-margin, margin:-margin] = True
    paper = photo[margin:-margin, margin:-margin]
    paper[:] = [235, 240, 245]
    paper[20:-20:31, 20:-20] = [16, 20, 24]
    paper[20:-20, 20:-20:47] = [32, 40, 48]
    row, column = np.meshgrid(
        np.linspace(margin, margin + page_height - 1, 17),
        np.linspace(margin, margin + page_width - 1, 13),
        indexing="ij",
    )
    grid = np.stack((column, row), axis=-1)
    return photo, {"mask": mask}, grid, (page_width - 1) / (page_height - 1)


def benchmark(long_edge, output):
    output = Path(output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Resampling measurement requires a fresh report path")

    photo, boundary, grid, aspect = fixture(long_edge)
    cv2.setNumThreads(2)
    started = time.perf_counter()
    restored = rectify_rgb(photo, boundary, {"xy": grid}, aspect)
    elapsed = time.perf_counter() - started
    image = restored.result.image
    height, width = image.shape[:2]
    rng = np.random.default_rng(71)
    rows = rng.integers(3, height - 3, 4096)
    columns = rng.integers(3, width - 3, 4096)
    coordinates = restored.backward.xy[rows, columns]

    # bilinear_samples preserves uint8 input units; normalize the small result.
    probes_uint8_units, inside = bilinear_samples(photo, coordinates)
    probes = probes_uint8_units / 255.0
    maximum_probe_error = float(np.max(np.abs(image[rows, columns] - probes)))
    edge = np.concatenate((image[0], image[-1], image[:, 0], image[:, -1]))
    expected_edge = np.array([235, 240, 245], dtype=np.float32) / 255
    maximum_edge_error = float(np.max(np.abs(edge - expected_edge)))

    if (
        not restored.result.valid.all()
        or not inside.all()
        or maximum_probe_error > 1e-7
        or maximum_edge_error > 1e-7
        or restored.backward.diagnostics["predicted_mask_footprint_coverage"] != 1
    ):
        raise AssertionError("Full-page coverage or source-pixel replay failed")

    source_paths = [
        Path(__file__),
        PROJECT / "src/oneshotscan/geometry/interpolation.py",
        PROJECT / "src/oneshotscan/geometry/resample.py",
        PROJECT / "src/oneshotscan/geometry/rgb_rectification.py",
    ]
    resident_arrays = {
        "source_uint8": photo.nbytes,
        "source_mask": boundary["mask"].nbytes,
        "backward_xy": restored.backward.xy.nbytes,
        "backward_valid": restored.backward.valid.nbytes,
        "backward_support": restored.backward.support.nbytes,
        "output_float32_rgb": image.nbytes,
        "output_valid": restored.result.valid.nbytes,
    }
    report = {
        "schema": "oneshotscan-source-native-resampling-measurement-v1",
        "fixture": "known rectangular paper with fine rules on magenta background",
        "scope": "classical geometry only; excludes model and quality evaluation",
        "training_data_used": False,
        "execution": "remote Linux CPU, two OpenCV/BLAS threads",
        "requested_source_page_long_edge_px": long_edge,
        "input_hw": list(photo.shape[:2]),
        "output_hw": list(image.shape[:2]),
        "width_over_height": aspect,
        "elapsed_seconds": elapsed,
        "peak_process_rss_bytes": (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        ),
        "retained_arrays_bytes": resident_arrays,
        "retained_arrays_total_bytes": sum(resident_arrays.values()),
        "random_interior_source_replay_count": len(rows),
        "random_interior_source_replay_max_abs_error": maximum_probe_error,
        "border_source_replay_max_abs_error": maximum_edge_error,
        "all_output_valid": bool(restored.result.valid.all()),
        "predicted_mask_footprint_coverage": restored.backward.diagnostics[
            "predicted_mask_footprint_coverage"
        ],
        "map": restored.backward.diagnostics,
        "sampling": restored.result.diagnostics,
        "phone_latency_measured": False,
        "physical_dpi_verified": False,
        "memory_limit": (
            "row tiles bound intermediate map arrays; returned image and dense map "
            "remain proportional to output pixels"
        ),
        "source_sha256": {
            str(path.relative_to(PROJECT)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in source_paths
        },
    }
    write_json(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long-edge", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(benchmark(arguments.long_edge, arguments.output), indent=2))


if __name__ == "__main__":
    main()
