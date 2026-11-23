"""Benchmark raw rendering and require exact CPU/CUDA parity (no models)."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np
from PIL import Image

from oneshotscan.data.io import read_rgb
from oneshotscan.pipeline.raw_scan import render_raw, source_digest

ARCHIVE = Path("docs/data/raw-scanner-v4/localization/warpdoc")
WARP_CASES = ("fold-0001", "random-0000", "random-0001", "rotate-0000", "rotate-0001")


def benchmark(photo, grid, shape, alignment, repeats, tile_rows, historical=None):
    def render(device):
        start = perf_counter()
        result = render_raw(
            photo, grid, shape, alignment=alignment, tile_rows=tile_rows, device=device
        )
        return result, (perf_counter() - start) * 1000

    (reference, support), _ = render("cpu")
    if historical is not None:
        with Image.open(historical / "scan.png") as expected:
            np.testing.assert_array_equal(
                np.rint(np.clip(reference, 0, 1) * 255).astype(np.uint8),
                np.asarray(expected),
            )
        with Image.open(historical / "valid.png") as expected:
            np.testing.assert_array_equal(
                support.astype(np.uint8) * 255, np.asarray(expected)
            )

    def verify(result):
        rendered, valid = result
        np.testing.assert_array_equal(valid, support)
        np.testing.assert_array_equal(
            rendered.view(np.uint32), reference.view(np.uint32)
        )

    result, first_cuda_ms = render("cuda")
    verify(result)
    del result

    times = {"cpu": [], "cuda": []}
    for i in range(repeats):
        for device in (("cpu", "cuda") if i % 2 == 0 else ("cuda", "cpu")):
            result, elapsed = render(device)
            times[device].append(elapsed)
            verify(result)
            del result

    return {
        "source_hw": list(photo.shape[:2]),
        "output_hw": list(shape),
        "grid_hw": list(grid.shape[:2]),
        "alignment": alignment,
        "valid_pixels": int(support.sum()),
        "exact_float32_bits_and_mask": True,
        "historical_png_pixels_match": True if historical is not None else None,
        "first_cuda_ms": first_cuda_ms,
        "wall_ms": times,
        "median_speedup": median(times["cpu"]) / median(times["cuda"]),
    }


def warpdoc_cases(directory):
    for case in WARP_CASES:
        category, index = case.split("-")
        photo = read_rgb(directory / "image" / category / f"{index}.jpg")
        source_sha256 = source_digest(photo)
        record = json.loads((ARCHIVE / case / "prediction-record.json").read_text())

        for arm in ("balanced", "framed", "localized"):
            name = f"warpdoc/{case}/{arm}"
            method = record["methods"][arm]
            if method["failure"] is not None and method["map_file"] is None:
                yield name, None, None, {"archived_rejection": method["failure"]}
                continue

            historical = ARCHIVE / case / arm
            diagnostics = json.loads((historical / "diagnostics.json").read_text())
            if source_sha256 != diagnostics["source_sha256"]:
                raise ValueError(
                    f"{case}/{arm}: source RGB hash does not match the archive"
                )

            path = historical / "backward-map.npz"
            with np.load(path, allow_pickle=False) as data:
                grid = data["xy"]
                shape = tuple(int(n) for n in data["output_hw"])
                alignment = str(data["grid_alignment"].item())
            identity = {
                "source_sha256": source_sha256,
                "map_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            yield name, (
                photo,
                grid,
                shape,
                alignment,
            ), historical, identity


def synthetic_cases():
    # 12 MP source, with a bent grid that also crosses the photo boundary.
    photo = np.random.default_rng(2301).integers(
        0, 256, (4000, 3000, 3), dtype=np.uint8
    )
    x, y = np.meshgrid(np.linspace(-80, 2900, 31), np.linspace(40, 4020, 45))
    grid = np.stack([x + 60 * np.sin(y / 510), y + 52 * np.cos(x / 496)], axis=-1)
    for alignment in ("endpoints", "opencv"):
        yield f"synthetic/{alignment}", (photo, grid, (2400, 1700), alignment), None, {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--warpdoc-directory", type=Path, help="Original WarpDoc check set"
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--tile-rows", type=int, default=128)
    args = parser.parse_args()
    if args.repeats < 1 or args.tile_rows < 1:
        parser.error("--repeats and --tile-rows must be positive")

    # Keep the import/context/JIT cost in the first CUDA sample, not the medians.
    cases = (
        synthetic_cases()
        if args.warpdoc_directory is None
        else warpdoc_cases(args.warpdoc_directory)
    )
    reports = {}
    for name, inputs, historical, identity in cases:
        if inputs is None:
            reports[name] = identity
            continue

        reports[name] = (
            benchmark(*inputs, args.repeats, args.tile_rows, historical=historical)
            | identity
        )

    import cupy as cp

    runtime = cp.cuda.runtime
    cpu = next(
        (
            line.partition(":")[2].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        platform.machine(),
    )
    print(
        json.dumps(
            {
                "cpu": cpu,
                "gpu": runtime.getDeviceProperties(runtime.getDevice())[
                    "name"
                ].decode(),
                "cuda_driver": runtime.driverGetVersion(),
                "cuda_runtime": runtime.runtimeGetVersion(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "cupy": cp.__version__,
                "tile_rows": args.tile_rows,
                "repeats": args.repeats,
                "cases": reports,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
