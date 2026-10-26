# Source-native classical rectification

The ordinary-photo rectifier selects output dimensions from the predicted aspect
ratio and observed page sampling without a fixed 1200-pixel limit. It evaluates
the classical backward map in 128-row strips. The five learned models and the two
capture inputs—RGB photograph and camera intrinsics—are unchanged.

Each strip uses global material coordinates and a one-row derivative halo.
Grid-cell validity and overlap checks run once per map. Bilinear sampling reads
the source footprint of each strip with a three-pixel halo. Masked interpolation
retains the existing two-pixel edge clamp and excludes background pixels from
its taps. The output domain still covers the complete predicted page boundary;
it is not shrunk to avoid the background.

## Measurements

A known rectangular-page fixture with fine rules produced a 5846 × 4134 image,
approximately the pixel dimensions of A4 at 500 dpi. All output pixels were valid,
the footprint covered the whole fixture page, and 4096 interior source samples
agreed within 3.6 × 10⁻⁸ in normalized RGB. Every border matched the fixture's
paper-edge color. These checks establish resampling behavior at that pixel
count. They do not verify learned geometry, physical paper size or recoverable
camera detail at 500 dpi.

Each fixture ran in a separate process on the remote Linux CPU, with two
OpenCV/BLAS threads. Times include classical map construction and sampling;
they exclude the five learned stages.

| Output, height × width | Time | Peak process memory |
| --- | ---: | ---: |
| 1460 × 1032 | 0.78 s | 285.5 MiB |
| 3000 × 2121 | 3.31 s | 587.6 MiB |
| 5846 × 4134 | 13.33 s | 1700.4 MiB |

The largest fixture peaked at 1.66 GiB of process memory. This Python reference
retains a dense diagnostic map and a float32 result, so its total memory still
grows with output pixels. It does not meet the few-second phone target in this
measured configuration. Streaming map evaluation into a GPU resampler and
qualifying the five-model mobile runtime remain necessary.

The unchanged selected scanner was reevaluated on all 126 development captures
after the implementation change. It accepted 125 captures, with mapping p95 of
5.531 pixels in the 320-square scoring frame. Every accepted scan passed exact
source-pixel replay and illumination-gain replay. This reused development split
is unsuitable for an independent generalization claim.

The source-native gallery files retain their original provenance and
measurements. Their pixel dimensions follow the observed source sampling;
removing the limit does not enlarge those existing files.

## Reproduction

Run each measurement in its own process and use a fresh report path:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src \
    python scripts/benchmark_rgb_rectification.py \
    --long-edge 5846 --output artifacts/another-resampling-measurement.json
```

The measured script checks full-page coverage, 4096 interior source samples and
all four borders before writing its report. Source hashes, the three measurement
receipts, the selected-scanner reevaluation and the 595-test regression receipt
are recorded in [`rgb-native-resampling.json`](rgb-native-resampling.json).
