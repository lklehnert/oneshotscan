# oneshotscan

oneshotscan takes an unmarked RGB photograph of a document and the camera
intrinsic matrix for that photograph. It predicts the page boundary, aspect
ratio and point grid, rectifies the original image pixels, then corrects
illumination. The point grid shown in examples is a visualization of a model
prediction added after inference.

The current implementation is a Python research pipeline. Its deployment target
is a few seconds on a mid-range phone using available CPU/GPU acceleration.
Phone latency and delegate compatibility have not been measured.

## Five-model pipeline

1. An RGB segmentation model predicts the complete visible page boundary.
2. A calibrated aspect model estimates width divided by height from the boundary
   and camera intrinsics.
3. A compact RGB model predicts a 45 × 31 point grid and a relative surface shape.
4. A lighting model predicts 27 second-order RGB spherical-harmonic coefficients.
5. An illumination-field U-Net uses the predicted surface context and lighting
   coefficients to correct the rectified RGB image.

Between stages 3 and 4, classical geometry constructs a boundary-constrained
backward map. A paper-support-aware filter samples the original photograph.
The illumination stage applies a bounded gain field to those pixels. Both the
map and gain field are saved for replay.

All five trained stages are connected. The current models still leave geometric
and photometric errors, and their results are limited to development data. The
relative surface and lighting coefficients have not been established as unique
physical reconstructions.

## Current RGB-only results

The first complete run used 126 UVDoc development geometries with disjoint
training/validation texture families. The inputs were ordinary RGB compositions
without a marker channel. Camera calibration came from the recorded capture
metadata, transformed with the image's resize, rotation and affine augmentation.

| Measurement | Development result |
| --- | --- |
| Accepted complete-pipeline scans | 125 / 126 |
| Source-map error, median / p95 | 1.57 / 6.64 input px |
| Mapping recall within 3 input px, including the rejected capture | 78.03% |
| Relative aspect error, median / p95 among accepted captures | 1.17% / 8.30% |
| Original-pixel and illumination-gain replay | Exact for all 125 accepted scans |

These measurements use 320 × 320 composed inputs and include a fixed error
penalty for the rejected capture. They do not establish quality on arbitrary
phone photographs, document sizes or lighting. See the
[RGB pipeline report](docs/rgb-pipeline.md) for the protocol, training data,
remaining gaps and artifact locations.

### Development examples

The green outline and magenta grid in the first column are predicted from the
unmarked photograph and drawn afterward. The third column displays the saved
illumination field directly. These examples are UVDoc RGB compositions at
320 × 320 input resolution; they retain visible warp, sharpness and lighting
errors.

| Original with predicted grid/boundary | Geometric rectification | Raw illumination field | Illumination-corrected scan |
| --- | --- | --- | --- |
| ![08_00000 RGB with predicted grid](docs/examples/rgb/08_00000_1-input.png) | ![08_00000 rectification](docs/examples/rgb/08_00000_1-scan.png) | ![08_00000 illumination field](docs/examples/rgb/08_00000_1-illumination.png) | ![08_00000 corrected scan](docs/examples/rgb/08_00000_1-corrected.png) |
| ![08_00002 RGB with predicted grid](docs/examples/rgb/08_00002_1-input.png) | ![08_00002 rectification](docs/examples/rgb/08_00002_1-scan.png) | ![08_00002 illumination field](docs/examples/rgb/08_00002_1-illumination.png) | ![08_00002 corrected scan](docs/examples/rgb/08_00002_1-corrected.png) |
| ![08_00005 RGB with predicted grid](docs/examples/rgb/08_00005_1-input.png) | ![08_00005 rectification](docs/examples/rgb/08_00005_1-scan.png) | ![08_00005 illumination field](docs/examples/rgb/08_00005_1-illumination.png) | ![08_00005 corrected scan](docs/examples/rgb/08_00005_1-corrected.png) |
| ![08_00007 RGB with predicted grid](docs/examples/rgb/08_00007_1-input.png) | ![08_00007 rectification](docs/examples/rgb/08_00007_1-scan.png) | ![08_00007 illumination field](docs/examples/rgb/08_00007_1-illumination.png) | ![08_00007 corrected scan](docs/examples/rgb/08_00007_1-corrected.png) |

The color illustration in `08_00000` remains visible in the estimated lighting
field, showing imperfect separation of print and illumination. `08_00002` and
`08_00005` retain visible text curvature. The asymmetric page in `08_00007` is
accepted, but its predicted grid remains an approximation.

## Scan a photograph

Install the package and inference dependencies:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[train,mat]'
```

Install the five trained model assets once as `boundary.pt`, `aspect.pt`,
`grid.pt`, `lighting.pt` and `correction.pt` in the directory named by
`ONESHOTSCAN_MODELS`. The training-run locations for the current baseline are
listed in [the pipeline report](docs/rgb-pipeline.md#model-assets).
Model installation is separate from the two capture inputs.

```bash
ONESHOTSCAN_MODELS=models PYTHONPATH=src .venv/bin/python -m oneshotscan scan \
    --image photo.jpg --intrinsics camera.json --output artifacts/my-scan
```

`camera.json` contains a 3 × 3 pinhole matrix in the photograph's pixel frame:

```json
[[1399.8, 0.0, 525.4], [0.0, 1399.8, 950.4], [0.0, 0.0, 1.0]]
```

Those numbers are an example, not a calibration for another camera. Resizing,
rotating or cropping a photograph requires the corresponding transformation of
its intrinsic matrix. The current camera model assumes undistorted input.

The scanner selects an output aspect ratio and resolution automatically. It
accepts portrait and landscape image coordinates without a paper-format
argument. Broad accuracy across DIN, US Letter, Legal and Tabloid formats still
needs validation. A photograph and intrinsic matrix alone do not identify an
absolute physical size such as A4 versus A3.

The output includes `restored.png`, `backward-map.npz`, `predictions.npz`,
`scan.json`, and `photometric/` with the corrected image, raw illumination field
and gain data. Unsafe boundary/grid combinations raise an error instead of
silently returning an interior crop.

## Development and evidence

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
```

The current CPU-environment run passed 428 tests and skipped nine CUDA-only
cases. All five models were trained on the remote RTX 3070. The complete RGB
pipeline has been exercised on the 126 development compositions above.

Training currently uses UVDoc plus four non-black examples from the public
Doc3D author sample. A larger matching Doc3D RGB/map/coordinate subset has not
yet been imported. Only Doc3D and UVDoc are permitted training sources.

Earlier marker-assisted experiments used information absent from an ordinary
photograph. Their metrics and gallery are retained in the
[historical marker-assisted report](docs/historical-marker-readme.md) and do not
measure the RGB-only scanner described here.
