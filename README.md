# oneshotscan

oneshotscan takes an unmarked RGB photograph of a document and the camera
intrinsic matrix for that photograph. It predicts the page boundary, aspect
ratio and point grid, rectifies the original image pixels, then corrects
illumination. The point grid shown in examples is a visualization of a model
prediction added after inference.

The implementation is a Python research pipeline. Its deployment target is a
few seconds on a mid-range phone using available CPU/GPU acceleration. Phone
latency and delegate compatibility remain unmeasured. The current results use
composed development images and still contain visible geometric and lighting
errors.

## Pipeline under development

The current development target uses the following sequence:

1. Predict the document boundary from the original RGB photograph.
2. Isolate the foreground using that boundary.
3. Predict a smooth image-space region-of-interest (ROI) heatmap from the isolated
   foreground. Scores are zero outside the predicted boundary and positive
   everywhere inside it.
4. Predict the aspect ratio independently from the heatmap, using the boundary
   and camera intrinsics.
5. Encode the boundary and masked RGB image with two separate, jointly trained
   encoders. The image representation is larger. Sample image coordinates with a
   mixture of uniform coverage and ROI weighting. Use positional encoding to
   query the model for the corresponding normalized paper coordinates.
6. Fit a regularized geometric map to the predicted point cloud and resample the
   original photograph.
7. Predict spherical-harmonic illumination coefficients from the original RGB
   photograph alone.
8. Predict a bounded illumination correction using the rectified RGB, predicted
   geometry, illumination coefficients and ROI heatmap.

The ROI and image-to-paper components are being trained and evaluated. Their
interfaces and tests do not establish scan quality. The existing five-stage
scanner described below remains the measured baseline. Its continuous-query
experiments map paper coordinates to image coordinates; the new model uses the
opposite direction. The baseline lighting predictor also uses predicted normals
and rectified RGB, so it does not yet implement the original-RGB-only illumination
stage above.

## Measured five-stage baseline

The existing scanner predicts boundary, aspect ratio, a point grid with relative
surface shape, spherical-harmonic illumination and an illumination field.
Classical geometry constructs a boundary-constrained backward map from the grid.
A paper-support-aware filter samples the original photograph, and the
illumination stage applies a bounded gain field. The saved map and gain field
allow replay. Missing model assets cause an error; the scanner does not
substitute marker-assisted inference or random weights.

## Current RGB-only results

The selected profile was evaluated on 126 UVDoc development geometries, with
geometry and texture families separated from training. Inputs were 320 × 320
RGB compositions without a marker channel. Camera calibration came from the
capture metadata and followed the image's resize, rotation and affine transform.

| Measurement | Selected-profile development result |
| --- | ---: |
| Accepted complete-pipeline scans | 125 / 126 |
| Source-map error, median / p95 | 1.50 / 5.53 input px |
| Mapping recall within 3 input px, including the rejected capture | 82.44% |
| Relative aspect error, median / p95 among accepted captures | 1.17% / 8.30% |
| Original-pixel and illumination-gain replay | Exact for all 125 accepted scans |

A rejected scan contributes a fixed 320 px penalty to mapping and grid metrics.
The rejected capture has a grid fold at the boundary. Accepted scans can still
have large local errors; passing the geometric safety checks does not establish
accurate flattening.

The selected models contain 866,641 parameters. At a 1200 × 848 lighting workload,
convolution and linear layers require about 2.53 billion multiply–accumulate
operations (MACs). Seven fixed-shape float ONNX graphs cover the five stages,
including portrait and landscape lighting shapes, and pass the recorded
PyTorch/ONNX Runtime comparisons. INT8 accuracy and mobile GPU delegates have
not been qualified. See [deployment measurements](docs/rgb-pipeline.md#deployment-measurements)
for the workload, exclusions and quality/speed trade-off.

### Development examples

The green boundary and magenta grid in the first column are predicted from the
unmarked photograph and drawn afterward. The third column displays the saved
illumination field directly. Files are copied from measured outputs without
additional enhancement. These four compositions use the original 1080 × 1920
UVDoc RGB captures and source-resolution document textures. Their scans have
long edges of 861–1044 pixels. The images in the table retain those dimensions;
they were not enlarged from the earlier 320 × 320 examples. The quantitative
table above still describes the 126 low-resolution development compositions.
These synthesized examples do not establish performance on independent phone
photographs.

| Original with predicted grid/boundary | Geometric rectification | Raw illumination field | Illumination-corrected scan |
| --- | --- | --- | --- |
| ![08_00000 RGB with predicted grid](docs/examples/rgb-native-global-v4/08_00000_1-input.png) | ![08_00000 rectification](docs/examples/rgb-native-global-v4/08_00000_1-scan.png) | ![08_00000 illumination field](docs/examples/rgb-native-global-v4/08_00000_1-illumination.png) | ![08_00000 corrected scan](docs/examples/rgb-native-global-v4/08_00000_1-corrected.png) |
| ![08_00002 RGB with predicted grid](docs/examples/rgb-native-global-v4/08_00002_1-input.png) | ![08_00002 rectification](docs/examples/rgb-native-global-v4/08_00002_1-scan.png) | ![08_00002 illumination field](docs/examples/rgb-native-global-v4/08_00002_1-illumination.png) | ![08_00002 corrected scan](docs/examples/rgb-native-global-v4/08_00002_1-corrected.png) |
| ![08_00009 RGB with predicted grid](docs/examples/rgb-native-global-v4/08_00009_1-input.png) | ![08_00009 rectification](docs/examples/rgb-native-global-v4/08_00009_1-scan.png) | ![08_00009 illumination field](docs/examples/rgb-native-global-v4/08_00009_1-illumination.png) | ![08_00009 corrected scan](docs/examples/rgb-native-global-v4/08_00009_1-corrected.png) |
| ![08_00018 RGB with predicted grid](docs/examples/rgb-native-global-v4/08_00018_1-input.png) | ![08_00018 rectification](docs/examples/rgb-native-global-v4/08_00018_1-scan.png) | ![08_00018 illumination field](docs/examples/rgb-native-global-v4/08_00018_1-illumination.png) | ![08_00018 corrected scan](docs/examples/rgb-native-global-v4/08_00018_1-corrected.png) |

`08_00000` and `08_00002` show relatively regular pages, though the illustration
in `08_00000` leaks into the estimated illumination. The colored flyer in
`08_00009` retains geometric distortion and has substantial print leakage into
the illumination field. The deep fold in `08_00018` is not flattened correctly;
lighting correction also leaves a dark edge and color errors. These failures
are included in the development metrics.

The jointly trained boundary/RGB encoder experiments are documented in
[`docs/rgb-query-experiments.md`](docs/rgb-query-experiments.md). The three initial
query models remain experimental because none improved the selected scanner's
complete-pipeline mapping error.

## Scan a photograph

Install the package and inference dependencies:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[train,mat]'
```

Install the five trained model assets once as `boundary.pt`, `aspect.pt`,
`grid.pt`, `lighting.pt` and `correction.pt` in the directory named by
`ONESHOTSCAN_MODELS`. Selected checkpoint paths and hashes are recorded in the
[pipeline report](docs/rgb-pipeline.md#model-assets) and
[selection record](docs/rgb-selection.json). Model installation is separate
from the two capture inputs.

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
argument. A controlled 24-case format experiment exercised DIN-A, US Letter,
Legal and Tabloid ratios in both orientations; all cases returned a scan.
Aspect-error p95 was 8.86% for portrait and 10.92% for landscape. This small
rendered experiment does not establish broad real-photo accuracy. A photograph
and intrinsics alone do not identify absolute physical size, such as A4 versus
A3. Captured text orientation is preserved; automatic upright text rotation is
not implemented.

The classical rectifier now evaluates the backward map and samples source
pixels in row strips, without a fixed 1200-pixel limit. A known-geometry fixture
produced a fully covered 5846 × 4134 image, approximately A4's pixel dimensions at
500 dpi. Geometry alone took 13.33 seconds and peaked at 1.66 GiB on the remote
CPU. The retained dense diagnostic map and float32 output still require memory
proportional to the output pixel count. The full five-model 500 dpi and
few-second phone targets remain unqualified; see the
[source-native rectification measurements](docs/rgb-native-resampling.md).

The output includes `restored.png`, `backward-map.npz`, `predictions.npz`,
`scan.json`, and `photometric/` with the corrected image, raw illumination field
and gain data. Unsafe boundary/grid combinations raise an error instead of
silently returning an interior crop.

## Development and evidence

```bash
.venv/bin/python -m pip install -e '.[test,export]'
PYTHONPATH=src .venv/bin/python -m pytest -q
```

All five stages were trained on the remote RTX 3070. Training uses UVDoc plus
four non-black examples from the public Doc3D author sample. A larger matching
Doc3D RGB/map/coordinate subset has not been imported. Only Doc3D and UVDoc are
permitted training sources.

- [Pipeline, data, ablations and deployment measurements](docs/rgb-pipeline.md)
- [Machine-readable development evidence](docs/rgb-validation.json)
- [Selected model assets and limits](docs/rgb-selection.json)
- [Measured gallery provenance](docs/examples/rgb-native-global-v4/provenance.json)

Earlier marker-assisted experiments used information absent from an ordinary
photograph. Their metrics and gallery are retained in the
[historical marker-assisted report](docs/historical-marker-readme.md) and do not
measure this RGB-only scanner.

## Source layout

The Python package is organized by responsibility:

- `boundary/` and `aspect/`: page segmentation and calibrated aspect prediction.
- `roi/`: foreground heatmap prediction, training supervision and sampling.
- `geometry/`: coordinate models, point-cloud fitting, cameras and classical
  resampling.
- `lighting/`: illumination models, training data and multiplicative correction.
- `data/`: permitted dataset adapters, foreground preparation and file formats.
- `evaluation/` and `deployment/`: metrics, inference exports and runtime checks.
- `pipeline/`: scanner orchestration and saved pixel-replay artifacts.

The `markers/` package currently contains the earlier marker-assisted experiments.
Those models are excluded from ordinary-photo inference. Removal of obsolete
features is in progress; shared mathematical helpers and maintained regression
checks are being separated first.
