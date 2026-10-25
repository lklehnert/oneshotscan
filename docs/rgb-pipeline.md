# Ordinary-photo five-model pipeline

The primary scanner receives an unmarked RGB image and its 3 × 3 pinhole
intrinsic matrix. Boundary, grid and lighting annotations are used for training
and scoring. They are not supplied to `PhotoScanner.scan`.

## Inference and output

The boundary network segments the page from RGB. The aspect network receives
sampled boundary coordinates, calibrated corner rays and a planar aspect
estimate. The compact grid network receives the RGB image and predicted
boundary, then returns a 45 × 31 image-coordinate grid and a relative 3D field.

Classical geometry extends the learned map to the predicted boundary, checks
cell orientation and overlap, and creates a backward sampling map. The filter
uses a source-paper mask to exclude background taps. A grid that folds at the
page boundary causes rejection.

The rectified RGB, relative shape and valid-pixel mask then feed the lighting
stages. The fourth network predicts nine real spherical-harmonic coefficients
per color channel. The fifth network uses the resulting field and relative
surface context to adjust a paper-aware illumination U-Net. Its output is an
illumination field; a bounded per-channel gain corrects the scan pixels.

`save_scan` records the original-pixel map, source mask, predicted boundary and
grid, aspect estimate, relative shape, 27 lighting coefficients, illumination
field and gain. These records support exact replay of accepted outputs.

The relative shape and lighting coefficients are learned approximations.
Monocular ambiguities, cast shadows, interreflection and print can prevent a
unique physical decomposition. In particular, the current lighting-field
examples retain some printed content.

## Model assets

The current development run uses these checkpoints under `artifacts/`:

| Stage | Checkpoint directory | Parameters |
| --- | --- | ---: |
| Boundary | `oneshotscan-rgb-boundary-3000` | 114,737 |
| Aspect | `oneshotscan-aspect-5000` | 13,377 |
| Point grid and relative shape | `oneshotscan-compact-grid-doc3d-8000` | 71,021 |
| Spherical-harmonic lighting | `oneshotscan-sh-3000` | 13,555 |
| Conditioned illumination correction | `oneshotscan-correction-2000` | 837,973 |

Each checkpoint is named `best.pt`. Together the five models contain 1,050,663
parameters, including the correction model's frozen paper-aware base. That base
was retained while its geometry/lighting conditioning branch was trained.

For the CLI, copy the selected checkpoints into an installation directory:

```bash
mkdir -p models
cp artifacts/oneshotscan-rgb-boundary-3000/best.pt models/boundary.pt
cp artifacts/oneshotscan-aspect-5000/best.pt models/aspect.pt
cp artifacts/oneshotscan-compact-grid-doc3d-8000/best.pt models/grid.pt
cp artifacts/oneshotscan-sh-3000/best.pt models/lighting.pt
cp artifacts/oneshotscan-correction-2000/best.pt models/correction.pt
export ONESHOTSCAN_MODELS=models
```

The installation is reused across captures. Each call then needs only the
photograph and its intrinsic matrix. Model weights and datasets are not stored
in Git.

## Training data and calibration

Compact-grid training used 778 samples: 774 UVDoc development geometries and
four examples from the [Doc3D author's public sample](https://github.com/cvlab-stonybrook/doc3D-dataset).
One predominantly black-context Doc3D example was rejected. The public sample is
a pilot subset; it does not provide broad Doc3D coverage.

UVDoc training uses 132 document textures from 44 families. Validation uses
126 session-disjoint geometries and 27 textures from nine other families.
The RGB adapter composites those textures onto captured blank-paper geometry
and shading, with image rotation, affine framing and photometric augmentation.
The scanner receives the resulting RGB image. It does not receive a UV exposure
or rendered markers.

The Doc3D adapter declares backward-map pixel and material-coordinate
conventions explicitly, removes the world-coordinate file's alpha channel and
records boundary-coordinate extrapolation. Source files and prepared samples
are hash-pinned. Only Doc3D and UVDoc are accepted training sources.

For calibrated development evaluation, the
[UVDoc capture implementation](https://github.com/tanguymagne/UVDoc-Dataset/blob/main/capture/collection/realsense_capture.py)
shows that stored frames are rotated 90 degrees clockwise from the sensor
metadata. `calibration.py` applies that rotation, half-pixel resize conventions
and the same affine image augmentation to the recorded intrinsic matrix.
Calibration does not depend on the page annotations.

## Complete-pipeline development measurement

The run in `artifacts/oneshotscan-photo-validation-v1/` exercised all five
trained stages on the 126 validation compositions. Its scanner call was exactly
`scanner.scan(image, intrinsics)`. Geometry annotations entered the scoring path
after inference.

| Measurement | Result |
| --- | ---: |
| Captures | 126 |
| Accepted scans | 125 |
| Rejected scans | 1 (`08_00017_1`, grid fold at boundary) |
| Grid localization median / p95, all captures | 1.644 / 6.721 input px |
| Backward-map median / p95 error, all captures | 1.570 / 6.639 input px |
| Mapping recall within 3 input px, all captures | 78.0299% |
| Relative aspect error median / p95, accepted captures | 1.1733% / 8.2951% |
| Exact original-pixel replay | 125 / 125 accepted scans |
| Exact illumination-gain replay | 125 / 125 accepted scans |

The metric frame is the 320 × 320 composed input. Mapping is sampled at a fixed
177 × 121 material grid. A rejected capture contributes a 320 px error at every
metric query and grid node, so rejection remains in pooled localization and
recall denominators. Aspect error is conditional on successful scans and is
labeled accordingly.

Accepted maps cover their own predicted page mask. This is a consistency check,
not proof that segmentation recovered every true page pixel. The worst accepted
cases still have substantial geometric errors despite passing map-safety
checks. General-paper accuracy requires further data and evaluation.

The measured complete-pipeline median was 76.82 ms on the desktop RTX 3070 for
these small inputs and outputs. It excludes model loading. That measurement
does not establish phone performance. GPU delegate support, larger photographs,
peak memory and thermal behavior remain unmeasured on mobile hardware.

Models 4 and 5 were trained with reference-derived surface context. Their
inference context comes from the predicted relative shape. The complete run
exercises this difference, but it has no photometric ground-truth score for the
resulting scans. Separate lighting-development scores must not be interpreted
as complete-pipeline lighting accuracy.

## Paper format and orientation

The API takes no page-size or orientation argument. Boundary coordinates,
calibration and the aspect prediction determine the output dimensions. Image
quarter-turns are included in training and calibrated development evaluation.
This preserves the document's captured text orientation; an OCR-based upright
text rotation is not currently performed.

Aspect training also projects UVDoc and Doc3D meshes with varied shape ratios
and virtual calibrated cameras. On that separate synthetic-pose validation, the
current aspect model's p95 relative error is about 23%. The 8.30% p95 measured
above covers the narrower natural UVDoc development geometry distribution.
Neither number establishes reliable performance across all DIN, Letter, Legal
or Tabloid documents. Absolute paper dimensions remain unobservable without a
physical scale reference.

## Reproduction

```bash
PYTHONPATH=src python scripts/evaluate_photo_scanner.py \
    --manifest data/oneshotscan-rgb-doc3d-v3/manifest.json \
    --camera-metadata data/uvdoc-raw-development/samples/sample_metadata \
    --device cuda --output artifacts/another-photo-validation

PYTHONPATH=src python scripts/export_rgb_examples.py \
    --evaluation artifacts/oneshotscan-photo-validation-v1 \
    --destination artifacts/another-rgb-gallery
```

Both commands require fresh output directories. Gallery files are copied from
measured outputs without enhancement. The first-column prediction overlay is
created after inference, and the raw illumination field is displayed directly.
The gallery's hashes and model identities are recorded in
[`examples/rgb/provenance.json`](examples/rgb/provenance.json).

The CPU-environment suite passed 428 tests with nine CUDA-only skips. A
historical numerical-parity test loads private copies of its old prototype with
import names translated to `oneshotscan`; the original experiment files remain
unchanged. Historical marker-assisted results are documented separately in
[`historical-marker-readme.md`](historical-marker-readme.md).
