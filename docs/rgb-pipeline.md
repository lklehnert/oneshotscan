# Historical calibrated five-model pipeline

This report records the earlier calibrated five-stage baseline. Its scanner used
both a photograph and camera intrinsics. The current photo-only interface is
described in the [README](../README.md#pipeline-under-development); its models
require separate training and validation. The measurements and checkpoint
receipts below retain their original scope.

The historical baseline scanner received an unmarked RGB image and its 3 × 3
pinhole intrinsic matrix. Boundary, grid and lighting annotations are used for training
and scoring. They are not supplied to `PhotoScanner.scan`.

## Inference and output

The boundary network segments the page from RGB. The aspect network receives
sampled boundary coordinates, calibrated corner rays and a planar aspect
estimate. The compact grid network receives the RGB image and predicted
boundary, then returns a 45 × 31 image-coordinate grid and a relative 3D field.
The selected grid model combines stride-four features, coordinate channels and
dilated context blocks with a global residual head. The head pools sixteen page
regions and predicts a coarse lattice adjustment.

Classical geometry extends the learned map to the predicted boundary, checks
cell orientation and overlap, and creates a backward sampling map. The filter
uses a source-paper mask to exclude background taps. A grid that folds at the
page boundary causes rejection. Mask coverage is checked against the predicted
segmentation; an incorrect segmentation can still omit true page content.

The rectified RGB, relative shape and valid-pixel mask then feed the lighting
stages. The fourth network predicts nine real spherical-harmonic coefficients
per color channel. The fifth network receives the estimated lighting and eight
geometry features alongside RGB and a paper-envelope prior. A low-resolution
U-Net handles broad illumination, while a shallow native-resolution branch
predicts local field adjustments. The output is an encoded-RGB illumination
field. A bounded per-channel gain corrects the scan pixels.

`save_scan` records the original-pixel map, source mask, predicted boundary and
grid, aspect estimate, relative shape, 27 lighting coefficients, illumination
field and gain. These records support exact replay of accepted outputs.
The model predicts a field and does not generate replacement document content.

The relative shape and lighting coefficients are learned approximations.
Monocular ambiguities, cast shadows, interreflection and print can prevent a
unique physical decomposition. The development examples retain printed content
in the estimated lighting field, especially on large colored regions.

## Model assets

The selected profile uses these checkpoints under `artifacts/`:

| Stage | Checkpoint directory | Parameters |
| --- | --- | ---: |
| Boundary | `oneshotscan-rgb-boundary-3000` | 114,737 |
| Aspect | `oneshotscan-aspect-5000` | 13,377 |
| Point grid and relative shape | `oneshotscan-compact-grid-global-16000` | 690,454 |
| Spherical-harmonic lighting | `oneshotscan-sh-3000` | 13,555 |
| Mobile illumination correction | `oneshotscan-mobile-correction-6000` | 34,518 |

Each checkpoint is named `best.pt`. The five models contain 866,641 parameters,
requiring about 3.47 MB for float32 parameters before serialization overhead.
Paths, hashes, reports and the quality/speed trade-off are recorded in
[`rgb-selection.json`](rgb-selection.json).

The five checkpoints above describe the historical installation. They are
incompatible with the current photo-only scanner, which also requires an ROI
model and uses different aspect and lighting inputs. See the
[photo-only development report](photo-only-development.md) for the current aspect
checkpoint and validation limits, and the [README](../README.md#scan-a-photograph)
for the six-asset installation contract. Model weights and datasets are not stored
in Git.
The larger correction checkpoint remains available as an installation-level
alternative. Its portrait float ONNX export failed parity and is not qualified
for deployment.

## Training data and calibration

Compact-grid training used 778 samples: 774 UVDoc development geometries and
four examples from the [Doc3D author's public sample](https://github.com/cvlab-stonybrook/doc3D-dataset).
One predominantly black-context Doc3D example was rejected. The public sample is
a pilot subset; it does not provide broad Doc3D coverage. All four accepted
Doc3D examples are training samples, so the reported validation scores do not
measure Doc3D generalization.

UVDoc training uses 132 document textures from 44 families. Validation uses
126 session-disjoint geometries and 27 textures from nine other families.
The RGB adapter composites those textures onto captured blank-paper geometry
and shading, with image rotation, affine framing and photometric augmentation.
The scanner receives the resulting RGB image. It does not receive a UV exposure
or rendered markers.

The Doc3D adapter declares backward-map pixel and material-coordinate
conventions explicitly, removes the world-coordinate file's alpha channel and
records boundary-coordinate extrapolation. Source files and prepared samples
are hash-pinned. Only Doc3D and UVDoc are accepted training sources. The current
training corpus has not been expanded to the larger Hugging Face release.

For calibrated development evaluation, the
[UVDoc capture implementation](https://github.com/tanguymagne/UVDoc-Dataset/blob/main/capture/collection/realsense_capture.py)
shows that stored frames are rotated 90 degrees clockwise from the sensor
metadata. `calibration.py` applies that rotation, half-pixel resize conventions
and the same affine image augmentation to the recorded intrinsic matrix.
Calibration does not depend on the page annotations.

## Complete-pipeline development measurement

`artifacts/oneshotscan-photo-validation-v5-global16000/` exercised all five selected
stages on the 126 validation compositions. The scanner call was exactly
`scanner.scan(image, intrinsics)`. Geometry annotations entered the scoring path
after inference.

| Measurement | Selected profile |
| --- | ---: |
| Captures / accepted scans | 126 / 125 |
| Rejected scans | 1 (`08_00017_1`, grid fold at boundary) |
| Grid localization median / p95, all captures | 1.539 / 5.643 input px |
| Backward-map median / p95 error, all captures | 1.503 / 5.531 input px |
| Mapping recall within 3 input px, all captures | 82.4367% |
| Relative aspect error median / p95, accepted captures | 1.1733% / 8.2951% |
| Exact original-pixel replay | 125 / 125 accepted scans |
| Exact illumination-gain replay | 125 / 125 accepted scans |

The metric frame is the 320 × 320 composed input. Mapping is sampled at a fixed
177 × 121 material grid. A rejected capture contributes a 320 px error at every
metric query and grid node, so rejection remains in pooled localization and
recall denominators. Aspect error is conditional on successful scans.

Accepted maps cover their own predicted page mask. This consistency check does
not prove that segmentation recovered every true page pixel. Hard accepted
cases still have substantial geometric errors. The gallery includes a colored
flyer (`08_00009_1`) and a deep fold (`08_00018_1`) that illustrate these errors.

The measured complete-pipeline median was 70.52 ms on the desktop RTX 3070 for
these small inputs and outputs, excluding model loading. This timing does not
measure performance on a phone or on a high-resolution capture.

Models 4 and 5 were trained with reference-derived surface context. Their
inference context comes from the predicted relative shape. The complete run
exercises this difference, but it has no photometric ground-truth score for the
resulting scans. Separate lighting-development scores must not be interpreted
as complete-pipeline lighting accuracy.

## Controlled ablations

The initial grid controls used the same mixed corpus, seed and 8,000-step
budget. A wider stride-eight model reduced isolated grid p95 from 6.587 to
6.372 input px. The stride-four detail model reduced it to 5.573 px. Its
complete-pipeline mapping p95 was 5.596 px, with 80.40% mapping recall at 3 px.

A matched 16,000-step comparison added a global residual head to the detail
model. The local control had better isolated grid p95, but its complete map
rejected an additional capture. The global model is selected using the complete
pipeline measurements below. The earlier 8,000-step profile remains available
with lower parameter storage.

| Grid configuration | Accepted / 126 | Mapping p95, input px | Mapping recall at 3 px |
| --- | ---: | ---: | ---: |
| Detail, 8,000 steps | 125 | 5.596 | 80.3954% |
| Detail, 16,000 steps | 124 | 5.650 | 82.0796% |
| Global detail, 16,000 steps | 125 | 5.531 | 82.4367% |

The selected profile improves mapping recall by 2.04 percentage points over the
8,000-step profile. It adds 433,979 parameters and 433,536 counted MACs. The
strong-fold failures remain visible in the gallery. Training and pipeline
reports are linked in [`rgb-grid-ablation.json`](rgb-grid-ablation.json).

A further matched comparison fine-tuned the selected global model for 4,000
steps. Both runs used the same initialization, corpus, seed, batch size and
learning-rate schedule. One added a training-only RGB correspondence loss: it
samples the observed page through the predicted and labeled grids at three
scales. The labeled grid and paper mask determine which samples enter the loss.
Inference still uses only the photograph and intrinsics.

| Grid training | Accepted / 126 | Mapping median / p95, input px | Mapping recall at 3 px |
| --- | ---: | ---: | ---: |
| Selected global model | 125 | 1.503 / 5.531 | 82.4367% |
| Fine-tuning control | 125 | 1.462 / 5.573 | 82.8362% |
| Fine-tuning with RGB correspondence | 125 | 1.460 / 5.554 | 82.9783% |

The added loss slightly improved median error and recall relative to the
matched control. Both fine-tuned models had worse mapping p95 than the selected
model, which remains the default. All three rejected `08_00017_1`; original-pixel
and gain replay were exact for every accepted scan. These measurements use the
same repeatedly evaluated development split. The loss adds no inference work.

An aspect model with additional projective features improved its separate
synthetic-pose p95 relative error from 22.54% to 21.35% under matched training.
Complete-pipeline aspect p95 increased from 8.295% to 8.333%, with a worse
median. The original aspect model remains selected. The isolated and pipeline
measurements cover different pose distributions.

The mobile correction model uses 34,518 parameters, compared with 837,973 in
the larger conditioned model. On their lighting-development objectives,
corrected RGB MAE increased from 0.02455 to 0.02723 and balanced texture error
from 0.03118 to 0.03449. These are approximately 10.9% and 10.6% increases.
At 1200 × 848, counted correction MACs dropped from 47.84 billion to
0.580 billion. The smaller model is selected for the phone-oriented profile;
its color and shadow errors remain visible in the examples.

These are development ablations. The reports for rejected candidates and
failed exports remain in their original artifact directories.

## Deployment measurements

`artifacts/oneshotscan-five-stage-export-v3-global/` contains seven float ONNX
graphs: boundary, aspect, grid, and portrait/landscape versions of both lighting
stages. Actual trained-model comparisons passed the unchanged absolute and
relative tolerances of `2e-4`. The correction field's maximum absolute
PyTorch/ONNX Runtime difference was `2.38e-7` for portrait and `1.79e-7` for
landscape on the recorded input.

| Stage and workload | Counted MACs | Desktop CPU median |
| --- | ---: | ---: |
| Boundary, RGB 320 × 320 | 1,589,555,200 | 30.17 ms |
| Aspect, 73 features | 13,216 | 0.025 ms |
| Grid, four channels at 256 × 256 | 356,744,448 | 9.35 ms |
| SH lighting, internal 128 × 96 | 4,158,912 | 2.13 ms |
| Correction, 1200 × 848 | 580,181,120 | 236.79 ms |

The total is 2,530,652,896 MACs for these five workloads. Counts include
convolution, transposed-convolution and linear layers. They exclude pooling,
morphology, interpolation, normalization, activation functions, SH basis
arithmetic, classical geometry and image I/O. Timings use the desktop CPU and
two library threads, with resident tensors. They are not phone latency bounds.

The largest individual observed module-output tensor was 32,563,200 bytes.
This is not peak memory: simultaneous live tensors, allocator state, workspaces
and preprocessing also consume memory. A correction ONNX file is 4,246,268
bytes and includes shape-dependent constants. The learned parameter count
alone does not describe deployment storage or memory.

Mobile GPU acceleration may reduce execution time, but operator support and
fallbacks must be measured on the target runtime. Float ONNX parity does not
qualify INT8 conversion or GPU delegates. Phone latency, peak memory and thermal
behavior remain unmeasured. The single-digit-second phone target is still open.

## Paper format and orientation

The API takes no page-size or orientation argument. Boundary coordinates,
calibration and the aspect prediction determine the output dimensions. Image
quarter-turns are included in training and calibrated development evaluation.
Captured text orientation is preserved; OCR-based upright rotation is not
implemented.

A controlled stress run in `artifacts/oneshotscan-paper-formats-v5-global/` physically
rescaled three held-out UVDoc meshes to four aspect ratios: DIN-A, US Letter,
US Legal and Tabloid. Each was rendered in portrait and landscape with a known
camera, UVDoc texture and observed background. There were no marker inputs.
The 24 cases all returned scans. Relative aspect p95 was 8.86% for the twelve
portrait cases and 10.92% for the twelve landscape cases. The corresponding
medians were 3.74% and 2.31%.

This small experiment measures a controlled format shift on development
geometry. It does not establish accuracy on arbitrary real photographs.
Reference-boundary diagnostics also retain appreciable aspect error on the
strongest fold, so segmentation accuracy alone cannot remove that ambiguity.
Absolute paper dimensions remain unobservable without a physical scale
reference; DIN-A sizes share an aspect ratio.

## Reproduction

```bash
PYTHONPATH=src python scripts/evaluate_photo_scanner.py \
    --manifest data/oneshotscan-rgb-doc3d-v3/manifest.json \
    --camera-metadata data/uvdoc-raw-development/samples/sample_metadata \
    --device cuda --output artifacts/another-photo-validation

PYTHONPATH=src python scripts/export_rgb_examples.py \
    --evaluation artifacts/oneshotscan-photo-validation-v5-global16000 \
    --destination artifacts/another-rgb-gallery \
    --id 08_00000_1 --id 08_00002_1 --id 08_00009_1 --id 08_00018_1
```

Both commands require fresh output directories. Gallery files are copied from
measured outputs without enhancement. The first-column prediction overlay is
created after inference, and the raw illumination field is displayed directly.
The selected gallery's hashes and model identities are recorded in
[`examples/rgb-native-global-v4/provenance.json`](examples/rgb-native-global-v4/provenance.json).

The original RGB baseline report and gallery remain under their earlier
artifact paths. Historical marker-assisted results are documented separately
in [`historical-marker-readme.md`](historical-marker-readme.md); their measurements
do not establish ordinary-photo accuracy.


## Source-native development examples

The README gallery uses the original 1080 × 1920 UVDoc blank-page RGB captures
and document textures at their stored resolution. The composition adapter
renders the document texture at that capture resolution. It transforms camera
intrinsics through the same quarter-turn and affine operations as the image.
Each capture's hash must match the prepared corpus. Geometry labels define the
composition and evaluation reference; the scanner receives only the resulting
RGB image and camera matrix.

| Capture | Input height × width | Scan height × width | Mapping p95, 320-square normalized px |
| --- | --- | --- | ---: |
| `08_00000_1` | 1920 × 1080 | 968 × 676 | 1.397 |
| `08_00002_1` | 1080 × 1920 | 603 × 861 | 3.648 |
| `08_00009_1` | 1080 × 1920 | 688 × 1044 | 12.262 |
| `08_00018_1` | 1920 × 1080 | 974 × 631 | 9.694 |

All four scans passed source-pixel and illumination-gain replay. Their
high-resolution PNG files are copied byte-for-byte into the gallery. The four
captures were selected for illustration, including the known flyer and deep-fold
failures; their scores must not be presented as a full development-set result.
The 126-case results earlier in this report use 320 × 320 inputs.

Reproduce this gallery in fresh output directories:

```bash
PYTHONPATH=src python scripts/evaluate_photo_scanner.py \
    --manifest data/oneshotscan-rgb-doc3d-v3/manifest.json \
    --camera-metadata data/uvdoc-raw-development/samples/sample_metadata \
    --native-rgb-root data/uvdoc-raw-development/samples/rgb \
    --only-id 08_00000_1 --only-id 08_00002_1 \
    --only-id 08_00009_1 --only-id 08_00018_1 \
    --output artifacts/another-native-validation

PYTHONPATH=src python scripts/export_rgb_examples.py \
    --evaluation artifacts/another-native-validation \
    --destination artifacts/another-native-gallery \
    --id 08_00000_1 --id 08_00002_1 --id 08_00009_1 --id 08_00018_1
```

The classical rectifier now uses global-coordinate row tiles and has no fixed
1200-pixel output limit. A known-geometry 5846 × 4134 fixture passed source replay
and all-border checks. The dense diagnostic map and float32 output still grow
with output pixels, and the measured remote CPU run took 13.33 seconds with a
1.66 GiB process peak. Full five-model 500 dpi scans and mobile delegate execution
remain unqualified. See [source-native rectification](rgb-native-resampling.md)
for the measurements and their scope.
