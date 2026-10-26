# Photo-only model development

The current scanner accepts one unmarked RGB photograph. It predicts the boundary,
foreground sampling heatmap, aspect ratio, image-to-paper coordinates and
illumination. Geometry annotations are used to create training compositions and
to score predictions after inference.

All six photo-only models have completed initial training. The image and
boundary encoders learn jointly with the coordinate decoder, without an
image-reconstruction objective. The calibrated results in
[`rgb-pipeline.md`](rgb-pipeline.md) describe an earlier profile with different
capture inputs.

## Aspect prediction

The aspect model receives the isolated RGB foreground, its predicted mask and
sampled boundary coordinates. Its image and boundary encoders are trained with
aspect supervision. The ROI heatmap and camera intrinsics are absent from its
inputs. The output is the page's width-to-height ratio; absolute physical size
remains unknown.

Training uses 778 source captures: 774 UVDoc captures and four accepted public
Doc3D examples. The 126 validation geometries and their texture families are
separate from training. This small Doc3D subset does not establish generalization
to the full dataset.

The earlier UVDoc cache squeezed source frames into 320 × 320 pixels. The revised
loader verifies the original RGB files and letterboxes cached images and labels
to restore their source-frame proportions. Training remains at cache resolution;
letterboxing does not recover image detail lost during cache preparation.
Quarter-turns and isotropic image scaling preserve these restored proportions.

Training also cuts rectangular regions from the known paper surface. This changes
the physical page ratio without stretching the retained photograph pixels.
Requested crop ratios range from 0.42 to 2.4. Each validation capture produces
one full page and two material subpages. Validation foregrounds come from the RGB
boundary predictor. A rejected variant receives a relative-error penalty of 24,
the largest error across the model's supported ratio range of 0.2 to 5.

The selected checkpoint is step 5,000 of a 6,000-step run. It contains 28,721
parameters. The run processed 47,624 accepted page compositions in 761.71 seconds
on the remote CUDA GPU. These are training measurements and do not estimate phone
inference latency. Ten training compositions were rejected. Another 963 crop
attempts retained the original full page because the requested augmentation was
unsupported; their reasons are recorded in the run report.

| Native-proportion development subset | Variants | Rejected | Median relative error | p95 relative error | Mean relative error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full pages | 126 | 0 | 1.58% | 6.83% | 2.28% |
| Full pages and material subpages | 378 | 5 | 1.93% | 8.59% | 34.35% |

All variants, including the five rejections, contribute to the second row. Their
penalties substantially increase the mean. The five failures occur on small
material subpages that the boundary model rejects. Passing the aspect model's
checks therefore does not guarantee that every page crop can be scanned.

A separate stress protocol retains the old square cache and independently scales
the image axes. On its 126 full pages, median relative error is 48.57% and p95 is
119.87%. The checkpoint-selection score included this protocol, but the resulting
model still performs poorly on it. Its aspect accuracy depends strongly on the
image-formation protocol. The native-proportion scores above cannot be applied
to arbitrarily stretched images or independent phone photographs.

[`photo-only-aspect-results.json`](photo-only-aspect-results.json) records the
checkpoint and dataset hashes, both validation protocols and selection rule.
Detailed per-variant records remain under
`artifacts/oneshotscan-image-aspect-6000-v2/`.

## Query-model evaluation

The coordinate model has separate task-trained encoders for the boundary and
masked RGB image. Their global vectors have 32 and 512 values respectively. A
positional encoding and local image features condition batched image-coordinate
queries. The decoder predicts normalized paper coordinates and a relative shape
field. Both encoders are evaluated once per photograph and their features are
reused for subsequent query batches.

The learned ROI model supplies a smooth foreground heatmap. Each of the 4,096
interior queries is drawn from a probability distribution with 25% uniform
foreground weight and 75% normalized heatmap weight. Another 256 queries sample
the predicted boundary. Individual interior points have no ROI-versus-uniform
source label. Scores are exactly zero outside the predicted boundary and strictly
positive everywhere inside it. Two completed training runs use the same corpus,
architecture, seed, query count and 8,000-step budget. One samples training
queries uniformly; the other uses the learned heatmap. Both use the same
heatmap-weighted sampling policy during inference.

Query error measured in normalized paper coordinates does not establish scan
quality. Evaluation also needs the classically fitted backward map, line
straightness, full-page coverage and original-pixel replay. The evaluation tools
report actual input-photo pixel errors separately from errors normalized to a
320 × 320 coordinate extent. Rejected photographs remain in mapping and aspect
summaries. Phone deployment measurements remain incomplete.


### Matched sampling results

The comparison evaluates all 126 validation captures after classical point-cloud
fitting and full-page rectification. These inputs restore source-frame proportions
and are letterboxed to 320 × 320 pixels. Mapping errors below are in those input
pixels. Each rejected capture contributes an error equal to the input diagonal;
no rejected page is omitted from the pooled mapping summary.

| Training queries | Accepted / 126 | Mapping median / p95, px | Recall within 3 px |
| --- | ---: | ---: | ---: |
| Uniform | 125 | 1.163 / 4.048 | 89.41% |
| Learned ROI mixture | 124 | 1.104 / 4.272 | 89.45% |

The ROI-trained checkpoint reduces the median error and improves the conditional
p95 line-curvature summaries: horizontal curvature decreases from 4.048 to 3.387,
and vertical curvature from 4.420 to 3.911. These line measurements use a
1000-pixel output long edge and equal capture weights among accepted scans with
usable lines. They are coordinate-trace diagnostics, distinct from UVDoc's
official raster-line metric.

The uniform-trained checkpoint rejects `08_00018_1`. The ROI-trained checkpoint
accepts it with a mapping p95 of 5.586 input pixels, but rejects `08_00015_1` and
`08_00043_1`. The default remains the uniform-trained checkpoint because it has
fewer rejected pages and a lower all-capture mapping p95. Its inference still
uses the learned heatmap. Every accepted scan in both runs exactly reproduces
resampling of the original input pixels.

The split has been used repeatedly for development and checkpoint selection.
These results do not measure generalization to independent phone photographs.
[`photo-forward-query-results.json`](photo-forward-query-results.json) records
the source-report hashes, protocols, rejected IDs and deep-fold measurements.

## Production point-cloud regularization

The forward model predicts image-to-paper correspondences and relative shape.
The production fitter solves all five backward-field channels: source x/y and
three relative-shape coordinates. Increasing its second-difference penalty from
0.1 to 0.2 removes the folded boundary map in `08_00018_1` on the 320-pixel
source-proportion protocol. The checkpoint weights and query samples are
unchanged.

| Production fit | Accepted / 126 | Mapping median / p95, input px | Recall within 3 px |
| --- | ---: | ---: | ---: |
| Penalty 0.1 | 125 | 1.163 / 4.048 | 89.41% |
| Penalty 0.2 | 126 | 1.159 / 3.855 | 89.95% |

For `08_00018_1`, mapping median is 2.310 pixels and p95 is 4.825 pixels with the
0.2 penalty. Every accepted scan exactly replays geometric resampling of the
input. These results use the repeatedly evaluated development split and do not
establish accuracy on independent photographs. The fitter still rejects unsafe
maps and incomplete page footprints. The current source defaults to 0.2; the
sampling comparison above records the earlier 0.1 setting.

[`photo-regularization-results.json`](photo-regularization-results.json) records
the production report, its hash and the deep-fold result.

## Native-resolution end-to-end evaluation

The current six-model run uses synthesized document compositions at the original
UVDoc capture resolution: 1920 × 1080 or 1080 × 1920 pixels. Of 126 repeatedly
used development captures, 121 pass all geometry guards and five are rejected.
No annotation enters the scanner. Geometry, material-coordinate lines and known
composition fields provide references after inference.

A fixed two-source-pixel foreground margin changed the encoder input framing
between training-size images and native photographs. Scaling that margin from
the 320-pixel training reference improves acceptance from 110 to 121, with the
weights and rejection checks unchanged. A separate contour-smoothing pilot
failed to resolve the remaining cases and was not selected.

| Native quality measure | Current result |
| --- | ---: |
| Accepted / all captures | 121 / 126 |
| Mapping median / p95, original source pixels, all captures | 7.116 / 35.978 |
| Mapping median / p95, 320 × 320 normalized frame, all captures | 1.576 / 7.552 |
| Relative aspect error median / p95, all captures | 1.585% / 9.547% |
| Horizontal material-line curvature median / p95, accepted captures | 1.902 / 3.727 px |
| Vertical material-line curvature median / p95, accepted captures | 1.909 / 4.799 px |
| Uncorrected / corrected pooled RGB MAE, supported accepted pixels | 0.27854 / 0.03249 |
| Warm complete-pipeline CPU time median / p95, accepted captures | 1.070 / 1.441 s |

The normalized frame scales x and y independently by the source dimensions; it
is distinct from the earlier letterboxed 320-pixel protocol. Rejected captures
receive a source-diagonal mapping penalty and a relative-aspect penalty of 24.
The line metric normalizes each accepted output to a 1000-pixel long edge. It is
a material-coordinate curvature proxy, separate from the official UVDoc raster
line metric.

All accepted scans have exact source-pixel and gain replay. Their rasterized
footprints cover 100% of the predicted masks. Accepted output long edges range
from 708 to 1236 pixels. Full predicted-mask coverage cannot guarantee a correct
boundary prediction. Five captures remain rejected: `08_00015_1`, `08_00017_1`,
`08_00026_1`, `08_00040_1` and `10_00003_1`.

Photometry is pooled over supported pixels of accepted scans, with rejected-scan
counts reported separately. It uses the known composition texture at each
predicted source coordinate, so it measures lighting independently of geometric
accuracy. Ink MAE changes from 0.17535 to 0.06835; colored-ink MAE changes from
0.19421 to 0.06929. Shadowed-paper MAE changes from 0.42471 to 0.02581.
These targets provide no measured physical albedo or human OCR transcripts.
The CPU timing uses two Torch/OpenCV threads and excludes model construction;
phone GPU latency and 500-dpi-sized memory use remain unqualified.

[`photo-native-results.json`](photo-native-results.json) records report and source
hashes, all rejected captures and the selected examples. The README gallery
copies native saved images without resizing and includes separate columns for
the original photo, ROI heatmap and actual sampled model-query locations, followed
by the rectified scan, raw illumination field and corrected scan. It retains a
rejected input with no scan output. The fitted lattice has a separate diagnostic
link below the query view.

The native v2 and v3 evaluation folders also contain `sampled-queries.png`,
`roi-heatmap.png` and `regularized-grid.png` for each saved accepted example.
These diagnostic images were generated from the saved input and prediction
arrays without rerunning model inference or changing the scans. Each
`sampling-visualization.json` receipt records the source-image, prediction-array
and output-image hashes. The sampling counts and defaults match the historical
inference source identified in each evaluation report.
The scanner preserves text orientation from the photo; no OCR-based rotation
step is implemented.

To reproduce the complete native evaluation and gallery after installing the
trained assets and preparing the documented corpus:

```bash
PYTHONPATH=src python scripts/evaluate_photo_scanner.py \
  --manifest data/oneshotscan-rgb-doc3d-v3/manifest.json \
  --model-directory artifacts/oneshotscan-photo-models-v1 \
  --native-rgb-root data/uvdoc-raw-development/samples/rgb \
  --device cpu \
  --save-id 08_00000_1 --save-id 08_00009_1 --save-id 08_00010_1 \
  --save-id 08_00015_1 --save-id 08_00016_1 --save-id 08_00018_1 \
  --save-id 10_00041_1 \
  --output artifacts/photo-native-reproduction

PYTHONPATH=src python scripts/export_photo_gallery.py \
  --report artifacts/photo-native-reproduction/report.json \
  --ids 08_00000_1 08_00009_1 08_00010_1 \
    08_00016_1 08_00018_1 10_00041_1 08_00015_1 \
  --output docs/examples/photo-native-reproduction
```

## Photo-only lighting

The original-photo lighting model predicts 27 degree-two spherical-harmonic
coefficients from RGB alone. It has 18,523 parameters and selected step 3,000
of a 4,000-step training run. Its accepted-capture linear illumination-field MAE
is 0.08823. Surface normals enter the training loss and the later field-rendering
step; they are absent from this model's prediction inputs. The coefficients
describe diffuse lighting in the learned relative material frame. The training
references do not identify a physical environment map.

The correction model receives rectified RGB, predicted relative geometry, those
SH coefficients and the learned ROI heatmap. It has 38,185 parameters and selected
step 8,000 of an 8,000-step run. Its output is an illumination field. Bounded gains
computed from that field multiply the resampled original pixels.

Both models train on cached UVDoc compositions with predicted upstream conditions.
Known composition fields provide scoring targets. They do not provide measured
physical albedo. The cached validation set has 125 usable captures and one
upstream geometry rejection; that cache predates the 0.2 regularization change.
The table averages region-balanced RGB MAE with equal accepted-capture weights.
The linked report also retains the rejected capture with a penalty of 1.

| Correction or conditioning change | Accepted-capture balanced MAE |
| --- | ---: |
| Uncorrected scan | 0.27267 |
| Classical observed-paper prior | 0.23810 |
| Unchanged warm-start model with current predicted inputs | 0.10947 |
| Trained correction | 0.04131 |
| Directional SH coefficients removed, predicted DC retained | 0.05588 |
| ROI replaced by a constant foreground score | 0.04237 |
| Geometry replaced by a flat normal and zero grid derivatives | 0.04239 |

These input ablations keep the trained weights fixed. SH has the largest measured
conditioning effect in this comparison; geometry and ROI give smaller aggregate
improvements. A first geometry-ablation report had an ignored argument and is
invalid for that comparison. The corrected evaluation has regression coverage
that checks the actual inputs and confirms that it leaves the cached batch
unchanged.

[`photo-lighting-results.json`](photo-lighting-results.json) records the corrected
report hash, checkpoint hashes, region metrics and ablation definitions.

## Trained model assets

Install the following checkpoints under the indicated names in one model
directory. Model installation is independent of the scan input. The scanner
checks dataset provenance and the SH/correction pairing before inference.

| Installed filename | Training artifact |
| --- | --- |
| `boundary.pt` | `artifacts/oneshotscan-rgb-boundary-3000/best.pt` |
| `aspect.pt` | `artifacts/oneshotscan-image-aspect-6000-v2/best.pt` |
| `roi.pt` | `artifacts/oneshotscan-roi-foreground-4000-v3/best.pt` |
| `grid.pt` | `artifacts/oneshotscan-forward-uniform-8000-v2/best.pt` |
| `lighting.pt` | `artifacts/oneshotscan-raw-rgb-sh-4000/best.pt` |
| `correction.pt` | `artifacts/oneshotscan-raw-sh-roi-correction-8000/best.pt` |

[`photo-model-assets.json`](photo-model-assets.json) records each source checkpoint
and SHA-256 hash. The assembled remote installation is
`artifacts/oneshotscan-photo-models-v1/`. Earlier calibrated lighting and aspect
weights have different input contracts and are incompatible with this profile.

## Trained float exports

Eight fixed-shape ONNX graphs pass the recorded PyTorch/ONNX Runtime comparisons.
The query encoder and decoder have separate graphs so the two encoders run once
and their features can be reused for coordinate batches. Portrait and landscape
correction graphs contain the same weights. Counting shared weights once gives
1,637,111 parameters, or 6.55 MB of float32 parameter storage.

At a 1200 × 848 correction workload, convolution and linear layers across the
pipeline require 2.710 billion multiply–accumulate operations. The boundary model
accounts for 1.590 billion. These counts exclude interpolation, activations,
observed-paper morphology, point-cloud fitting, resampling and native-resolution
gain application. Stage timings cover each model's forward pass, including its
internal interpolation and activations. They omit external foreground preparation,
observed-paper morphology, point-cloud fitting, resampling and native gain
application.

[`photo-deployment-results.json`](photo-deployment-results.json) contains graph
hashes, numerical comparisons, resource counts and desktop timing. These float
exports lack INT8 accuracy measurements, phone GPU delegate qualification and
phone end-to-end latency measurements.

## High-resolution processing

The query encoders run on a bounded working image and share their features across
coordinate batches. The classical rectifier chooses output dimensions from the
predicted aspect ratio and observed source sampling. It has no 1200-pixel output
cap. For example, its sizing regression retains a 5850-pixel long edge when the
predicted source grid supports that sampling density. This verifies output sizing;
it does not establish optical resolution or a physical DPI value.

The original-photo SH predictor receives a 256 × 256 working image. The
geometry/SH/ROI-conditioned correction network works at a maximum long edge of
1200 pixels. Its illumination field is resized to the native scan dimensions,
and the gains multiply the native resampled RGB pixels. Increasing the scan
resolution therefore does not increase the learned correction network's input
size. Dense maps, native image arrays and gain application still consume memory
and computation proportional to output pixel count. Peak phone memory, mobile
GPU compatibility, INT8 quality and the single-digit-second target remain
unmeasured.

## Maintained source

The package separates `boundary/`, `aspect/`, `roi/`, `geometry/`, `lighting/`,
`pipeline/`, `data/`, `evaluation/` and `deployment/`. The obsolete marker detector,
its training variants and marker-assisted inference commands have been removed
from the maintained package. The CLI exposes ordinary-photo scanning,
illumination normalization and UVDoc data preparation.

Shared interpolation and resampling remain in `geometry/`. UVDoc reference-mask
preparation is in `data/uvdoc_mask.py` and is used for supervision only. The
synthetic strip renderer now lives in the test fixtures. Tests retain four-edge
content coverage, background-free interpolation, saved-map replay, gain replay,
OCR calculations and file-integrity checks. Historical reports and frozen
archives remain unchanged and continue to describe their original experiments.
