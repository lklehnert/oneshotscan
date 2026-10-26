# Photo-only model development

The current scanner accepts one unmarked RGB photograph. It predicts the boundary,
foreground sampling heatmap, aspect ratio, image-to-paper coordinates and
illumination. Geometry annotations are used to create training compositions and
to score predictions after inference.

The aspect model described here has completed training. Raw-photo lighting and
ROI-conditioned correction still require training, and the complete photo-only
scanner has not passed end-to-end quality evaluation. The calibrated results in
[`rgb-pipeline.md`](rgb-pipeline.md) describe an earlier profile.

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

The learned ROI model supplies a smooth foreground heatmap. Sampling retains
uniform coverage, with 25% of draws uniform and 75% weighted by the predicted
heatmap. Scores are exactly zero outside the predicted boundary and strictly
positive everywhere inside it. Two completed training runs use the same corpus,
architecture, seed, query count and 8,000-step budget. One samples training
queries uniformly; the other uses the learned heatmap. Both use the same
heatmap-weighted sampling policy during inference.

Query error measured in normalized paper coordinates does not establish scan
quality. Evaluation also needs the classically fitted backward map, line
straightness, full-page coverage and original-pixel replay. The evaluation tools
report actual input-photo pixel errors separately from errors normalized to a
320 × 320 coordinate extent. Rejected photographs remain in mapping and aspect
summaries. End-to-end and phone deployment measurements remain incomplete.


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
