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
positive everywhere inside it. A matched training experiment compares this
sampling policy with the uniform baseline using the same corpus, architecture,
seed, query count and training budget.

Query error measured in normalized paper coordinates does not establish scan
quality. Evaluation also needs the classically fitted backward map, line
straightness, full-page coverage and original-pixel replay. The evaluation tools
report actual input-photo pixel errors separately from errors normalized to a
320 × 320 coordinate extent. Rejected photographs remain in mapping and aspect
summaries. End-to-end and phone deployment measurements remain incomplete.
