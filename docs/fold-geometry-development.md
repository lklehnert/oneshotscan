# Fold and coordinate-model experiments

Geometry improvements are evaluated on the same 126 UVDoc development captures
at native resolution. The acceptance target is a mapping median below 1 and p95
below 2 source-photo pixels, including rejected captures. Reports also retain
320-equivalent errors as a separate diagnostic. The development split has been
used repeatedly for selection, so it cannot measure unseen-data generalization.

The selected checkpoints remain unchanged. The original native baseline accepts
121 of 126 captures and has pooled mapping errors of 7.116 pixels at the median
and 35.978 pixels at p95 in the source-photo frame. Its separate 320-equivalent
errors are 1.576 and 7.552 pixels. The boundary-curve recovery evaluation below
uses the same checkpoints with updated classical geometry. The accuracy target
remains unmet.

## Broader Doc3D training data

The acquisition script `scripts/fetch_doc3d_subset.py` retrieved 640 matched RGB,
backward-map, world-coordinate and UV samples from the
[author's Hugging Face release](https://huggingface.co/datasets/StonyBrook-CVLab/doc3D-dataset).
It reads selected ZIP members through the Hugging Face SDK and pins repository
revision `fd3d37e7c9125c45c587a2eb9a6973f9183436e9`. The selected files contain
2,947,388,114 uncompressed bytes. Acquisition records include file hashes and a
3,500,000,000-byte extraction budget.

Import retained 453 samples and rejected 187 with predominantly black
backgrounds. The mixed corpus now contains 774 UVDoc training captures, 457
Doc3D training samples, including the four earlier public examples, and the
unchanged 126 UVDoc validation captures. The newly acquired Doc3D samples all
belong to training. Their filenames have not been verified as unique mesh
identifiers, so they share a conservative training-only geometry group.

Dense Doc3D UV labels are checked against the declared backward-map convention
before import. Each accepted sample must have at least 90% support at the
comparison locations and paper-coordinate p95 disagreement at most 0.003.
World-coordinate labels may be extrapolated at the page perimeter; missing
interior geometry causes rejection. The import retains original non-black RGB
backgrounds. The initial mixed-data controls use 320 × 320 prepared images.
The native-detail reconstruction described below addresses that input limitation.

`data/oneshotscan-rgb-doc3d-v4/fixed-validation-receipt.json` records unchanged
content hashes for all 126 validation captures. The acquisition and import
receipts remain alongside the data. Dataset coordinate conventions follow the
checks in `src/oneshotscan/data/doc3d_data.py`; the
[Doc3D source repository](https://github.com/cvlab-stonybrook/doc3D-dataset)
describes the available annotation channels.

## Fold supervision and sampling

A separate RGB fold detector learns from changes in surface-normal direction.
World coordinates and material UV maps create its training labels. At inference
it receives only the isolated RGB foreground and predicted mask. Its scores are
zero outside that mask and positive throughout the foreground.

The first detector has 11,713 parameters and was trained on the earlier corpus
with four Doc3D examples. On the 126 development captures, replacing the old ROI
scores increased median fold-region sampling enrichment from 0.996 to 1.683.
Enrichment is the probability of sampling a fold region divided by its share of
foreground area, using the same 75% heatmap and 25% uniform mixture. Fold regions
are defined for scoring by at least ten degrees of local normal change. The
annotation-derived target reaches enrichment 8.243; that value measures a label
construction and is unavailable to the scanner.

This detector comparison holds the coordinate checkpoint fixed. Its forward
coordinate errors therefore remain 2.881 at the median and 8.887 at p95 in
normalized paper coordinates multiplied by 320. Fold-only errors are 4.273 and
12.780 in that frame. These values do not measure native source-photo mapping
accuracy. Subsequent fold-detector runs use the broader mixed corpus.

The 512-pixel fold detector was audited on all 126 native development captures
with predicted boundaries and the corrected native-detail inputs. The audit
compares the heatmap's sampling probabilities with 4,096 actual draws per
capture, using the same 75% learned and 25% uniform mixture as query inference.
Fold regions cover a median 1.94% of the predicted foreground. Their expected
sampling enrichment is 2.169 times uniform sampling; the observed median is
2.174. Boundary-band enrichment is 1.938 expected and 1.923 observed. All 126
captures complete the audit. Every heatmap is positive throughout its predicted
foreground and zero outside it; all sampled points remain inside the foreground.

For `08_00018_1`, fold regions occupy 7.89% of the predicted foreground and receive
844 of 4,096 samples. The heatmap predicts an expected count of 817.1, with a
binomial standard deviation of 25.6. The observed enrichment is 2.610 times
uniform sampling. For `08_00010_1`, fold regions occupy 1.93% of the foreground
and receive 167 samples, compared with an expected 168.6; observed enrichment is
2.110. The audit uses surface-normal annotations only after RGB inference to
score the fold regions. Contour anchors are excluded from these counts.
Rectification accuracy is evaluated separately below.

The command `scripts/audit_native_fold_sampling.py` records expected and realized
density, source hashes and per-capture scoring coverage. The
[follow-up receipt](native-followup-results.json) retains the audit summary and
the two difficult-capture records. The complete report is saved under
`artifacts/oneshotscan-native-fold-sampling-v1/`.

## Coordinate-model changes

The experimental query model can combine quarter-resolution image features with
its coarser spatial features. A third encoder can consume the RGB-predicted fold
field. The fold detector stays frozen, including its running normalization
statistics. The boundary, image and fold encoders run once per photograph and
their cached features support subsequent query batches.

Training can compare coordinate increments at one, four and twelve foreground
pixels and add a cycle loss through the annotated backward map. These annotation
fields supply targets only. The scanner continues to predict its map from RGB
and uses classical resampling for the output image.

The first fold-conditioned coordinate trial failed: its selected forward
paper-frame p95 error was 165.370. Inspection found that offset queries could
cross outside valid geometry labels while the loss treated their zero-filled
coordinates as observations. The corrected loss excludes unsupported queries
from position, shape and cycle losses. Increment and derivative losses require
support at both ends of a pair. Regressions check that changing missing labels
cannot change either the loss or its gradient.

The failed run remains under
`artifacts/oneshotscan-forward-fold-control-6000-v1/` and has not changed the
selected scanner. New checkpoints require native full-split mapping evaluation,
fold-specific scoring, material-line diagnostics, rejection and coverage checks,
and source-pixel replay before selection.

## Native geometry comparisons

The corrected mixed-data control, fold-conditioned model and cached spatial model
were evaluated on all 126 native development captures. They use the same
predicted boundary and aspect models and the mixed-corpus ROI checkpoint. The
selected scanner retains its earlier ROI asset, so these comparisons do not
isolate the effect of coordinate weights alone.

| Geometry configuration | Accepted / 126 | Native median (px) | Native p95 (px) | 320-equivalent median (px) | 320-equivalent p95 (px) |
| --- | --- | --- | --- | --- | --- |
| Selected scanner | 121 | 7.116 | 35.978 | 1.576 | 7.552 |
| Corrected mixed-data control | 119 | 7.201 | 2202.907 | 1.606 | 452.548 |
| Mixed-data model with third fold encoder | 117 | 7.430 | 2202.907 | 1.631 | 452.548 |
| Mixed-data model with cached spatial refinement | 116 | 7.370 | 2202.907 | 1.652 | 452.548 |

Each distribution includes every capture. Rejected captures receive the
source-image diagonal as their native error and the 320-square diagonal as their
normalized error. The new trials reject more than 5% of captures, which places
that penalty at their 95th percentile. Their results do not justify replacing the
selected scanner.

The spatial model's median fold-region error is 10.432 native pixels, including
rejected captures. Accepted spatial-model scans have horizontal and vertical
material-line curvature p95 values of 3.648 and 4.512 pixels in the separate
1000-pixel-long-edge frame. Line statistics are conditional on accepted scans and
usable lines. The saved resampling exactly replays the original pixels for every
accepted scan.

[Comparison receipt](fold-geometry-results.json) records the source reports,
checkpoint hashes and rejection counts.

## Boundary-curve recovery

Re-evaluation with the continuous boundary-curve fallback accepts 122 of the 126
native captures using the selected checkpoints. A controlled comparison changes
only the boundary checkpoint to the broader-data model. Both runs retain all
captures, the 177 × 121 scoring lattice and the original failure penalties.
Mapping errors in the table are measured in pixels.

| Boundary | Accepted / 126 | Native median | Native p95 | 320-eq median | 320-eq p95 |
| --- | --- | --- | --- | --- | --- |
| Selected | 122 | 7.088 | 30.826 | 1.571 | 6.515 |
| Broader data | 122 | 7.145 | 31.487 | 1.579 | 6.716 |

The broader-data boundary does not improve this end-to-end geometry comparison,
so the selected checkpoints remain unchanged. The selected-boundary run has a
fold-region median error of 10.651 source pixels; its fold p95 includes the
2,202.907-pixel failure penalty. Horizontal and vertical line-curvature p95 values
are 3.726 and 4.799 pixels at a 1000-pixel output long edge, conditional on the
122 accepted scans. Source-pixel resampling replays exactly for every accepted
scan. These geometry-only measurements leave the gallery's saved illumination
and full-pipeline timing figures unchanged.

The [follow-up receipt](native-followup-results.json) preserves both source
reports, checkpoint and source hashes, rejection records and unit definitions.

## Native-detail inputs

The corrected 640 × 640 training cache resizes each image directly from its
recorded source file. It contains the same 774 UVDoc training captures, 457 Doc3D
training samples and 126 validation captures. The repair preserves labels,
sample identities, geometry groups and split assignments from the previous cache
reconstruction.

The first cache refresh left Doc3D's inherited `rgb` arrays at 320 × 320 while
rebuilding `blank` at 640 × 640. Training reads `rgb` for Doc3D. This caused the
first high-detail fold-training run to fail. The corrected preparation refreshes
both fields, and dataset loading rejects inconsistent image frames before
training starts.

The corrected cache verifies every model-input image against a direct resize of
the hashed original. All other cached arrays remain bit-identical to the previous
reconstruction. The receipt records 2,549,955,439 cache bytes and 457 repaired
Doc3D RGB arrays. The older integrity check covered `blank` and missed the field
actually consumed by Doc3D training.

The high-detail experiments use 512 × 512 foreground inputs. The coordinate run
also uses a frozen RGB boundary predictor during training to match inference-time
cropping. Its 16,000-step schedule starts from the spatial-model checkpoint; a
separate 6,000-step run trains a compatible fold-importance model. These runs
require full native validation before model selection.

## Spatial representation and resource cost

The spatial variant computes a five-channel coordinate residual field once per
photograph. It combines image features at several resolutions with the
task-specific global encodings. Query batches sample that cached field and add it
to their coordinate predictions. Image RGB is produced by the existing classical
resampler.

For 4,352 queries, the resource profile counts 0.406 billion convolution and linear
multiply-accumulate operations for the default 256-pixel query network, 0.974
billion for the spatial variant at 256 pixels and 3.388 billion at 512 pixels. The
spatial model has 1,700,917 parameters and 6,803,668 bytes of float weights. These
counts exclude interpolation, activations, classical geometry and the other
pipeline stages. The profile uses randomly initialized weights to measure
architecture costs. It does not qualify phone latency or trained accuracy.

The annotation-only native diagnostic separates coordinate prediction from
classical fitting and boundary correction. It supplies oracle material
coordinates to the existing fitter at the actual sampled image locations, then
measures the fitted map before and after boundary correction. It retains the
fixed 177 × 121 scoring lattice, native units and rejection penalties.
Unsupported oracle fitting queries are excluded and counted. Annotation data is
confined to evaluation, and oracle results cannot establish RGB-only scanner
accuracy.

## Recurrent backward-map experiment

The recurrent alternative caches an encoding of foreground RGB and its predicted
mask, then refines paper-to-photo coordinates through shared update steps. A
coarse 9 × 7 prediction initializes an 89 × 61 paper lattice. Each update samples
cached image features at the current photo-coordinate estimates and predicts
coordinate and relative-shape residuals. The relative shape supplies lighting
conditioning; it does not identify calibrated physical depth. Output RGB still
comes from classical source-pixel resampling.

This backend uses a regular paper lattice and does not draw ROI-sampled queries.
Its saved diagnostics identify that choice, and its examples do not fabricate a
sampled point cloud. The default checkpoint set continues to use the
image-to-paper query backend. Progressive recurrent backward-map prediction is
also described in the [DocScanner paper](https://arxiv.org/abs/2110.14968).
The implementation here uses the project's cached RGB encoder and deterministic
feature sampler; no external model weights or implementation were imported.

Training uses the corrected mixed Doc3D/UVDoc corpus, predicted boundaries and
isotropic image augmentation. All intermediate refinement stages receive
coordinate supervision. The objective weights fold regions and the highest-error
5% of nodes and compares coordinate increments and relative shape. Every
1,000 steps, checkpoint selection measures raw-grid source-pixel errors on all
126 original native captures, with failures included. Qualification also requires
the complete native rectification evaluation, including classical boundary
handling and resampling.

The four-update, 512-pixel architecture has 999,244 parameters and 3,996,976 bytes
of float parameter storage. Its network profile counts 1.123 billion convolution
and linear multiply-accumulate operations. With two updates the count is 1.040
billion; with six it is 1.206 billion. The 256-pixel, four-update variant uses
0.405 billion. These architecture profiles use initialized weights with nonzero
prediction heads. They exclude interpolation, activations, preprocessing,
classical geometry and the other pipeline stages. The 512-pixel, four-update
network's two-thread desktop CPU median is 25.95 ms. These measurements provide
no phone latency or trained-accuracy qualification.

`scripts/export_photo_models.py` accepts `--grid-backend recurrent` and an
explicit `--grid-checkpoint`. It retains separate ROI preprocessing at the ROI
model's trained input size and exports the recurrent XY and relative-shape
outputs. A nonzero-weight regression checks ONNX output parity. The
[follow-up receipt](native-followup-results.json) records architecture resources
and implementation validation separately from the native accuracy comparisons.

## Implementation validation

The CPU/export suite passes 526 tests, with 18 CUDA-only cases skipped in that
runtime. The CUDA-required regression run passes all 23 selected cases. Checks
cover deterministic gradients through recurrent feature sampling, training and
checkpoint recovery, fold-density measurements, native scoring coverage,
source-unit scaling and encoder/decoder export parity. Invalid raster coordinates
outside annotation support exposed one new audit-test failure; the fix preserves
the support mask and sets only unsupported scoring coordinates to finite zeros.
The full suite passes after that fix.

Full-suite logs and source hashes are recorded in
`artifacts/oneshotscan-recurrent-roi-validation-v3/` and
`artifacts/oneshotscan-cuda-required-validation-v3/`. The
[follow-up receipt](native-followup-results.json) links both records.
