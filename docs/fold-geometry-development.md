# Fold and coordinate-model experiments

Geometry improvements are evaluated on the same 126 UVDoc development captures
at native resolution. The acceptance target is a mapping median below 1 and p95
below 2 source-photo pixels, including rejected captures. Reports also retain
320-equivalent errors as a separate diagnostic. The development split has been
used repeatedly for selection, so it cannot measure unseen-data generalization.

The selected scanner remains unchanged. Its baseline accepts 121 of 126 captures
and has pooled mapping errors of 7.116 pixels at the median and 35.978 pixels at
p95 in the native source-photo frame. The corresponding 320-equivalent errors
are 1.576 and 7.552 pixels. The accuracy target remains unmet.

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
accuracy. A larger fold-detector run uses the broader mixed corpus.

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

## Implementation validation

The CPU/export suite passes 469 tests, with 17 CUDA-only cases skipped in that
runtime. The focused GPU suite passes 80 tests; four ONNX cases are covered by the
CPU/export runtime. Checks include deterministic coordinate gradients, frozen
fold-detector state, native model-input pixels, source-unit scaling, and cached
encoder/decoder export parity. The full-suite log and source hashes are recorded
in `artifacts/oneshotscan-spatial-detail-validation-v3/`.
