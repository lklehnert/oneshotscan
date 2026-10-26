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
backgrounds. The prepared cache is still 320 × 320 pixels and limits the detail
available to the current coordinate-model experiments.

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
cannot change either the loss or its gradient. A corrected mixed-data control
run tests these changes before another fold-conditioned comparison.

The failed run remains under
`artifacts/oneshotscan-forward-fold-control-6000-v1/` and has not changed the
selected scanner. New checkpoints require native full-split mapping evaluation,
fold-specific scoring, material-line diagnostics, rejection and coverage checks,
and source-pixel replay before selection.

## Implementation validation

The corrected implementation passes 421 tests in the CPU/export runtime, with
15 CUDA-only tests skipped. The focused GPU suite passes all 23 tests, including
coordinate-loss and fold-conditioning regressions. ONNX checks cover cached
encoder/decoder equivalence for the original model, the image-feature pyramid,
and the fold-conditioned variant. The full-suite log and source hashes are in
`artifacts/oneshotscan-fold-implementation-validation-v3/`.

These regression and export checks do not qualify trained-model accuracy or
phone latency. Native geometry measurements, model selection and mobile runtime
qualification remain separate requirements.
