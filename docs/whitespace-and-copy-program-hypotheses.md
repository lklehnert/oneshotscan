# Whitespace paths and source-address programs

These two candidates replace shape-atlas selection with image-space algorithms.
Both remain unimplemented. They have no measured scanner accuracy, and neither
changes the selected scanner or its checkpoints.

Every inference input is one ordinary, unmarked RGB photograph. The output must
cover the complete visible page, infer its orientation and aspect ratio, resample
source pixels and retain illumination correction. Camera intrinsics, page
annotations and manually supplied dimensions are excluded from inference.

## Classical whitespace paths

The proposed detector follows bright corridors between printed regions. A
corridor can bend or kink in the photograph. Dynamic programming selects paths
that cross little ink, remain between neighboring printed bands and maintain
their order across the page. Paths receive separate scores for ink crossings,
local support, extent and curvature. The detector must store the actual selected
source locations and all rejected candidates with their scores.

An RGB contrast-based boundary detector supplies all four page sides. Ordered
interior paths and the outer sides define complete scanlines. Sampling along
those lines uses source-image arc length; interpolation between lines fills the
page, including margins, titles and page numbers. The initial experiment estimates
interior line spacing from median observed perpendicular gaps and normalizes it
to the detected page extent. It does not assume that every printed line has the
same spacing.

This spacing estimate is a substantive weakness: perspective and foreshortening
can bias every observed gap. Arc length in a photograph also differs from length
on the sheet. Blank pages and illustrations may provide no usable corridors.
Those captures must retain a boundary-only attempt or an explicit rejection in
the full evaluation. No crop around detected text can substitute for the page.

The first controls compare the path scanner with its boundary-only version on
all 126 native photographs. A separate annotation-assisted diagnostic measures
whether selected paths follow constant paper coordinates and whether their
spacing estimate is accurate. That diagnostic measures the observations; it does
not qualify a scanner. Synthetic fixtures include curved corridors, unequal line
spacing, an interrupted corridor, a blank page and an illustration-only page.
Inference must work with ML runtime imports blocked.

## Autoregressive source-address program

The ML candidate describes the sampling operation as a sequence of discrete
instructions. The sequence specifies page aspect and ordered source locations
for a complete paper-coordinate lattice. Each source coordinate uses a high byte
and a low byte, giving 65,536 positions along each input-image axis. Decoding the
program produces a numerical sampling map; the final scan samples the original
photograph and applies the existing illumination correction.

An image encoder and causal token decoder are initialized from scratch. The
training target is the instruction sequence. Conditional token prediction gives
each instruction access to preceding instructions and the RGB image. No shape
atlas, frozen geometry mapper or pretrained recognition model supplies the
answer. The model produces no replacement document text or image content.

The first representation control measures encode/decode error and interpolation
error separately in native source-photo pixels. The coordinate quantization step
is `(axis_length - 1) / 65535` pixels. A coarse lattice may still have unacceptable
interpolation error, even when its coordinates round-trip accurately. The final
lattice must therefore be selected from the measured representation floor.

Token prediction can fail catastrophically when a high byte is wrong. Training
must compare ordinary token cross-entropy with a distance-aware token cost.
Evaluation decodes each complete sequence from its start instruction, without a
ground-truth prefix. Teacher-forced token accuracy cannot stand in for that test.
Malformed, incomplete, out-of-frame or folded sampling programs retain the full
protocol's failure penalties. A topology check may reject a program; it cannot
repair it with annotations or silently remove the difficult points.

[Pix2Seq](https://arxiv.org/abs/2109.10852) describes image-conditioned sequences
of discrete object-description tokens for object detection. It provides a
reference for the sequence formulation. Its detection results do not establish
document-rectification accuracy. This experiment would use its own implementation
and Doc3D/UVDoc training data, without imported model weights or external data.

## Experiments and evidence

1. Implement the whitespace scanner, its dependency-isolation tests and exact
   source-pixel replay checks. Evaluate both its complete version and the
   boundary-only control on all 126 native captures.
2. Test source-address encoding on the full scoring lattice. Report quantization,
   interpolation and unsupported-point errors separately from learned inference.
3. Test ML learnability on four Doc3D and four UVDoc training captures. Report
   complete autoregressive decoding errors in the prepared training frame. These
   eight-capture fits provide no development-set or native-photo qualification.
4. Train the sequence model from scratch on the provenance-checked, expanded
   2,111-capture training split. Preserve the matched Doc3D selection, black-
   background exclusions, geometry/texture split checks and source hashes.
5. Evaluate every promising complete model on the fixed 126 native photographs.
   Pool mapping errors across all scoring points, including rejected captures and
   unsupported points. The target remains below 1 pixel median and below 2 pixels
   at p95 in original source-photo coordinates.

The shared examples remain `08_00010_1`, `08_00018_1` and `10_00041_1`. Completed
approaches must show native input photographs, selected observations, actual
sampling points, rectification, the raw illumination field and the corrected
scan. Keep examples as comparison-table columns and approaches as rows, with raw
inputs in the first row. Preserve failed examples. Repeated development-set
selection does not establish unseen-data generalization.
