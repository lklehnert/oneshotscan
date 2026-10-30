# Glyph shape and joint paper assignment

These experiments start from fixed glyph shapes and globally coupled assignments.
The atlas, statistical-shape, metric and earlier coordinate-model experiments remain
historical evidence. Their checkpoints and unfinished training runs are unused here.

## Fixed-font inverse typography

A training-free scanner could infer deformation by fitting printed characters to
font outlines. Each character supplies an absolute shape prior, including letters
that occur only once. The proposed fit would estimate character identity, font,
scale and deformation jointly, then recover a page mapping that makes those local
fits agree. Contrast-based page detection would supply the outer boundary.

The first experiment tests whether this cue can distinguish small mapping errors.
It compares symmetric edge distances to fixed rasterized font templates. Matching
removes translation and uniform scale while retaining shear and unequal horizontal
and vertical scale. The bank contains ordinary installed fonts with recorded hashes;
it contains no learned OCR model or complete document template.

The diagnostic uses geometry annotations to construct a correctly rectified reference
and deliberate source-coordinate perturbations. Glyph locations are selected once
on the reference and retained for every comparison. Missing glyphs receive a penalty.
Captures without eligible glyphs remain in the report. The diagnostic cannot qualify
as RGB-only scanner inference. A full scanner is worth implementing only if glyph
shape consistently distinguishes errors near the native-pixel accuracy target.
Font mismatch, character ambiguity and text-free pages are explicit failure modes.

DocMatcher uses an expected document template at inference
([Hertlein et al., WACV 2025](https://felixhertlein.github.io/doc-matcher/)).
That requirement would violate this scanner's input contract. The proposed font bank
supplies generic character shapes without knowing the photographed document.

## Learned joint transport

The second hypothesis treats geometry as a joint allocation of paper area to image
locations. A randomly initialized RGB convolutional encoder predicts assignment
costs and the amount of paper area represented by each image location. A
log-domain Sinkhorn solver balances the allocation against fixed paper-area weights
and predicted image-area weights. The expected source location of each paper node
then defines the sampling map. A separate head predicts the aspect ratio.

The allocation couples all nodes through its area constraints. It has no frozen
coarse mapper, coordinate-regression branch, coordinate-query decoder, or predicted
normal or intrinsic-metric field. Geometry labels supply training distributions;
inference receives only RGB. The output scan samples original photograph pixels.

The initial gates are target representability, solver marginal error, finite
training gradients and a fixed eight-training-capture fit. The principal objective
is assignment likelihood, with supervision for image-area weights and aspect ratio.
No coordinate, straightness, boundary-fitting or topology loss is added to rescue
an unsuccessful likelihood formulation. A successful training fit would justify a
from-scratch trial on all 2,111 provenance-checked training captures. Full scanner
assessment would use all 126 native development captures and preserve rejection
and unsupported-point penalties.

[SuperGlue](https://arxiv.org/abs/1911.11763) estimates feature correspondences using
a differentiable optimal-transport solver. Its authors'
[repository](https://github.com/magicleap/SuperGluePretrainedNetwork) supplies weights
trained on other datasets. Those weights and datasets are excluded here. The
proposed RGB-to-paper allocation is a new project experiment using that established
solver concept; it has no claim to novelty in optimal transport.
