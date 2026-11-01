# Chromatic self-calibration and joint categorical geometry

These experiments test three inference mechanisms: a weight-free color-physics
reconstruction, a learned policy that chooses geometry edits, and learned
categorical source locations with joint label selection. All scanners use one
ordinary unmarked RGB photograph. Geometry annotations provide training targets
and post-inference measurements. Source-pixel resampling and classical
illumination correction produce the output image.

The required accuracy remains below 1 pixel median and 2 pixels p95 in native
source-photo coordinates across all 126 fixed development captures, including
rejections and unsupported points. Repeated use of this development split limits
claims about unseen-data generalization.

## How these mechanisms differ from earlier experiments

The color method fits a global quadratic constraint on RGB values from smooth
paper patches in the supplied photograph. It resolves a remaining orientation
parameter using gradient integrability, then derives page coordinates from
geodesic distances on the reconstructed surface. This changes both the
measurement and the geometric decoder used by earlier printed-line,
spectral-texture and learned-normal experiments. It shares the low-level RGB
contrast detector and source-pixel renderer with earlier scanners; it uses no
learned geometry weights.

The edit policy observes the photograph and the current geometry state. It
predicts action values for a finite set of geometric edits, including stopping.
Its inference procedure repeatedly changes a geometry program, whereas earlier
continuous map regressors predict a mapping directly. This policy starts from
its declared frame-wide state and contains no frozen coarse mapper.

The joint categorical model retains several discrete source-cell candidates at
each material-grid point. Learned neighbor displacements score combinations of
candidates. A finite-label solver chooses a hard configuration. This differs from
the earlier coordinate regressors and the transport model's weighted coordinate
readout. The spatial encoder and material grid remain familiar components; the
changed hypothesis concerns multimodal source-location prediction and joint
selection.

## Weight-free color-quadric reconstruction

For a uniform diffuse material under a spatially constant, invertible RGB
lighting transform, a linear RGB vector c and unit surface normal n satisfy
c = L n. The corresponding quadratic constraint is cᵀ Q c = 1, where
Q = L⁻ᵀ L⁻¹. The scanner estimates Q from RGB-selected smooth paper patches. It
projects the fitted matrix to positive eigenvalues using an explicit
regularization prior.

The factorization leaves an unknown rotation. The implementation aligns the mean
inferred direction with the source Z axis and chooses the remaining in-plane
rotation by minimizing curl in the inferred slope field. Least-squares gradient
integration supplies a height field under an orthographic approximation.
Opposing-side shortest-path distances on the source-height mesh define page
coordinates and an aspect estimate. A matched control sets every height to zero
and runs the same geodesic decoder.

These assumptions are restrictive. Ordinary photographs may have spatially
varying illumination, additive ambient light, colored printing, shadows and an
unknown camera response. The implementation assumes the standard inverse sRGB
transfer and limits slopes to a declared range. The positive-matrix projection,
gauge choice and orthographic camera model are priors. A small fitting residual
cannot certify physical lighting, height, page proportions or mapping accuracy.
Unsupported color fits are rejected without substituting the no-color control.

The implementation is in `geometry/chromatic_quadric.py` and
`pipeline/chromatic_quadric_scanner.py` under `src/oneshotscan`. Synthetic tests
recover the quadratic constraint under its stated image-formation model, verify
gradient integration and check exact source-pixel replay. A separate import test
blocks ML runtimes for the complete control pipeline.

### Evidence motivating the color experiment

The preceding RGB patch screen measured color variation on all 126 captures. Its
annotation-assisted follow-up held out patches within each capture while fitting
a color-to-normal relation. Observed encoded RGB gave 6.346° median normal error
and 21.058° p95; the constant-normal baseline gave 8.682° and 27.885°. The fit used
geometry annotations for calibration and scoring. It supplies no qualifying
scanner result and cannot calibrate the ordinary-photo inference pipeline.

The primary paper [3D Face Reconstruction using Color Photometric Stereo with
Uncalibrated Near Point Lights](https://arxiv.org/html/1904.02605v2) uses three
differently colored near lights and a 3D morphable face model for self-calibration.
Its discussion identifies spectral ambiguity when reflectance varies. [Solving
Uncalibrated Photometric Stereo Using Fewer
Images](https://arxiv.org/abs/1702.00506) uses multiple images under changing
directional illumination, with experiments using as few as four to six images.
Those capture and calibration requirements exceed this scanner's ordinary-photo
input contract. The color-quadric reconstruction therefore remains an
experimental hypothesis requiring complete native-photo evaluation.

## Closed-loop edit policy: failed capacity control

On eight frozen training compositions, the learned return policy increased
mapping error from 130.191 pixels median and 231.258 pixels p95 to 233.665 and
883.452 pixels. Selecting by the learned immediate-reward head gave 707.493 and
1,273.346 pixels. These measurements use the square 640-pixel analysis frame.

An annotation-reward oracle using the same edit mechanism reached 0.103 pixels
median and 0.179 pixels p95. This control shows that the available edits can fit
those training maps. The learned action selection failed; the audit does not
isolate its cause. The failed policy was not promoted to full-corpus training or
native scanner qualification.

## Joint categorical source locations

Each point on a 33 × 25 material grid predicts a categorical distribution over
16 × 16 source cells, a bounded offset within each cell, and neighbor
displacements. Four candidate cells per point enter joint decoding. A separate
head predicts log aspect. Training combines categorical negative log-likelihood,
subcell and neighbor-displacement Huber losses, and log-aspect error. Inference
uses hard selected source sites throughout.

The solver reports an energy and lower bound for the supplied retained
candidates. A closed energy gap certifies the finite cost problem only. It does
not certify candidate coverage, geometric injectivity or agreement with the
photographed page. The unary-only control uses the same weights and selects each
point's highest-scoring cell independently.

At 2,500 steps, the eight-capture capacity control measured 20.786 pixels median
and 77.479 pixels p95 with unary decoding, and 20.537 and 79.353 pixels with joint
decoding. At 25,000 steps, both decoders reached approximately 0.012 pixels median
and 0.038 pixels p95. These are memorization measurements in the square 640-pixel
analysis frame. The longer control had already placed the correct training
positions in the top unary candidates, so it demonstrates no benefit from joint
selection on those eight captures.

The full-corpus cache contains two frozen RGB compositions for each of 2,111
training captures: 1,337 Doc3D and 774 UVDoc captures. It retains the previously
filtered Doc3D subset and the unchanged 126-capture development split. The cache
records source hashes, row hashes and zero training/development capture-ID
overlap. Full-corpus training uses a 512 × 512 RGB input, balanced source sampling
and random initial weights. Its checkpoint stores optimizer and random-generator
state for strict interrupted-run recovery.
