# oneshotscan

oneshotscan studies full-page rectification and illumination correction from
one ordinary unmarked RGB document photograph. Geometry determines where to
sample the original pixels; illumination correction applies multiplicative gains.
Camera intrinsics, page dimensions, markers and annotation files are unnecessary
at inference.

## Start here: geometry-only raw scan

The default `scan` command now uses a small, reproducible **UVDoc + original-pixel
sampling** path instead of the experimental multi-model chain. It predicts a
non-planar backward grid from a page-filling photo/crop with the
published MIT-licensed UVDoc weights, and samples the high-resolution original
RGB exactly once. It does **not** whiten the paper, remove shadows, synthesize
text, or reconstruct hidden texture. A PNG, a validity mask and the replayable
grid are saved together.

```sh
# Tested stack: Python 3.12. Choose the PyTorch build appropriate to your machine.
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . -c requirements-raw.txt
python scripts/download_raw_model.py
oneshotscan scan --image photo.jpg --output result --device cpu
# result/scan.png, valid.png, backward-map.npz, diagnostics.json
```

The default is now **four-view coordinate consensus** (`--quality balanced`).
For substantial backgrounds, the improved optional learned-framing path is:

```sh
python scripts/download_docres_models.py --only mask  # extra713 MB; explicit download
oneshotscan scan --image photo.jpg --output framed-result --quality framed --device cuda
```

Use a working CUDA PyTorch build for `cuda`; CPU also works but learned framing
is much slower. `--quality fast` retains the v1 single-view algorithm.
`--refine-boundary` adds an experimental RGB-edge coordinate correction; it can
regress individual cases and is not default. See the
**[v2 results, alternatives, instructions and limitations](docs/raw-scanner-v2.md)**
and **[all-case v2 gallery](docs/examples/raw-scanner-v2/gallery.md)**.

The subsequent **[v3 training/geometry investigation](docs/raw-scanner-v3-research.md)**
is disclosed as a negative research result: no new candidate replaces v2, and
WarpDoc `fold-0001` is not claimed fixed. Its
[all-arm comparison](docs/examples/raw-scanner-v3/fold-0001.md) and audited
numerical evidence are retained instead of promoting a regression.

The **[v4 localization investigation](docs/raw-scanner-v4-research.md)** separates
paper isolation from interior dewarping. An opt-in repository script now rescues
two off-axis WarpDoc captures using source-only predicted-mask consistency;
the other63 regression maps stay exactly v2 Framed. This is **not** a general
crease fix or a new default. See the
[all-five comparison gallery](docs/examples/raw-scanner-v4/gallery.md), including
unchanged results, rejected controls and undefined sparse scores.

The [v4 quality follow-up](docs/raw-v4-followup.md) measures two interior-only
geometry proposals and separate illumination corrections. The relighting
experiment writes a derived image; it does not replace the v4 raw output.
The [broader v4 pipeline study](docs/raw-v4-methods.md) compares 24 combinations,
adds a registered-blank lighting check, and documents two different tradeoffs
from the original photo to a separate illumination-corrected scan.
The [v4 shadow-transfer study](docs/raw-v4-regional.md) tests regional lighting
and observed-paper anchoring on UVDoc plus two external shadow-pair sets.
See the **[complete V4 source-light gallery](docs/examples/raw-v4-source-light-gallery/README.md)**
for all 65 cases: input, raw scan, bounded classical correction, two learned
corrections and a separate light-field preview. The
[classical gallery](docs/examples/raw-v4-full-gallery/README.md) preserves the
original four-method comparison on the same scans.
The [source-photo lighting experiments](docs/raw-v4-source-light.md) test
surrounding context and mixed pages with folds, gradients and crease shadows.
The [learned illumination study](docs/raw-v4-intrinsic.md) compares field
prediction with and without context and adds an experimental light-only export.
The [follow-up](docs/raw-v4-intrinsic-followup.md) compares real-pair adaptation
and simulated surface lighting, including mixed and isolated crease failures.
The [light refinement study](docs/raw-v4-light-refinement.md) separates spatial
shadow correction from the choice of a paper exposure and tests finer evidence
from the original photograph and its unwarped scan.
The [print-preservation experiments](docs/raw-v4-light-material.md) test whether
the light field stays stable when the page material changes, alongside real
shadow-pair results and a separate signed exposure adjustment.
The [paper-color study](docs/raw-v4-paper-color.md) isolates the blue-violet
cast and remaining shadow in UVDoc `00002`, and compares signed color fields
against the strongest classical correction on the same V4 pixels.
The [mixed-light tests](docs/raw-v4-light-detail.md) measure response to
known light changes on original photographs, including the center of narrow
creases; they also document the opt-in bounded classical field export.

The [optional CUDA renderer](docs/raw-render-cuda.md) accelerates the final
original-RGB sampling on NVIDIA GPUs. Enable it with `--render-device cuda`;
`--device` still controls geometry inference separately. CPU rendering remains
the default. This changes rendering time, not localization or dewarping.

For full-frame modes, photograph/crop the page closely. The old optional
`--crop auto` helps some large-background inputs but is **experimental and can fail
badly**. Use `--rotate 90` for a sideways page (CCW), and
`--aspect-ratio 0.70710678` **only if** the desired portrait A-series
paper ratio is known. Otherwise the aspect is explicitly an approximate
projected-arc estimate, not a metric size measurement. `--device cuda` requires
working CUDA; it never silently falls back. Inference never downloads weights.
The old chain remains available as `--backend research` with its own model assets.

The [v1 measurements](docs/raw-scanner.md) and
[v1 gallery](docs/examples/raw-scanner-v1/gallery.md) remain archived. This is a useful
baseline, not a claim that arbitrary severe folds or subpixel accuracy are solved.

## Archived research experiments

The [image-local meta-adaptation pilot](docs/meta-adaptation-experiment.md)
trained a model through an unlabeled parameter update. On eight training
captures, that update lowered its dense mapping error from 4.491 / 17.412 to
1.065 / 3.377 pixels median / p95 in the prepared 640-pixel analysis frame.
The joint-trained model without adaptation scored 0.452 / 1.876 pixels. The
capacity gate and a subsequent known-view comparison both failed. This
training-only trial adds no native scanner result.

A later [training-input audit](docs/native-information-audit.md) found one
Doc3D capture with a recorded black-background fraction of 0.6268 in that
fixture, and three entries at or above 0.5 in the shared full corpus. The new
training guard requires a fraction below 0.5, leaving 2,108 eligible captures.
The historical experiments do not satisfy that background requirement.

### Training-content retrieval and C4

The [training-content retrieval experiment](docs/content-and-cyclic-experiments.md)
rejected all 126 native development captures. Its median and p95 mapping errors
both equal the 2,202.907-pixel rejection penalty. A known-training-page control
also rejected four of six photographs. These tests do not isolate unfamiliar
page content as the cause of rejection.

The paired learned trial trained an exact quarter-turn-equivariant C4 network
and a conventional C1 control with nearly equal parameter counts. On all 126
native captures, dense mapping errors were 11.842 pixels median and 26.857 pixels
p95 for C4, compared with 12.033 and 27.955 pixels for C1. Both returned every
scan with exact source-pixel replay and missed the target of below 1 pixel
median and 2 pixels p95. The [report](docs/content-and-cyclic-experiments.md)
explains the hypotheses and controls. Its
[native gallery](docs/examples/content-cyclic-native-v1/gallery.md) shows the
same three photographs and the retained geometry and reading-orientation errors.

### Earlier mapping-connection and symmetry trials

The [mapping-connection experiment](docs/mapping-connection-experiment.md) and
its coordinate control completed the fixed 126-capture native protocol. Both
returned 126 scans with exact source-pixel replay. Mapping errors, including
unsupported-point penalties, were 14.272 pixels median and 44.512 pixels p95
for the connection model, and 10.894 and 26.833 pixels for the control. Both
miss the target of below 1 pixel median and 2 pixels p95. The
[native comparison](docs/examples/mapping-connection-native-v1/gallery.md) shows
the same three photographs, with raw inputs first. Its
[diagnostics](docs/examples/mapping-connection-native-v1/diagnostics.md) retain
sampling locations, illumination fields and corrected scans.

A separate [single-object symmetry screen](docs/symmetry-cue-experiment.md)
found weak aggregate evidence at fine displacement scales. This annotation-
assisted cue diagnostic supplies no complete scanner mapping.

### Earlier color and categorical trials

The [color and categorical study](docs/chromatic-and-joint-experiments.md)
evaluated RGB color reconstruction without learned weights and joint categorical
geometry with learned neighbor costs on all 126 native development captures.

| Configuration | Accepted / 126 | Median error | p95 error |
| --- | ---: | ---: | ---: |
| Color-quadric reconstruction (non-ML) | 118 | 10.250 px | 2202.907 px |
| Zero-height geodesic control (non-ML) | 126 | 9.326 px | 43.483 px |
| Hard joint categorical geometry | 126 | 22.109 px | 53.820 px |
| Independent categorical geometry, same weights | 126 | 22.065 px | 54.499 px |

Errors use native source-photo pixels, including rejection and unsupported-point
penalties. All four configurations fail the target of less than 1 pixel median
and 2 pixels p95. The
[native-resolution comparison](docs/chromatic-and-joint-experiments.md#the-same-three-native-photographs)
shows both rejected portrait examples and the accepted geometry failures. Its
[diagnostic links](docs/examples/chromatic-and-joint-native-v1/diagnostics.md)
expose sampled points, cue and sampling density, raw illumination arrays, and
corrected source-pixel scans.

### Earlier relative-affine trials

The [relative-affine experiment](docs/affine-relations-experiment.md) compares a
weight-free scanner with two learned local observation verifiers. All four
configurations completed the fixed 126-capture native development protocol,
including rejection and unsupported-point penalties.

| Configuration | Median, native px | p95, native px | Rejected / total |
| --- | --- | --- | --- |
| Relative-affine chart, non-ML | 8.261 | 80.468 | 6 / 126 |
| Boundary-only control, non-ML | 7.694 | 82.189 | 6 / 126 |
| Learned verifier with RGB context | 8.394 | 89.036 | 6 / 126 |
| Learned registration-only verifier | 7.897 | 69.776 | 6 / 126 |

All four miss the target of below 1 pixel median and 2 pixels p95 in original
source-photo coordinates. The report shows the same curled, deep-fold and
landscape cases, actual cue locations and sampled points, raw float32 illumination
fields, and corrected scans. The learned models share their initial weights and
training/calibration captures. RGB context improved calibration classification
scores while worsening both scanner error quantiles relative to the
registration-only control.

New non-ML cue screens test local texture regularity and repeated printed
shapes. Across 126 captures, local rank preferred the annotation-derived
reference in 63.7% of supported perturbations with a maximum displacement of
2 native source pixels. On the three shared cases, repeated-shape matches
occupied 3.5–20.7% of page bins and none of the outer bins. These diagnostic
measurements do not provide a complete scanner mapping or meet the accuracy
target.

### Earlier scanner trials

Earlier experiments included a fully heuristic scanner and two newly initialized
learned methods: conditional flow matching over geometry and candidate-distortion
scoring. The heuristic trial accepted 116 of the fixed 126 native captures,
with 7.920 pixels median mapping error and 2,202.907 pixels p95 including failure
penalties. The candidate-distortion model changed the median to 7.916 pixels and
retained the same ten rejections. The conditional-flow model returned maps for all
126 captures, but unsupported points put both error quantiles at 2,202.907 pixels.
All three fail the target of less than 1 pixel median and 2 pixels p95 in original
source-photo coordinates. The
[fresh-method report](docs/fresh-geometry-approaches.md) explains these failures
and a separate three-case probe of a non-ML triangulated-sheet solver.

The [architecture comparison](docs/architecture-comparison.md) shows the same
three native-resolution photographs across completed approaches. The installed
baseline below remains unchanged while these experiments are evaluated.

### Heuristic evidence and outputs

These native-resolution development compositions show the curled page
`08_00010_1`, the deep fold `08_00018_1`, and the landscape page `10_00041_1`.
The deep fold is rejected. The other two scans retain visible geometric errors
and background slivers. Trace scores are heuristic component rankings; this
scanner uses no learned heatmap. Select an image to open the stored PNG.

| Stage | Curled page | Deep fold | Landscape page |
| --- | --- | --- | --- |
| Input | <a href="docs/examples/heuristic-ribbon-v1/08_00010_1-input.png"><img src="docs/examples/heuristic-ribbon-v1/08_00010_1-input.png" width="220" alt="08_00010_1: heuristic input"></a> | <a href="docs/examples/heuristic-ribbon-v1/08_00018_1-input.png"><img src="docs/examples/heuristic-ribbon-v1/08_00018_1-input.png" width="220" alt="08_00018_1: heuristic input"></a> | <a href="docs/examples/heuristic-ribbon-v1/10_00041_1-input.png"><img src="docs/examples/heuristic-ribbon-v1/10_00041_1-input.png" width="220" alt="10_00041_1: heuristic input"></a> |
| Detected contour and trace samples | <a href="docs/examples/heuristic-ribbon-v1/08_00010_1-sampled-points.png"><img src="docs/examples/heuristic-ribbon-v1/08_00010_1-sampled-points.png" width="220" alt="08_00010_1: heuristic detected contour and trace samples"></a> | Rejected: projected foldover or degenerate cells | <a href="docs/examples/heuristic-ribbon-v1/10_00041_1-sampled-points.png"><img src="docs/examples/heuristic-ribbon-v1/10_00041_1-sampled-points.png" width="220" alt="10_00041_1: heuristic detected contour and trace samples"></a> |
| Trace scores | <a href="docs/examples/heuristic-ribbon-v1/08_00010_1-trace-scores.png"><img src="docs/examples/heuristic-ribbon-v1/08_00010_1-trace-scores.png" width="220" alt="08_00010_1: heuristic trace scores"></a> | Rejected: projected foldover or degenerate cells | <a href="docs/examples/heuristic-ribbon-v1/10_00041_1-trace-scores.png"><img src="docs/examples/heuristic-ribbon-v1/10_00041_1-trace-scores.png" width="220" alt="10_00041_1: heuristic trace scores"></a> |
| Rectification | <a href="docs/examples/heuristic-ribbon-v1/08_00010_1-scan.png"><img src="docs/examples/heuristic-ribbon-v1/08_00010_1-scan.png" width="220" alt="08_00010_1: heuristic rectification"></a> | Rejected: projected foldover or degenerate cells | <a href="docs/examples/heuristic-ribbon-v1/10_00041_1-scan.png"><img src="docs/examples/heuristic-ribbon-v1/10_00041_1-scan.png" width="220" alt="10_00041_1: heuristic rectification"></a> |
| Illumination display | <a href="docs/examples/heuristic-ribbon-v1/08_00010_1-illumination.png"><img src="docs/examples/heuristic-ribbon-v1/08_00010_1-illumination.png" width="220" alt="08_00010_1: heuristic illumination display"></a> | Rejected: projected foldover or degenerate cells | <a href="docs/examples/heuristic-ribbon-v1/10_00041_1-illumination.png"><img src="docs/examples/heuristic-ribbon-v1/10_00041_1-illumination.png" width="220" alt="10_00041_1: heuristic illumination display"></a> |
| Corrected scan | <a href="docs/examples/heuristic-ribbon-v1/08_00010_1-corrected.png"><img src="docs/examples/heuristic-ribbon-v1/08_00010_1-corrected.png" width="220" alt="08_00010_1: heuristic corrected scan"></a> | Rejected: projected foldover or degenerate cells | <a href="docs/examples/heuristic-ribbon-v1/10_00041_1-corrected.png"><img src="docs/examples/heuristic-ribbon-v1/10_00041_1-corrected.png" width="220" alt="10_00041_1: heuristic corrected scan"></a> |

The illumination PNGs are display-clipped. Unmodified fields and geometric
parameters are available in the raw arrays for the
[curled page](docs/examples/heuristic-ribbon-v1/08_00010_1-geometry.npz) and
[landscape page](docs/examples/heuristic-ribbon-v1/10_00041_1-geometry.npz).
The encoded-RGB field estimates a bright-pixel envelope; it does not identify
physical albedo or environmental lighting.

## Pipeline

1. Predict the page boundary from RGB.
2. Isolate the foreground using that boundary.
3. Predict a smooth region-of-interest (ROI) heatmap. Scores are exactly zero
   outside the boundary and strictly positive everywhere inside it.
4. Predict the width-to-height ratio from the isolated foreground and boundary,
   independently of the ROI heatmap.
5. Encode the boundary and foreground image once with two jointly trained
   encoders. A coordinate decoder uses those features and positional encoding to
   map batches of image x/y queries to normalized paper u/v and relative shape.
   Sampling draws 4,096 interior query locations from a probability distribution
   that gives 75% weight to the learned ROI heatmap and 25% to uniform foreground
   coverage. Another 256 queries lie on the predicted boundary. Each interior
   draw has the same mixture distribution; individual points have no
   ROI-versus-uniform source label.
6. Fit a regularized backward map, constrain its page edges to the predicted
   boundary, and resample the original photograph with classical interpolation.
7. Predict degree-two spherical-harmonic lighting coefficients from the original
   photo alone.
8. Predict an illumination field from rectified RGB, predicted geometry, the
   lighting coefficients and the ROI heatmap.
9. Convert the field to bounded gains and multiply the rectified original pixels.

The encoders learn with the coordinate task; they have no autoencoder
reconstruction objective. Geometry guards reject folds, overlaps and incomplete
page footprints. Masked interpolation excludes background taps. Absolute paper
size remains ambiguous from a single photo, so output proportions are learned
and pixel dimensions follow observed source sampling. Portrait and landscape
pages are supported; automatic text reading-orientation correction is absent.

The installed pipeline above is the current baseline. Architecture experiments
compare it with recurrent refinement, spatial U-Nets and paper-space
cross-attention. One U-Net predicts the backward sampling map directly. Another
predicts paper coordinates at image locations; a classical solver inverts that
field. The cross-attention model lets paper queries read spatial image features
and refines its map using image features sampled at predicted source locations.
These alternatives use RGB and the predicted page mask without ROI-sampled
model queries. All scan pixels still come from classical resampling. The
[architecture comparison](docs/architecture-comparison.md) records the completed
native-resolution results and the configurations currently in training. Its
[visual comparison](docs/architecture-comparison.md#visual-comparison-on-the-same-three-captures)
shows the same three raw inputs and each architecture's rectified outputs.

The immediate priority is mapping error below 1 source-photo pixel at the median
and below 2 pixels at p95 across all 126 development captures, including failures.
Mobile optimization follows demonstration of that accuracy. The current models
have not met it.

## Run a scan

Install the package and its PyTorch dependency:

```bash
python -m pip install -e '.[train]'
```

Install the six trained checkpoints in one model directory as described in
[the asset table](docs/photo-only-development.md#trained-model-assets), then run:

```bash
export ONESHOTSCAN_MODELS=/path/to/installed/models
python -m oneshotscan scan --image photo.jpg --output scan-output
```

The model directory is installation configuration. Each scan needs only the
photo and an output location. Saved results include the rectified scan, corrected
scan, raw illumination field, gain map, backward map and diagnostics. The default
models use the available CUDA device or fall back to CPU.

## Full-resolution development examples

These inputs combine native-resolution UVDoc captures with held-out textures.
They are synthesized document compositions at 1920 × 1080 or 1080 × 1920 pixels,
not independent phone photographs.

The first three gallery columns show the clean photograph, the learned ROI
heatmap and the actual locations passed to the coordinate model. Blue dots show
the interior queries and orange dots show the additional boundary queries. The
heatmap is divided by its per-photo maximum for display. Every thumbnail links
to its native-resolution PNG. The fitted lattice has a separate diagnostic link
below the query view.

The illumination column shows the predicted field before gain calculation.
The last column applies the saved gains to the rectified scan. `08_00010_1`
retains substantial geometric distortion; `08_00018_1` is the deep-fold
development case. The last row shows a rejected page and has no scan or
lighting output.

| Original photo | ROI heatmap | Sampled query points | Rectified scan | Raw illumination field | Corrected scan |
| --- | --- | --- | --- | --- | --- |
| 08_00000_1<br><a href="docs/examples/photo-only-native-v2/08_00000_1-input.png"><img src="docs/examples/photo-only-native-v2/08_00000_1-input.png" width="180" alt="08_00000_1 Original photo"></a> | <a href="docs/examples/photo-only-native-v2/08_00000_1-roi.png"><img src="docs/examples/photo-only-native-v2/08_00000_1-roi.png" width="180" alt="08_00000_1 ROI heatmap"></a> | <a href="docs/examples/photo-only-native-v2/08_00000_1-queries.png"><img src="docs/examples/photo-only-native-v2/08_00000_1-queries.png" width="180" alt="08_00000_1 Sampled query points"></a><br><a href="docs/examples/photo-only-native-v2/08_00000_1-lattice.png">Fitted lattice</a> | <a href="docs/examples/photo-only-native-v2/08_00000_1-scan.png"><img src="docs/examples/photo-only-native-v2/08_00000_1-scan.png" width="180" alt="08_00000_1 Rectified scan"></a> | <a href="docs/examples/photo-only-native-v2/08_00000_1-illumination.png"><img src="docs/examples/photo-only-native-v2/08_00000_1-illumination.png" width="180" alt="08_00000_1 Raw illumination field"></a> | <a href="docs/examples/photo-only-native-v2/08_00000_1-corrected.png"><img src="docs/examples/photo-only-native-v2/08_00000_1-corrected.png" width="180" alt="08_00000_1 Corrected scan"></a> |
| 08_00009_1<br><a href="docs/examples/photo-only-native-v2/08_00009_1-input.png"><img src="docs/examples/photo-only-native-v2/08_00009_1-input.png" width="180" alt="08_00009_1 Original photo"></a> | <a href="docs/examples/photo-only-native-v2/08_00009_1-roi.png"><img src="docs/examples/photo-only-native-v2/08_00009_1-roi.png" width="180" alt="08_00009_1 ROI heatmap"></a> | <a href="docs/examples/photo-only-native-v2/08_00009_1-queries.png"><img src="docs/examples/photo-only-native-v2/08_00009_1-queries.png" width="180" alt="08_00009_1 Sampled query points"></a><br><a href="docs/examples/photo-only-native-v2/08_00009_1-lattice.png">Fitted lattice</a> | <a href="docs/examples/photo-only-native-v2/08_00009_1-scan.png"><img src="docs/examples/photo-only-native-v2/08_00009_1-scan.png" width="180" alt="08_00009_1 Rectified scan"></a> | <a href="docs/examples/photo-only-native-v2/08_00009_1-illumination.png"><img src="docs/examples/photo-only-native-v2/08_00009_1-illumination.png" width="180" alt="08_00009_1 Raw illumination field"></a> | <a href="docs/examples/photo-only-native-v2/08_00009_1-corrected.png"><img src="docs/examples/photo-only-native-v2/08_00009_1-corrected.png" width="180" alt="08_00009_1 Corrected scan"></a> |
| 08_00010_1<br><a href="docs/examples/photo-only-native-v2/08_00010_1-input.png"><img src="docs/examples/photo-only-native-v2/08_00010_1-input.png" width="180" alt="08_00010_1 Original photo"></a> | <a href="docs/examples/photo-only-native-v2/08_00010_1-roi.png"><img src="docs/examples/photo-only-native-v2/08_00010_1-roi.png" width="180" alt="08_00010_1 ROI heatmap"></a> | <a href="docs/examples/photo-only-native-v2/08_00010_1-queries.png"><img src="docs/examples/photo-only-native-v2/08_00010_1-queries.png" width="180" alt="08_00010_1 Sampled query points"></a><br><a href="docs/examples/photo-only-native-v2/08_00010_1-lattice.png">Fitted lattice</a> | <a href="docs/examples/photo-only-native-v2/08_00010_1-scan.png"><img src="docs/examples/photo-only-native-v2/08_00010_1-scan.png" width="180" alt="08_00010_1 Rectified scan"></a> | <a href="docs/examples/photo-only-native-v2/08_00010_1-illumination.png"><img src="docs/examples/photo-only-native-v2/08_00010_1-illumination.png" width="180" alt="08_00010_1 Raw illumination field"></a> | <a href="docs/examples/photo-only-native-v2/08_00010_1-corrected.png"><img src="docs/examples/photo-only-native-v2/08_00010_1-corrected.png" width="180" alt="08_00010_1 Corrected scan"></a> |
| 08_00016_1<br><a href="docs/examples/photo-only-native-v2/08_00016_1-input.png"><img src="docs/examples/photo-only-native-v2/08_00016_1-input.png" width="180" alt="08_00016_1 Original photo"></a> | <a href="docs/examples/photo-only-native-v2/08_00016_1-roi.png"><img src="docs/examples/photo-only-native-v2/08_00016_1-roi.png" width="180" alt="08_00016_1 ROI heatmap"></a> | <a href="docs/examples/photo-only-native-v2/08_00016_1-queries.png"><img src="docs/examples/photo-only-native-v2/08_00016_1-queries.png" width="180" alt="08_00016_1 Sampled query points"></a><br><a href="docs/examples/photo-only-native-v2/08_00016_1-lattice.png">Fitted lattice</a> | <a href="docs/examples/photo-only-native-v2/08_00016_1-scan.png"><img src="docs/examples/photo-only-native-v2/08_00016_1-scan.png" width="180" alt="08_00016_1 Rectified scan"></a> | <a href="docs/examples/photo-only-native-v2/08_00016_1-illumination.png"><img src="docs/examples/photo-only-native-v2/08_00016_1-illumination.png" width="180" alt="08_00016_1 Raw illumination field"></a> | <a href="docs/examples/photo-only-native-v2/08_00016_1-corrected.png"><img src="docs/examples/photo-only-native-v2/08_00016_1-corrected.png" width="180" alt="08_00016_1 Corrected scan"></a> |
| 08_00018_1<br><a href="docs/examples/photo-only-native-v2/08_00018_1-input.png"><img src="docs/examples/photo-only-native-v2/08_00018_1-input.png" width="180" alt="08_00018_1 Original photo"></a> | <a href="docs/examples/photo-only-native-v2/08_00018_1-roi.png"><img src="docs/examples/photo-only-native-v2/08_00018_1-roi.png" width="180" alt="08_00018_1 ROI heatmap"></a> | <a href="docs/examples/photo-only-native-v2/08_00018_1-queries.png"><img src="docs/examples/photo-only-native-v2/08_00018_1-queries.png" width="180" alt="08_00018_1 Sampled query points"></a><br><a href="docs/examples/photo-only-native-v2/08_00018_1-lattice.png">Fitted lattice</a> | <a href="docs/examples/photo-only-native-v2/08_00018_1-scan.png"><img src="docs/examples/photo-only-native-v2/08_00018_1-scan.png" width="180" alt="08_00018_1 Rectified scan"></a> | <a href="docs/examples/photo-only-native-v2/08_00018_1-illumination.png"><img src="docs/examples/photo-only-native-v2/08_00018_1-illumination.png" width="180" alt="08_00018_1 Raw illumination field"></a> | <a href="docs/examples/photo-only-native-v2/08_00018_1-corrected.png"><img src="docs/examples/photo-only-native-v2/08_00018_1-corrected.png" width="180" alt="08_00018_1 Corrected scan"></a> |
| 10_00041_1<br><a href="docs/examples/photo-only-native-v2/10_00041_1-input.png"><img src="docs/examples/photo-only-native-v2/10_00041_1-input.png" width="180" alt="10_00041_1 Original photo"></a> | <a href="docs/examples/photo-only-native-v2/10_00041_1-roi.png"><img src="docs/examples/photo-only-native-v2/10_00041_1-roi.png" width="180" alt="10_00041_1 ROI heatmap"></a> | <a href="docs/examples/photo-only-native-v2/10_00041_1-queries.png"><img src="docs/examples/photo-only-native-v2/10_00041_1-queries.png" width="180" alt="10_00041_1 Sampled query points"></a><br><a href="docs/examples/photo-only-native-v2/10_00041_1-lattice.png">Fitted lattice</a> | <a href="docs/examples/photo-only-native-v2/10_00041_1-scan.png"><img src="docs/examples/photo-only-native-v2/10_00041_1-scan.png" width="180" alt="10_00041_1 Rectified scan"></a> | <a href="docs/examples/photo-only-native-v2/10_00041_1-illumination.png"><img src="docs/examples/photo-only-native-v2/10_00041_1-illumination.png" width="180" alt="10_00041_1 Raw illumination field"></a> | <a href="docs/examples/photo-only-native-v2/10_00041_1-corrected.png"><img src="docs/examples/photo-only-native-v2/10_00041_1-corrected.png" width="180" alt="10_00041_1 Corrected scan"></a> |
| 08_00015_1<br><a href="docs/examples/photo-only-native-v2/08_00015_1-input.png"><img src="docs/examples/photo-only-native-v2/08_00015_1-input.png" width="180" alt="08_00015_1 input photograph"></a> | — | — | Rejected: The RGB point grid folds or overlaps at the page boundary | — | — |

[Gallery provenance and image hashes](docs/examples/photo-only-native-v2/gallery.json)
record the source report, selected captures and output dimensions. The gallery
shows both orientations and retains a failure alongside accepted examples.
[Sampling visualization receipts](docs/photo-sampling-visualization-results.json)
link the query overlays to the saved prediction arrays.

## Measured quality and remaining limits

The gallery's native-resolution development run accepts 121 of 126 captures. Fixing
foreground padding so it matches the encoders' training frame improved acceptance
from 110 to 121 without changing the weights or geometric safety checks. Five
captures still fail the folded-boundary check. Accepted output long edges range
from 708 to 1236 pixels, and their footprints cover the entire predicted page
mask. This is coverage of the predicted mask; boundary prediction can still err.

Across all 126 captures, including rejection penalties, mapping error is
7.12 source pixels at the median and 35.98 pixels at the 95th percentile.
Accepted scans exactly replay source-pixel resampling and saved gain application.
On supported pixels of accepted scans, illumination correction reduces pooled
encoded-RGB MAE from 0.27854 to 0.03249. That lighting metric compares against the
known composition texture at the predicted map and excludes geometry error.

A later geometry-only evaluation with improved boundary-curve handling accepts
122 of 126 captures using the same selected checkpoints. Mapping error is
7.09 source pixels at the median and 30.83 at p95; the separate 320-equivalent
values are 1.571 and 6.515 pixels. Replacing only the boundary checkpoint with
the broader-data model gives 7.14 and 31.49 source pixels and still rejects four
captures. The selected checkpoints remain unchanged. The required median below
1 and p95 below 2 source pixels remains unmet. The
[follow-up receipt](docs/native-followup-results.json) retains both protocol
summaries and their rejection records.

A separate native-capture audit measures the newer 512-pixel fold detector's
sampling effect. Across all 126 captures, actual sample density in fold regions
has median enrichment of 2.174 times uniform foreground sampling; the expected
value from the heatmaps is 2.169. The
[fold report](docs/fold-geometry-development.md#fold-supervision-and-sampling)
separates these sampling measurements from rectification accuracy. The gallery
retains the earlier installed models.

For the gallery run, warm per-photo end-to-end time is 1.07 seconds at the median
and 1.44 seconds at
the 95th percentile on the remote CPU with two threads. These measurements do
not establish phone GPU latency. The six models contain 1,637,111 parameters;
eight fixed-shape float ONNX graphs pass the recorded numerical comparisons.
Phone GPU delegates, INT8 accuracy and the target of fewer than ten seconds per
scan remain unqualified. Dense maps and native scan arrays also need memory
qualification at 500-dpi-sized outputs.

The selected checkpoints described above use 774 UVDoc training captures and
four public Doc3D examples. The first expansion added 453 matched Doc3D RGB,
backward-map, world-coordinate and UV samples; import rejected 187 acquired
samples with predominantly black backgrounds. All 126 validation captures
retain their previous content hashes. The
[fold and coordinate experiments](docs/fold-geometry-development.md) record that
acquisition and its failed trials. The later
[background audit](docs/native-information-audit.md) documents exceptions to the
nonblack-background requirement in these historical corpora. The original
checkpoints remain unchanged.

The development split has been used repeatedly for model selection. The lighting
references describe encoded-RGB compositions and do not establish recovery of
physical albedo. Occluded, saturated or unresolved source content cannot be
faithfully recovered by this pipeline.

The current CPU/export runtime passes 679 regression tests and skips 24
CUDA-only cases. Separate CUDA tests pass finite, deterministic gradient checks
for both direct U-Net formulations and the paper-space cross-attention model.
Their tests also cover nonzero ONNX predictions, checkpoint recovery and
scanner integration. The
[architecture receipt](docs/architecture-comparison-results.json) links the test
log and source hashes. The earlier 23-case CUDA run is recorded in the
[follow-up receipt](docs/native-followup-results.json). Dataset quality,
failed scans, conditioning ablations and export measurements are reported
separately:

- [Photo-only development report](docs/photo-only-development.md)
- [Native-resolution quality receipt](docs/photo-native-results.json)
- [Lighting and conditioning ablations](docs/photo-lighting-results.json)
- [Trained float-export measurements](docs/photo-deployment-results.json)
- [Image-to-paper sampling comparison](docs/photo-forward-query-results.json)

## Source layout

`src/oneshotscan/` groups the maintained code by role: `boundary/`, `aspect/`,
`roi/`, `geometry/`, `lighting/`, `pipeline/`, `data/`, `evaluation/` and
`deployment/`. The obsolete marker-detector package and its public commands have
been removed. Dataset supervision stays in the data and evaluation modules.

## Historical experiments

The [calibrated RGB five-stage profile](docs/rgb-pipeline.md),
[earlier backward-query experiments](docs/rgb-query-experiments.md) and
[marker-assisted archive](docs/historical-marker-readme.md) use earlier input contracts.
Their results and galleries remain historical records. They do not establish
quality for the current photo-only pipeline. The reference image-resampling
shader is described in [the shader sketch](docs/shader.md).
