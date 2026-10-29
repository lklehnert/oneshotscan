# Heuristic and new learned geometry experiments

The first fully heuristic scanner completed the fixed 126-capture native
evaluation with 7.920 pixels median mapping error and a p95 of 2,202.907 pixels.
It accepted 116 captures and rejected 10. The p95 includes the source-diagonal
penalty for rejected and unsupported points. The target remains below 1 pixel
median and below 2 pixels p95 in original source-photo coordinates.

Two new learned methods use different learning objectives: conditional flow
matching generates a sampling map, and a candidate-distortion network scores
proposed rectifications. Both start from random weights and use the expanded
2,111-capture Doc3D/UVDoc training split. Both completed 25,000 optimizer steps.
The candidate-distortion scanner completed all 126 native captures: median error
was 7.916 pixels and p95 was 2,202.907 pixels, with 116 accepted captures and
10 rejections. Its aggregate accuracy changed little from the heuristic
initialization. The conditional-flow evaluation has also completed all 126
captures. It returned a map for every capture, but its median valid output
fraction was 0.1805%. Unsupported-point penalties put both its median and p95
mapping errors at 2,202.907 pixels. Neither learned method meets the target.

## Input, rendering and evaluation

Every scanner receives one ordinary unmarked RGB image. Camera calibration,
page dimensions, geometry annotations and ground-truth boundaries are unavailable
to inference. The classical method estimates camera pose, focal length and page
proportions from image evidence. The flow method predicts its own page perimeter
and proportions. The candidate-distortion method starts from the classical fit.

The scanner samples the original floating-point source pixels through its
predicted geometry. A classical bright-pixel envelope estimates an illumination
field, which supplies multiplicative correction gains. This encoded-RGB
correction does not identify physical paper albedo or environmental lighting.
No method generates replacement document content.

The fixed development protocol uses 126 native-resolution UVDoc compositions,
with textures rendered into the captured blank-page photographs. Annotations
define those compositions and the post-inference scores. The scanner sees only
the resulting RGB image. Every capture contributes the same 177 × 121
material-coordinate scoring lattice. Rejections and unsupported points retain
their penalties. Fold regions, page margins, proportions, material-line distortion
and exact source-pixel replay are reported separately. Repeated use of this split
for development prevents an unseen-data generalization claim.

## Fully heuristic scanner

The detector ranks brightness-threshold contours using their area, solidity and
local contrast. It refines the chosen contour with quarter-pixel Lab-contrast
profiles and estimates four corners from the contour. A connected-component
graph groups likely printed characters into curved or kinked traces. Trace
scores combine component count, page span and consistency of component height.
They are heuristic rankings of presumed straight paper-space objects.

The geometric model is a ruled sheet divided into 16 strips. Each strip preserves
material arc length across the sheet. Its rotation, translation, focal length,
page height and fold angles are fitted jointly with the traces' unknown
paper-space heights. Three focal-length initializations are compared using the
image-derived fitting objective. The principal point is assumed to be the image
center, with square pixels and zero lens distortion; no measured camera
intrinsics are supplied.

This surface represents one family of parallel folds. It cannot represent
arbitrary crumpled sheets. All ten rejected captures triggered the projected-cell
foldover or degeneracy guard. The experiment has not isolated the contributions
of surface restrictions, initialization, false traces and optimization to those
failures.

The common curled-page example, `08_00010_1`, has 29.478 pixels median error and
80.676 pixels p95. Its evidence overlay shows a right-edge contour extending into
the background and traces joining different text rows or crossing an
illustration. The scan retains visible text curvature and background slivers.
The deep-fold example, `08_00018_1`, is rejected. The landscape example,
`10_00041_1`, has 5.110 pixels median error and 12.953 pixels p95, with visible
distortion in text and table rules. These examples use the same capture IDs as
the [architecture comparison](architecture-comparison.md).

The geometric coordinate convention chooses a page corner from its position in
the photograph. It does not determine which way the printed text should be read.
Automatic text reading-orientation correction remains absent.

## Conditional flow matching over geometry

`GeometryFlow` learns the velocity along a probability path from random
coordinate fields to annotated page maps. It also learns a velocity for the
logarithm of the page width-to-height ratio. The training objective combines
coordinate-velocity mean squared error with a weighted aspect-velocity error.
Its convolutional RGB encoder and U-Net-like vector-field head contain 2,395,875
trainable parameters. They share no weights or frozen coarse mapper with the
retired experiments.

Inference integrates the learned vector field with the second-order Heun method.
The predeclared complete-scanner settings are 64 integration steps and seed 1741.
RGB features are sampled at the current coordinate hypothesis during integration.
The generated perimeter supplies the page mask. Invalid map cells and unsupported
source samples remain visible to the scoring contract; the probability-flow
formulation does not guarantee an injective page map.

A state-dependent analytic ODE test checks second-order numerical convergence.
A separate RGB-only diagnostic compares 32, 64 and 128 steps at a fixed seed, then
compares three seeds at 64 steps. These comparisons measure raw-map sensitivity.
A higher-step sample is not an exact reference, and stable predictions do not
establish accurate geometry or calibrated uncertainty. Full native scanner
evaluation remains necessary.

The flow run processed 99,953 compositions in 25,000 optimizer steps. The
predeclared final checkpoint was used without development-score selection.
Training took 4,274.39 seconds on an RTX 2080, with 1,385,097,728 bytes peak
allocated CUDA memory and 16,849,481,728 bytes peak process RAM.

The design uses conditional flow matching as described in
[Flow Matching for Generative Modeling](https://arxiv.org/html/2210.02747v1).
[DvD](https://arxiv.org/html/2505.21975v1) provides a document-specific example of
coordinate-level diffusion. This implementation uses its own flow-matching model
and training code; it does not reproduce DvD or use its weights.

## Learned candidate-distortion score

`PatchDistortionEnergy` learns to score RGB patches sampled through candidate
maps. Positive patches use the training geometry. Matched negative patches add
area-preserving anisotropic strain and quadratic bending in paper coordinates.
A paired ranking loss and a positive-score anchor train all 630,913 parameters
from scratch. The network has no coordinate or image-output head.

At inference, the new classical scanner supplies the initial physical sheet.
The critic scores 42 patch locations on that sheet. A bounded, 80-step optimizer
adjusts its camera and fold parameters while retaining image-derived boundary
and corner constraints. Alternating patch locations form fitting and held-out
subsets. An update is kept only if it improves the fitting score and the held-out
score, keeps patch support and positive depth, passes topology checks, and
worsens boundary p95 by no more than 0.5 source pixels. Otherwise the initial fit
is retained.

The held-out patches come from the same photograph; this safeguard tests score
consistency within an image. It does not supply independent validation or
establish geometric correctness. Font shapes, illustrations, layout and page
proportions can bias the learned score. The critic also inherits the classical
detector and restricted surface family. A classical initialization rejected
before optimization remains a rejection.

The completed training run used all 2,111 training IDs: 1,337 Doc3D and 774 UVDoc
captures. It processed 99,953 compositions in 25,000 optimizer steps. The
checkpoint was selected at that predeclared final step. No development score
selected it. Training took 2,026.54 seconds on an RTX 3070, with 347,335,680 bytes
peak allocated CUDA memory and 17,013,592,064 bytes peak process RAM. These
measurements cover training on that workstation and do not describe phone
inference.

## Experiment decisions

The heuristic trial fails the native accuracy requirement, including on the two
accepted gallery examples. Its ten foldover rejections also limit any
candidate-distortion run that requires the same valid initialization. The
critic's completed native evaluation retained the same ten rejections. Of the
116 accepted captures, 22 passed the RGB-only safeguards for a geometry update;
the other 94 retained their initialization. The pooled median changed from
7.920 to 7.916 native pixels, and p95 stayed at the failure penalty. These results
do not show a useful end-to-end improvement.

The completed flow-matching trial fails the full native accuracy requirement.
Returning a map for every capture did not establish usable geometry: the
median valid output fraction was 0.1805%, and both pooled error quantiles reached
the unsupported-point penalty. The raw-grid diagnostic measured 30.278 pixels
median and 71.003 pixels p95 before support penalties. Those raw-grid values
cannot replace the complete-scanner scores.

A second non-ML scanner now fits a triangulated sheet with inferred depth, focal
length and aspect ratio. It uses RGB contrast boundaries and connected curves
assigned to both paper directions. Penalties on three-dimensional edge lengths
approximate an isometric sheet without restricting folds to parallel strips.
On the three shared native examples, all three fits were accepted, but pooled
mapping error was 23.445 pixels median and 78.802 pixels p95, including unsupported
points. Original-source replay was exact. This three-case probe fails the target
and does not qualify the scanner on the complete 126-capture protocol.

## Implementation validation

The mesh-era CPU/export suite passed 1,232 tests, with 42 CUDA-only skips and
79 warnings, in 59.34 seconds. A separate CUDA-named regression run passed
46 tests on an RTX 3070. The [results receipt](fresh-method-results.json) links
the logs and source hashes. These counts apply to the recorded implementation
and predate the subsequently added representation diagnostics. Test results
validate implementation contracts; they do not demonstrate scanner accuracy.

The first full run passed 1,190 tests and failed one existing float32 affine-solve
fixture. Its unit-coordinate endpoint differed by one machine epsilon,
1.1920928955e-7, while the assertion allowed 1e-7. The failure reproduced in
isolated processes. The fixture now uses one epsilon for its declared dtype and
also tests float64. No coordinate-conversion implementation or native-pixel
accuracy threshold changed. The failed receipt is retained.

The mesh-era formatting check passed for its 34 authored or materially changed
Python files. An earlier repository-wide check found three unchanged legacy or
vendor files that would need formatting; they were left untouched. The earlier
receipt remains linked from the results registry and preserves that failure.

## Source and reproducibility

The maintained implementations are under `src/oneshotscan/geometry`,
`src/oneshotscan/pipeline` and `src/oneshotscan/evaluation`. Training records
preserve the manifest hash, source hashes, optimizer state and all training IDs.
Both learned trials use only the provenance-checked Doc3D/UVDoc corpus, with the
matched expanded Doc3D subset and its predominantly black-background filter.
Training and development capture IDs are disjoint; independence of every
underlying physical mesh has not been established.

Native evaluations freeze source snapshots and record checkpoint hashes. Their
journals store the original per-point errors and capture identities, allowing an
interrupted evaluation to recover committed captures without averaging quantiles
or rerunning them. The common examples preserve the input, actual sampled
locations, scan, raw illumination array and corrected image. Sampling-density
displays are labeled separately from learned heatmaps.

The installed scanner defaults remain unchanged while these experiments are
evaluated. Previous artifacts remain available as historical evidence. The
architecture comparison retains the same three examples across completed
approaches.
