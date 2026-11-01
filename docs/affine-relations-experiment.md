# Relative-affine document rectification

The weight-free relative-affine scanner completed the fixed 126-capture native
protocol. It accepted 120 captures and rejected six, with 8.261 pixels median
mapping error and 80.468 pixels p95 in original source-photo coordinates. Its
boundary-only control measured 7.694 and 82.189 pixels. Both include rejection
and unsupported-point penalties and fail the target of below 1 pixel median
and 2 pixels p95.

## Geometry from repeated printed shapes

The scanner detects the page through RGB contrast and registers repeated printed
shapes within the photograph. Each accepted registration gives a local affine
transformation between two source-image locations. A robust sparse solve fits a
photo-to-paper coordinate field whose derivatives agree with those measured
transformations. Boundary constraints assign one constant paper coordinate to
each detected side; they leave position along that side free. A smoothness term
and a boundary-only prior regularize regions without observations.

The solver checks local orientation and backtracks updates that would create
foldovers. It then inverts the field over the complete rectangular paper domain.
Bilinear resampling reads the original photograph. The estimated aspect ratio
uses opposing boundary arclengths; this heuristic does not establish the true
paper proportions under general deformation.

The new component is the integrable coordinate-field solve. The contrast outline,
within-photo motif registration and source-pixel renderer are shared with earlier
heuristic experiments. Inference uses no learned weights, OCR, fixed font
reference, supplied camera intrinsics, paper dimensions or geometry annotations.

## Full native comparison

| Configuration | Accepted / total | Median, native px | p95, native px |
| --- | --- | --- | --- |
| Relative-affine chart | 120 / 126 | 8.261 | 80.468 |
| Matched boundary-only chart | 120 / 126 | 7.694 | 82.189 |

Relative-affine observations affected 60 of the 120 accepted captures, with 1,879
observations in total. Capture-level median error improved in 28 cases and
worsened in 32; the remaining 60 accepted captures were unchanged. The aggregate
median worsened while p95 decreased slightly. These results do not support an
accuracy improvement over the control.

Both configurations rejected the same six captures because their boundary-only
initial charts contained local foldovers. The relative-affine scanner's fold-region
median was 13.198 native pixels, with p95 at the 2,202.907-pixel penalty. Its
five-percent page-margin region measured 5.243 pixels median and 95.113 pixels
p95. Complete source-pixel replay passed for every returned scan. Replay verifies
how the pixels were sampled; it does not establish that their geometry is correct.

The development split has been used repeatedly for selection. These scores do
not establish unseen-data generalization. Exact report identities, both pixel
units and region measurements are in [the result record](affine-relations-results.json).

## The same three native cases

The raw photographs appear in the first row. The two completed configurations
selected no relative-affine observations on the curled and landscape examples,
so their scans are identical there. Both reject the deep fold. The curled scan
remains upside down, with bowed text columns and a thin background strip. The
landscape scan retains sideways text, folds and table distortion. No manual
rotation, crop or image resizing has been applied to these exports.

| Architecture | 08_00010_1<br>Curled portrait page | 08_00018_1<br>Deep fold | 10_00041_1<br>Landscape page |
| --- | --- | --- | --- |
| Raw input | <a href="examples/relative-affine-native-v1/08_00010_1-input.png"><img src="examples/relative-affine-native-v1/08_00010_1-input.png" width="240" alt="08_00010_1 raw input"></a> | <a href="examples/relative-affine-native-v1/08_00018_1-input.png"><img src="examples/relative-affine-native-v1/08_00018_1-input.png" width="240" alt="08_00018_1 raw input"></a> | <a href="examples/relative-affine-native-v1/10_00041_1-input.png"><img src="examples/relative-affine-native-v1/10_00041_1-input.png" width="240" alt="10_00041_1 raw input"></a> |
| Relative-affine integrable chart (non-ML) | <a href="examples/relative-affine-native-v1/relative_affine-08_00010_1-scan.png"><img src="examples/relative-affine-native-v1/relative_affine-08_00010_1-scan.png" width="240" alt="Relative-affine integrable chart (non-ML): 08_00010_1 rectified scan"></a> | Rejected: The boundary-only chart contains a local foldover | <a href="examples/relative-affine-native-v1/relative_affine-10_00041_1-scan.png"><img src="examples/relative-affine-native-v1/relative_affine-10_00041_1-scan.png" width="240" alt="Relative-affine integrable chart (non-ML): 10_00041_1 rectified scan"></a> |
| Relative-affine chart: boundary-only control | <a href="examples/relative-affine-native-v1/relative_affine_boundary-08_00010_1-scan.png"><img src="examples/relative-affine-native-v1/relative_affine_boundary-08_00010_1-scan.png" width="240" alt="Relative-affine chart: boundary-only control: 08_00010_1 rectified scan"></a> | Rejected: The boundary-only chart contains a local foldover | <a href="examples/relative-affine-native-v1/relative_affine_boundary-10_00041_1-scan.png"><img src="examples/relative-affine-native-v1/relative_affine_boundary-10_00041_1-scan.png" width="240" alt="Relative-affine chart: boundary-only control: 10_00041_1 rectified scan"></a> |
| Learned affine-observation verifier | Native evaluation pending | Native evaluation pending | Native evaluation pending |

## Measured cues, samples and illumination

The cue-density image marks actual boundary and accepted affine-constraint
locations. The sampled-points image shows the source locations used for the
rectification grid. Neither display is a learned heatmap. The illumination PNG
is a clipped visualization; the NPZ downloads preserve the original float32
estimated illumination fields. Those fields are identical between the two
configurations on these examples. Illumination correction changes pixel gains
without generating document content. The fields do not identify physical albedo
or environmental lighting.

| Output | Curled portrait `08_00010_1` | Deep fold `08_00018_1` | Landscape `10_00041_1` |
| --- | --- | --- | --- |
| Actual cue locations | [Cue density](examples/relative-affine-native-v1/relative_affine-08_00010_1-constraint-cue-density.png) | Rejected | [Cue density](examples/relative-affine-native-v1/relative_affine-10_00041_1-constraint-cue-density.png) |
| Sampled source points | [Points](examples/relative-affine-native-v1/relative_affine-08_00010_1-sampled-points.png) | Rejected | [Points](examples/relative-affine-native-v1/relative_affine-10_00041_1-sampled-points.png) |
| Illumination display | [PNG](examples/relative-affine-native-v1/relative_affine-08_00010_1-illumination.png) | Rejected | [PNG](examples/relative-affine-native-v1/relative_affine-10_00041_1-illumination.png) |
| Raw illumination field | [Float32 NPZ](examples/relative-affine-native-v1/08_00010_1-illumination-field.npz) | Rejected | [Float32 NPZ](examples/relative-affine-native-v1/10_00041_1-illumination-field.npz) |
| Corrected scan | [Scan](examples/relative-affine-native-v1/relative_affine-08_00010_1-corrected.png) | Rejected | [Scan](examples/relative-affine-native-v1/relative_affine-10_00041_1-corrected.png) |

## Learned observation verification

The ML variant learns whether a measured local affine transformation agrees with
paper geometry. Its inputs are two RGB-and-ink context patches plus observed
registration features; its output is a compatibility probability. Training labels
use geometry only after RGB has selected the candidate observations. This learner
predicts no absolute page coordinates and contains no earlier frozen mapper.

A matched registration-only control disables the RGB context features while
retaining the same initial parameters and decision head. Both variants use the
same classical boundary, chart solver and renderer. Whole training captures are
held out for calibration, with possible shape overlap between those partitions.
The calibration threshold maximizes F0.5, which gives precision more weight than
recall. Development geometry is excluded from this fitting and calibration.

The classifiers are implemented; full-corpus preparation, training and native
evaluation remain unfinished. Classification tests and training-only controls
cannot satisfy the scanner's native mapping-error target.

## Implementation checks

A standalone snapshot of the committed source plus the 13 affine-family files
passed 2,276 CPU tests, with 86 skips and 82 warnings. The corpus and existing
image galleries were omitted from that snapshot. The full working tree passed
2,319 CPU tests, with 82 skips and 82 warnings. All 77 focused CUDA tests passed,
including the matched initialization, disabled-context gradients, calibration,
checkpoint replay and scanner integration checks. Black passes on all 13 files.
The result record links the validation receipt and its tested source hashes.
