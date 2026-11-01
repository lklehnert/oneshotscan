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

The raw photographs appear in the first row. The two weight-free configurations
selected no relative-affine observations on the curled and landscape examples,
so their scans are identical there. All four configurations reject the deep fold. The curled scan
remains upside down, with bowed text columns and a thin background strip. The
landscape scan retains sideways text, folds and table distortion. No manual
rotation, crop or image resizing has been applied to these exports.

| Architecture | 08_00010_1<br>Curled portrait page | 08_00018_1<br>Deep fold | 10_00041_1<br>Landscape page |
| --- | --- | --- | --- |
| Raw input | <a href="examples/relative-affine-native-v2/08_00010_1-input.png"><img src="examples/relative-affine-native-v2/08_00010_1-input.png" width="240" alt="08_00010_1 raw input"></a> | <a href="examples/relative-affine-native-v2/08_00018_1-input.png"><img src="examples/relative-affine-native-v2/08_00018_1-input.png" width="240" alt="08_00018_1 raw input"></a> | <a href="examples/relative-affine-native-v2/10_00041_1-input.png"><img src="examples/relative-affine-native-v2/10_00041_1-input.png" width="240" alt="10_00041_1 raw input"></a> |
| Relative-affine integrable chart (non-ML) | <a href="examples/relative-affine-native-v2/relative_affine-08_00010_1-scan.png"><img src="examples/relative-affine-native-v2/relative_affine-08_00010_1-scan.png" width="240" alt="Relative-affine integrable chart (non-ML): 08_00010_1 rectified scan"></a> | Rejected: The boundary-only chart contains a local foldover | <a href="examples/relative-affine-native-v2/relative_affine-10_00041_1-scan.png"><img src="examples/relative-affine-native-v2/relative_affine-10_00041_1-scan.png" width="240" alt="Relative-affine integrable chart (non-ML): 10_00041_1 rectified scan"></a> |
| Relative-affine chart: boundary-only control | <a href="examples/relative-affine-native-v2/relative_affine_boundary-08_00010_1-scan.png"><img src="examples/relative-affine-native-v2/relative_affine_boundary-08_00010_1-scan.png" width="240" alt="Relative-affine chart: boundary-only control: 08_00010_1 rectified scan"></a> | Rejected: The boundary-only chart contains a local foldover | <a href="examples/relative-affine-native-v2/relative_affine_boundary-10_00041_1-scan.png"><img src="examples/relative-affine-native-v2/relative_affine_boundary-10_00041_1-scan.png" width="240" alt="Relative-affine chart: boundary-only control: 10_00041_1 rectified scan"></a> |
| Learned affine verifier: RGB context | <a href="examples/relative-affine-native-v2/affine_verifier_rgb-08_00010_1-scan.png"><img src="examples/relative-affine-native-v2/affine_verifier_rgb-08_00010_1-scan.png" width="240" alt="Learned affine verifier: RGB context: 08_00010_1 rectified scan"></a> | Rejected: The boundary-only chart contains a local foldover | <a href="examples/relative-affine-native-v2/affine_verifier_rgb-10_00041_1-scan.png"><img src="examples/relative-affine-native-v2/affine_verifier_rgb-10_00041_1-scan.png" width="240" alt="Learned affine verifier: RGB context: 10_00041_1 rectified scan"></a> |
| Learned affine verifier: registration-only control | <a href="examples/relative-affine-native-v2/affine_verifier_registration-08_00010_1-scan.png"><img src="examples/relative-affine-native-v2/affine_verifier_registration-08_00010_1-scan.png" width="240" alt="Learned affine verifier: registration-only control: 08_00010_1 rectified scan"></a> | Rejected: The boundary-only chart contains a local foldover | <a href="examples/relative-affine-native-v2/affine_verifier_registration-10_00041_1-scan.png"><img src="examples/relative-affine-native-v2/affine_verifier_registration-10_00041_1-scan.png" width="240" alt="Learned affine verifier: registration-only control: 10_00041_1 rectified scan"></a> |

## Measured cues, samples and illumination

The cue-density image marks actual boundary and accepted affine-constraint
locations. The sampled-points image shows the source locations used for the
rectification grid. Neither display is a learned heatmap. The illumination PNG
is a clipped visualization; the NPZ downloads preserve the original float32
estimated illumination fields. Those fields are identical between the two
weight-free configurations on these examples. Illumination correction changes pixel gains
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

Both classifiers completed 6,000 optimizer steps with batch size 128 and seed
5711. The prepared corpus covers all 2,111 Doc3D and UVDoc training captures.
Of these, 1,475 supplied 14,837 supported registration observations; 1,856 had
relative affine error at most 0.05. The 636 captures without cached pairs include
five RGB-frontend rejections. All records remain in the preparation audit. The
calibration holdout contains 3,002 observations, including 380 compatible ones.
Both variants have the same initial parameter hash, training captures and
calibration captures. They ran in parallel on an RTX 3070 and an RTX 2080.

| Classifier | Calibration precision | Calibration recall | Calibration ROC AUC | Selected threshold |
| --- | --- | --- | --- | --- |
| RGB context | 0.629 | 0.405 | 0.876 | 0.56 |
| Registration-only control | 0.446 | 0.345 | 0.855 | 0.35 |

These measurements describe the training calibration holdout, which also selected
the checkpoints and thresholds. They are not independent test-set estimates.
The complete scanner evaluations use the unchanged 126 native development
photographs and retain all rejection and unsupported-point penalties.

| Configuration | Accepted / total | Median, native px | p95, native px |
| --- | --- | --- | --- |
| RGB-context verifier and chart | 120 / 126 | 8.394 | 89.036 |
| Registration-only verifier and chart | 120 / 126 | 7.897 | 69.776 |

RGB context improved the measured calibration classification scores, while both
native mapping-error quantiles were worse than the registration-only control.
The RGB-context scanner used 2,380 affine observations across 93 accepted
captures; the control used 313 across 65. Both rejected the same six captures as
the weight-free scanners. Complete source-pixel replay passed for every returned
scan. Neither learned configuration meets the native accuracy target.

On the landscape example, the RGB-context verifier selected four constraints and
measured 9.021 pixels median mapping error and 17.596 pixels p95. The
registration-only control selected none and retained the boundary-only result of
6.480 and 12.224 pixels. The visible folds, table distortion and sideways text
remain. Both learned curled-page scans remain upside down and visibly bowed.

| RGB-context output | Curled portrait `08_00010_1` | Deep fold `08_00018_1` | Landscape `10_00041_1` |
| --- | --- | --- | --- |
| Actual cue locations | [Cue density](examples/relative-affine-native-v2/affine_verifier_rgb-08_00010_1-constraint-cue-density.png) | Rejected | [Cue density](examples/relative-affine-native-v2/affine_verifier_rgb-10_00041_1-constraint-cue-density.png) |
| Sampled source points | [Points](examples/relative-affine-native-v2/affine_verifier_rgb-08_00010_1-sampled-points.png) | Rejected | [Points](examples/relative-affine-native-v2/affine_verifier_rgb-10_00041_1-sampled-points.png) |
| Illumination display | [PNG](examples/relative-affine-native-v2/affine_verifier_rgb-08_00010_1-illumination.png) | Rejected | [PNG](examples/relative-affine-native-v2/affine_verifier_rgb-10_00041_1-illumination.png) |
| Raw illumination field | [Float32 NPZ](examples/relative-affine-native-v2/rgb-08_00010_1-illumination-field.npz) | Rejected | [Float32 NPZ](examples/relative-affine-native-v2/rgb-10_00041_1-illumination-field.npz) |
| Corrected scan | [Scan](examples/relative-affine-native-v2/affine_verifier_rgb-08_00010_1-corrected.png) | Rejected | [Scan](examples/relative-affine-native-v2/affine_verifier_rgb-10_00041_1-corrected.png) |

Raw illumination fields for the registration-only control are available for the
[curled page](examples/relative-affine-native-v2/registration-08_00010_1-illumination-field.npz)
and [landscape page](examples/relative-affine-native-v2/registration-10_00041_1-illumination-field.npz).
The result record preserves source-file hashes, exact array hashes, dimensions
and dtype for all four learned-example fields.

## Implementation checks

A standalone snapshot of the committed source plus the 13 affine-family files
passed 2,276 CPU tests, with 86 skips and 82 warnings. The corpus and existing
image galleries were omitted from that snapshot. The full working tree passed
2,319 CPU tests, with 82 skips and 82 warnings. All 77 focused CUDA tests passed,
including the matched initialization, disabled-context gradients, calibration,
checkpoint replay and scanner integration checks. Black passes on all 13 files.
The result record links the validation receipt and its tested source hashes.
