# Content retrieval and quarter-turn constraints

The training-content retrieval scanner and both learned configurations completed
the fixed 126-capture development protocol. None met the aggregate native-pixel
mapping-error target. Retrieval rejected every capture. The exact-C4 network
slightly improved both pooled error quantiles relative to its conventional
control in this paired run. Both learned scanners returned 126 scans with exact
source-pixel replay.

| Configuration | Accepted / total | Median, native source px | p95, native source px |
| --- | ---: | ---: | ---: |
| Training-content retrieval, no learned weights | 0 / 126 | 2202.907 | 2202.907 |
| Exact-C4 network | 126 / 126 | 11.842 | 26.857 |
| Conventional C1 control | 126 / 126 | 12.033 | 27.955 |

The primary scores use the dense 177 × 121 material-coordinate lattice.
Annotation-grid measurements are recorded separately in the JSON reports.

The accuracy target remains below 1 pixel median and 2 pixels p95 in native
source-photo coordinates, including rejected captures and unsupported scoring
sites. These repeatedly used development captures do not establish unseen-data
generalization. [Exact results and evidence hashes](content-and-cyclic-results.json)
link to repository-local copies of the completed reports.

## Heuristic: retrieve printed content from training pages

This hypothesis uses the identity of the printed page to find material-to-image
correspondences. A fixed SIFT descriptor library stores features from rectified
training RGB, their page coordinates and page aspect ratios. Query RGB selects
candidate training pages automatically. Mutual descriptor matches and a robust
homography select consistent correspondences; a thin-plate spline predicts the
whole page map. The selected training page supplies an aspect-ratio prior.

The library contains 320,064 descriptors from 2,111 training captures:
1,337 Doc3D and 774 UVDoc. Training annotations prepare the library. Validation
pages are excluded from it, and inference accepts only the photograph. The
expanded matched Doc3D preparation applied a black-background filter. A later
[input audit](native-information-audit.md) found three entries with recorded
black-background fractions at or above 0.5, so this historical corpus fails the
current background requirement. The compressed feature archive occupies
42,662,515 bytes; the library stores no additional RGB copies.

This is a printed-content retrieval hypothesis. The earlier shape-atlas screen
selected geometry with annotations. Earlier repeated-glyph tests sought matches
within one image, while texture interventions tested learned appearance
invariance. Here, matches to an automatically selected training page supply
material coordinates. Success depends on sufficient recognizable content in
the training library.

The implementation requires at least 24 geometrically consistent matches,
material-coordinate spans of at least 0.6 on each axis, and a convex-hull area of
at least 0.35. A matched fragment cannot stand for a recovered complete page.
Extrapolated margins remain predictions subject to the full scoring protocol.
The scanner would use its predicted map to resample the original photograph
and apply multiplicative illumination correction.

The falsification criterion was the fixed native126 accuracy target with every
rejection retained. The trial failed:

| Measurement | Result |
| --- | ---: |
| Accepted / rejected | 0 / 126 |
| Median / p95, native source px | 2202.907 / 2202.907 |
| No template passed registration gates | 123 captures |
| Too few fixed content features | 3 captures |

No scan or illumination field was produced for these rejected captures. The
native report therefore supplies no successful source-pixel replay result.
Synthetic scanner tests separately verify replay and illumination when a
registration succeeds.

### Known-training-page control

Six training photographs were selected before inference: the first three
library entries per source with at least 150 stored descriptors. The original
cached RGB photographs were submitted to the unchanged retrieval algorithm,
without supplying their IDs or matching templates. Annotations entered only
for scoring after retrieval.

Two Doc3D captures passed registration; one Doc3D capture and all three UVDoc
captures were rejected. The two accepted maps had median / p95 errors of
0.726 / 11.115 and 0.873 / 8.978 pixels in their cached 512-pixel photographs.
Including all six captures gives a median and p95 of 724.077 pixels, the cached
photograph's rejection penalty.

These training-only measurements are outside the native development protocol.
They show that the current retrieval and registration pipeline also fails on
known content. The controls do not isolate unfamiliar page content as the cause
of the 126-capture failure. The [control report](data/content-and-cyclic-v1/content-training-control.json)
retains all six selections and outcomes.

## Learned hypothesis: enforce quarter-turn equivariance

The C4 network constrains its learned convolutions across the four quarter-turn
orientations. Rotating the square analysis image induces a corresponding
rotation of its feature fields and predicted source-coordinate map. The aspect
head changes the sign of log width-over-height under an odd quarter turn.
These operations obey the specified rotation action within floating-point
tolerance.

The model still predicts a dense backward map. The experimental change is
parameter sharing throughout image reasoning and the output heads. Earlier
coordinate, derivative and token trials primarily changed geometry
representations; rotation augmentation alone leaves conventional network
weights unconstrained. The full-corpus comparison tests whether these weight
constraints improve native mapping accuracy.

A conventional C1 control uses the same spatial stages, objective, data draws
and quarter-turn augmentation. Its width is adjusted to approximately match
parameter count. Both models start from random weights with different tensor
shapes; they do not share initial image features or load an earlier mapper.

### Completed capacity test

Both arms trained for 2,500 steps on the same eight frozen training captures,
four per source, with batch size four and 257-pixel inputs. Prepared RGB and
draw-schedule hashes match. A post-prediction annotation alignment resolves the
four possible material-grid orientations for scoring.

| Measurement | Exact C4 | Conventional C1 control |
| --- | ---: | ---: |
| Parameters | 1,836,440 | 1,838,899 |
| Query median / p95, analysis640 px | 0.179 / 1.054 | 0.418 / 2.106 |
| Dense median / p95, analysis640 px | 0.171 / 1.036 | 0.387 / 1.836 |
| Recorded training time, RTX 3070 | 49.61 s | 17.32 s |
| Peak allocated CUDA memory | 290,400,256 bytes | 140,014,080 bytes |

These are training-fit measurements. They establish neither native scanner
accuracy nor generalization. The full experiment subsequently trained each arm
from scratch for 50,000 steps on all 2,111 training IDs and their 4,222 cached RGB
views, using 513-pixel inputs, a 33 × 33 map and identical balanced draws. Both
arms ran on the same RTX 3070 and each presented 200,000 compositions. All training
IDs were seen. The prescribed final checkpoints were evaluated on every native
development capture without development-set checkpoint selection.

Full-corpus training and inference share antialiased RGB resizing and explicit
pixel-center coordinates: a source position is encoded as `(x + 0.5) / width`
and decoded as `p * native_width - 0.5`, with the analogous vertical operation.
This convention avoids an additional resize-coordinate bias. It supplies no
extra image detail or geometric supervision. The completed capacity test keeps
its original coordinate convention in its saved report.

### Full-corpus native results

C4 reduced the pooled median by 0.192 pixels and p95 by 1.097 pixels relative to
C1. Both results remain far above the absolute accuracy target. The evaluator
assigns regions from annotations after inference. Each region's error calculation
includes all its scoring sites, including penalties for unsupported sites.
Fold regions have a normal turn of at least 10 degrees, and margins cover five
percent per page edge.

| Region or quantity | Exact C4, median / p95 | C1 control, median / p95 |
| --- | ---: | ---: |
| Fold mapping error, native source px | 14.889 / 33.425 | 16.488 / 37.335 |
| Margin mapping error, native source px | 12.522 / 25.743 | 13.188 / 30.236 |
| Relative aspect error | 0.03161 / 0.12689 | 0.05461 / 0.26602 |

| Resource measurement | Exact C4 | C1 control |
| --- | ---: | ---: |
| Training time, same RTX 3070 | 1740.54 s | 433.49 s |
| Peak allocated training CUDA memory | 3,929,178,112 bytes | 3,583,431,680 bytes |
| Peak training process RAM | 7,601,086,464 bytes | 7,589,601,280 bytes |
| Warm geometry time, median / p95 | 334.81 / 570.05 ms | 338.71 / 549.87 ms |

A [paired error audit](data/content-and-cyclic-v1/native-paired-comparison.json)
verified identical input pixels and scoring labels across all 252 capture-error
archives. Each arm contributed 2,698,542 dense scoring points. C4 improved
52.843% of point errors and worsened 47.157%. Capture medians improved on 64 of
126 photographs, and capture p95 errors improved on 79. This single-seed
comparison does not establish statistical significance or unseen-data
generalization. The resource measurements provide no mobile qualification.

## The same three native photographs

The fixed compositions match the earlier connection comparison. Links below
reuse its original-resolution PNGs without creating resized files. The two
earlier learned rows are historical comparisons; their full126 results also
miss the accuracy target. All three retrieval attempts were rejected, so that
row contains rejection reasons.

| Approach | Curled portrait: `08_00010_1` | Deep fold: `08_00018_1` | Landscape: `10_00041_1` |
| --- | --- | --- | --- |
| Raw input | <a href="examples/mapping-connection-native-v1/08_00010_1-input.png"><img src="examples/mapping-connection-native-v1/08_00010_1-input.png" width="220" alt="Curled portrait input"></a> | <a href="examples/mapping-connection-native-v1/08_00018_1-input.png"><img src="examples/mapping-connection-native-v1/08_00018_1-input.png" width="220" alt="Deep-fold input"></a> | <a href="examples/mapping-connection-native-v1/10_00041_1-input.png"><img src="examples/mapping-connection-native-v1/10_00041_1-input.png" width="220" alt="Landscape input"></a> |
| Training-content retrieval | Rejected: no template passed registration gates | Rejected: no template passed registration gates | Rejected: no template passed registration gates |
| Exact C4 | <a href="examples/content-cyclic-native-v1/cyclic-08_00010_1-scan.png"><img src="examples/content-cyclic-native-v1/cyclic-08_00010_1-scan.png" width="220" alt="C4 scan of curled portrait"></a> | <a href="examples/content-cyclic-native-v1/cyclic-08_00018_1-scan.png"><img src="examples/content-cyclic-native-v1/cyclic-08_00018_1-scan.png" width="220" alt="C4 scan of deep fold"></a> | <a href="examples/content-cyclic-native-v1/cyclic-10_00041_1-scan.png"><img src="examples/content-cyclic-native-v1/cyclic-10_00041_1-scan.png" width="220" alt="C4 scan of landscape"></a> |
| C1 control | <a href="examples/content-cyclic-native-v1/conventional-08_00010_1-scan.png"><img src="examples/content-cyclic-native-v1/conventional-08_00010_1-scan.png" width="220" alt="C1 scan of curled portrait"></a> | <a href="examples/content-cyclic-native-v1/conventional-08_00018_1-scan.png"><img src="examples/content-cyclic-native-v1/conventional-08_00018_1-scan.png" width="220" alt="C1 scan of deep fold"></a> | <a href="examples/content-cyclic-native-v1/conventional-10_00041_1-scan.png"><img src="examples/content-cyclic-native-v1/conventional-10_00041_1-scan.png" width="220" alt="C1 scan of landscape"></a> |
| Earlier mapping connection | <a href="examples/mapping-connection-native-v1/connection-08_00010_1-scan.png"><img src="examples/mapping-connection-native-v1/connection-08_00010_1-scan.png" width="220" alt="Earlier connection scan of curled portrait"></a> | <a href="examples/mapping-connection-native-v1/connection-08_00018_1-scan.png"><img src="examples/mapping-connection-native-v1/connection-08_00018_1-scan.png" width="220" alt="Earlier connection scan of deep fold"></a> | <a href="examples/mapping-connection-native-v1/connection-10_00041_1-scan.png"><img src="examples/mapping-connection-native-v1/connection-10_00041_1-scan.png" width="220" alt="Earlier connection scan of landscape"></a> |
| Earlier coordinate control | <a href="examples/mapping-connection-native-v1/coordinate_control-08_00010_1-scan.png"><img src="examples/mapping-connection-native-v1/coordinate_control-08_00010_1-scan.png" width="220" alt="Earlier coordinate-control scan of curled portrait"></a> | <a href="examples/mapping-connection-native-v1/coordinate_control-08_00018_1-scan.png"><img src="examples/mapping-connection-native-v1/coordinate_control-08_00018_1-scan.png" width="220" alt="Earlier coordinate-control scan of deep fold"></a> | <a href="examples/mapping-connection-native-v1/coordinate_control-10_00041_1-scan.png"><img src="examples/mapping-connection-native-v1/coordinate_control-10_00041_1-scan.png" width="220" alt="Earlier coordinate-control scan of landscape"></a> |

Both learned configurations retain bowed borders and text in the curled
portrait, kinks around the deep fold, and distorted columns in the landscape
page. The portrait text remains upside-down and the landscape text remains
sideways. Selecting a geometric corner does not resolve reading orientation.

The [new native gallery](examples/content-cyclic-native-v1/gallery.md) and its
[diagnostics](examples/content-cyclic-native-v1/diagnostics.md) expose actual
source-sampling locations, illumination fields, corrected scans and raw arrays.
The [earlier diagnostic gallery](examples/mapping-connection-native-v1/diagnostics.md)
preserves those outputs for the historical connection rows.

## Implementation validation

The complete CPU suite passed 2,776 tests, with 94 skips and 94 warnings. The
new-family CUDA suite passed 73 tests. All 16 new Python files passed the
formatter check, and source hashes were unchanged across validation. Tests cover
provenance failures, interrupted-run recovery, rotation constraints, pixel-center
scaling and source-pixel replay. These software checks do not establish scanner
accuracy. The [validation receipt](data/content-and-cyclic-v1/implementation-validation.json)
records the commands, results and source hashes.

## Primary-source context

[DocMatcher, WACV 2025](https://openaccess.thecvf.com/content/WACV2025/html/Hertlein_DocMatcher_Document_Image_Dewarping_via_Structural_and_Textual_Line_Matching_WACV_2025_paper.html)
uses an expected template at inference and matches structural and textual lines.
Its reported local-distortion and OCR improvements concern that setting. They
do not establish native-pixel accuracy for automatic training-library retrieval
from one photograph.

[Weiler and Cesa, General E(2)-Equivariant Steerable CNNs](https://arxiv.org/abs/1911.08251)
describe constraints on convolution kernels and feature representations that
produce equivariant networks. The C4 implementation uses the finite quarter-turn
subgroup on a square lattice. That theory supports the architectural constraint;
the document-scanning hypothesis requires its own paired native evaluation.
