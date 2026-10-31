# RGB-inferred 3D sheet and camera

The scanner estimates a 3D material grid and a 3×4 central camera from an ordinary,
unmarked RGB photograph. It projects that grid to obtain source sampling coordinates.
The predicted surface supplies the page boundary and aspect ratio. The model starts
from random weights and uses no earlier geometry model.

The completed full-corpus trial returned 126 scans, with 7.051 pixels median mapping
error and 22.755 pixels p95 in original source-photo coordinates. These measurements
include unsupported-point penalties. The requirement remains below 1 pixel median
error and below 2 pixels p95 across all 126 development captures.

## Geometry and inference

A six-stage convolutional encoder maps the photograph to a global latent vector. A
material-space decoder predicts an 89×61 grid of 3D points. Separate heads predict the
camera and the initial material height. The surface is centered and its mean material
width is normalized to one; these conventions remove translation and scale choices
from the training targets.

Every sampling coordinate comes from projecting a predicted 3D point through the
predicted camera. There is no separately learned 2D mapping head or subsequent boundary
fit. Mean 3D arc lengths along the two grid directions determine the aspect ratio.
These finite-grid lengths approximate the surface lengths between material points.

Inference accepts only the RGB photograph. It requires no camera calibration,
annotation, marker or supplied paper dimensions. The complete predicted material
domain includes all four grid edges. Incorrect predictions can still omit page
content, so retaining that domain does not establish correct coverage.

The renderer uses bilinear sampling of the original photograph and a classical
bright-pixel illumination envelope in encoded RGB. Invalid sampling cells stay
invalid. Saved examples contain the inferred 3D sheet, camera, camera depth, complete
mapping, actual sampling locations, raw illumination field and corrected scan.

## Completed controls

| Control | Scope and coordinate frame | Median (px) | p95 (px) |
| --- | --- | --- | --- |
| Camera fitted to annotated 3D and 2D grids | All 126 native development captures | 0.0000178 | 0.0000509 |
| RGB model fitted to eight training captures | Prepared 640×640 source frame | 0.1283 | 0.3095 |

The first control uses geometry annotations to fit the camera. It measures whether
this projection family can represent the supplied labels; it does not measure
RGB-only inference. All 126 captures contributed to its error distribution.

The second control uses four Doc3D and four UVDoc training captures. It fits fixed
compositions for 2,500 optimizer updates, with all eight captures in each update.
Its maximum mapping error was 5.2272 pixels in the prepared frame. The model used
384×384 RGB inputs. This result establishes fitting capacity on those eight training
images. It provides no development-set or native-resolution accuracy measurement.

Both controls and their source/report hashes are recorded in
[camera-sheet-results.json](camera-sheet-results.json). Monocular surface and camera
estimates can trade off against each other. Supervised 3D targets and a local metric
loss constrain this model, but the controls do not establish physical identification
of the inferred surface or camera.

## Full-corpus trial

The independent trial uses the verified expanded corpus: 1,337 Doc3D and 774 UVDoc
training captures. Its 640×640 RGB inputs are composed from those captures, with
balanced sampling between datasets. It trains for 25,000 optimizer updates, using two
microbatches of two images per update. The loss includes reprojection, the largest
reprojection errors, perimeter errors, canonical 3D points, local surface metric,
aspect ratio and a camera-depth barrier.

Training uses a frozen source snapshot, atomic checkpoints and saved optimizer and
random-generator state. All 2,111 training IDs were seen during 100,000 compositions.
The 35,091,167-parameter model completed 25,000 optimizer updates. Training took
4,611.4 seconds on an RTX 3070, with 1,162,370,560 bytes of peak allocated GPU memory
and 17,566,818,304 bytes of peak process RAM.

The final checkpoint completed the fixed 126-capture native evaluation. All scans
replayed exactly from the original source pixels. The development split has been
used repeatedly for selection, so its scores cannot establish unseen-document
generalization. Scanner defaults and selected checkpoints are unchanged.

Implementation: `geometry/camera_sheet.py`, `geometry/camera_sheet_model.py`,
`evaluation/camera_sheet_training.py` and `pipeline/camera_sheet_scanner.py`, under
`src/oneshotscan`.


## Native failures and validation

The same three examples appear in the [architecture comparison](architecture-comparison.md).
The curled portrait has 24.949 pixels median error and 66.325 pixels p95. Its text
remains bowed, and green background slivers appear along the page edges. The deep
fold has 14.151 pixels median error and 30.141 pixels p95, with visibly kinked text.
The landscape example has 3.134 pixels median error and 7.361 pixels p95; its text
baselines remain bent. The portrait scans remain upside down and the landscape
text remains sideways. These outputs fail the geometry and orientation requirements.

Each gallery cell links the actual sampling points, source-sampling density,
rectified scan, illumination field and corrected scan. The referenced geometry
archives retain the inferred surface, camera and raw illumination arrays.

Implementation validation passed 1,996 CPU/export tests with 69 skips in the
working tree and 1,990 tests with 75 skips in a clean checkout containing this
new family. Both runs emitted 81 warnings. The focused CUDA suite passed 42 tests.
Source hashes were unchanged during validation. The receipt and completed native
report hashes are recorded in [camera-sheet-results.json](camera-sheet-results.json).
These tests check implementation behavior and do not establish scanner accuracy.
