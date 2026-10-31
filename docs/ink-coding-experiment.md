# Ink-coding rectification trial

The weight-free ink-coding scanner completed the fixed 126-capture native
protocol with 11.230 pixels median mapping error and 56.756 pixels p95. Its
boundary-only control measured 10.144 and 51.707 pixels. Both returned 126
scans. Unsupported points retained their source-diagonal penalties, reaching
2,202.907 pixels. Both configurations fail the requirement of less than 1
pixel median error and less than 2 pixels p95 in original source coordinates.

| Configuration | Scans / 126 | Native median (px) | Native p95 (px) | 320-equivalent median (px) | 320-equivalent p95 (px) |
| --- | --- | --- | --- | --- | --- |
| Ink-coding optimization | 126 | 11.230 | 56.756 | 2.660 | 12.468 |
| Boundary-only control | 126 | 10.144 | 51.707 | 2.432 | 11.190 |

The development captures have been used repeatedly to compare methods. These
measurements do not establish performance on unseen documents.

## Image evidence and geometry

Inference accepts one ordinary, unmarked RGB photograph. RGB contrast supplies
the page outline and a 65×49 source-coordinate mesh. The ratio of detected side
arc lengths supplies the aspect estimate; perspective foreshortening remains
unresolved. No learned weights, font library, camera calibration or paper
measurements enter inference.

The method estimates a bright background envelope with grayscale morphological
closing and blur. Dividing the grayscale image by that envelope gives an ink
contrast field. The candidate map samples this field into a 384×288 analysis
image. A fixed threshold converts it to binary values. The objective adds the
compressed lengths of its packed rows and columns, using zlib compression.
Shorter coding length is the proposed image-quality signal.

The optimizer moves the interior of a 5×5 displacement grid, giving 18 scalar
parameters. All four detected sides remain fixed. Powell optimization uses at
most 160 objective evaluations, including the initial map. Displacements are
bounded to 4% of the source-image dimensions. A penalty discourages changes in
mean sampled ink greater than 5%. The matched control uses one evaluation and
keeps the initial map.

Cell checks prevent new orientation changes relative to the initial mesh.
They do not repair foldovers already present in that mesh. The renderer retains
unsupported regions when it samples the original photograph. A classical
bright-pixel envelope supplies illumination correction in encoded RGB. No
replacement document content is generated. Keeping the detected perimeter
fixed cannot guarantee that an incorrect outline includes every true page edge.

## What the objective changed

The final coding objective decreased on 124 captures. Only 30 captures had a
lower mapping-error median than the boundary control. Both pooled native error
quantiles worsened. Lower coding cost therefore failed as a geometry-selection
criterion in this configuration.

The curled portrait has 31.386 pixels median error, compared with 26.320 pixels
for the control. Its text remains upside down and visibly curved. The landscape
example improves from 7.689 to 6.840 pixels at the median, while its p95 worsens
from 14.605 to 16.382 pixels. Its text remains sideways.

The deep-fold example has 74.675 pixels median error and a p95 equal to the
2,202.907-pixel penalty. Its scan contains large white holes and severely bent
text. The predicted mesh has 860 invalid cells and 996 overlapping cell pairs;
72.01% of rendered pixels have valid source support. The lower coding objective
leaves this initial geometric failure unresolved.

The numerical protocol chooses an image-top-left cyclic corner from the
annotations for scoring. It does not independently measure whether text is
upright. The visible orientation failures remain part of the scanner result.

## Native examples

Every image link opens the stored image at its original dimensions. Examples
are columns, configurations are rows, and the first row contains the common
input photographs.

| Configuration | Curled portrait: `08_00010_1` | Deep fold: `08_00018_1` | Landscape: `10_00041_1` |
| --- | --- | --- | --- |
| Input photograph | [Input](examples/ink-coding-v1/input-08_00010_1.png) | [Input](examples/ink-coding-v1/input-08_00018_1.png) | [Input](examples/ink-coding-v1/input-10_00041_1.png) |
| Ink-coding optimization | [Scan](examples/ink-coding-v1/ink_coding-08_00010_1-scan.png) · [Actual sampling](examples/ink-coding-v1/ink_coding-08_00010_1-sampled-points.png) · [Density](examples/ink-coding-v1/ink_coding-08_00010_1-source-sampling-density.png) · [Illumination](examples/ink-coding-v1/ink_coding-08_00010_1-illumination.png) · [Corrected](examples/ink-coding-v1/ink_coding-08_00010_1-corrected.png) | [Scan](examples/ink-coding-v1/ink_coding-08_00018_1-scan.png) · [Actual sampling](examples/ink-coding-v1/ink_coding-08_00018_1-sampled-points.png) · [Density](examples/ink-coding-v1/ink_coding-08_00018_1-source-sampling-density.png) · [Illumination](examples/ink-coding-v1/ink_coding-08_00018_1-illumination.png) · [Corrected](examples/ink-coding-v1/ink_coding-08_00018_1-corrected.png) | [Scan](examples/ink-coding-v1/ink_coding-10_00041_1-scan.png) · [Actual sampling](examples/ink-coding-v1/ink_coding-10_00041_1-sampled-points.png) · [Density](examples/ink-coding-v1/ink_coding-10_00041_1-source-sampling-density.png) · [Illumination](examples/ink-coding-v1/ink_coding-10_00041_1-illumination.png) · [Corrected](examples/ink-coding-v1/ink_coding-10_00041_1-corrected.png) |
| Boundary-only control | [Scan](examples/ink-coding-v1/boundary_control-08_00010_1-scan.png) · [Actual sampling](examples/ink-coding-v1/boundary_control-08_00010_1-sampled-points.png) · [Density](examples/ink-coding-v1/boundary_control-08_00010_1-source-sampling-density.png) · [Illumination](examples/ink-coding-v1/boundary_control-08_00010_1-illumination.png) · [Corrected](examples/ink-coding-v1/boundary_control-08_00010_1-corrected.png) | [Scan](examples/ink-coding-v1/boundary_control-08_00018_1-scan.png) · [Actual sampling](examples/ink-coding-v1/boundary_control-08_00018_1-sampled-points.png) · [Density](examples/ink-coding-v1/boundary_control-08_00018_1-source-sampling-density.png) · [Illumination](examples/ink-coding-v1/boundary_control-08_00018_1-illumination.png) · [Corrected](examples/ink-coding-v1/boundary_control-08_00018_1-corrected.png) | [Scan](examples/ink-coding-v1/boundary_control-10_00041_1-scan.png) · [Actual sampling](examples/ink-coding-v1/boundary_control-10_00041_1-sampled-points.png) · [Density](examples/ink-coding-v1/boundary_control-10_00041_1-source-sampling-density.png) · [Illumination](examples/ink-coding-v1/boundary_control-10_00041_1-illumination.png) · [Corrected](examples/ink-coding-v1/boundary_control-10_00041_1-corrected.png) |

Red markers show recorded backward-map addresses at the stored output stride.
The density image counts rounded valid sampling addresses in the source photo;
it uses log scaling. Green markers and the generic constraint-cue density show
sparsely sampled mesh nodes. They do not show every location used by the coding
objective. The [gallery metadata](examples/ink-coding-v1/gallery.json) records
image dimensions, source paths, byte hashes and RGB-pixel hashes. It also
references the raw floating-point illumination arrays in each geometry archive.

## Resources and reproducibility

The recorded CPU geometry stage took 935 milliseconds at the median and 970
milliseconds at p95. That timer covers outline detection and optimization;
rendering and illumination follow it. Peak evaluator RAM was 3,574,902,784 bytes,
including dataset composition and scoring. These are workstation measurements.
No mobile latency was measured.

Implementation files are `src/oneshotscan/geometry/ink_coding.py` and
`src/oneshotscan/pipeline/coding_scanner.py`. The focused tests check coding
cost, the fixed perimeter, all four cell-corner determinants, evaluation budgets,
source-pixel replay and inference without an ML runtime. A clean checkout with
only this new family passed 2,024 CPU/export tests, with 75 skips and 81 warnings.
The skips include unrelated CUDA and optional-dataset checks. Validation also
verified 45 image files and 305 local documentation links. Source hashes were
unchanged during the checks.

[Results and evidence hashes](ink-coding-results.json) reference both complete
native reports and the standalone validation receipt. The exported gallery
contains 45 PNG files copied byte-for-byte, without resizing or new inference.
Scanner defaults and selected learned checkpoints remain unchanged.
