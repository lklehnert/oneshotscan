# Whole-deformation atlas experiment

A library of complete training deformations missed the native mapping target even
with annotation-assisted alignment and selection. Choosing each capture's shape
by its p95 error produced 4.880 pixels median error and 14.756 pixels p95 across
all 126 development captures. An RGB retriever has not been trained for this
representation.

This experiment measures geometry representation only. It uses annotated page
corners and the error against annotated coordinates to select a shape. Those
inputs are unavailable to the scanner. It produces no scan or illumination
correction and cannot qualify the ordinary-photo accuracy requirement.

## Representation and selection

The library contains all 2,111 training captures: 1,337 Doc3D and 774 UVDoc.
These are the expanded, provenance-checked training data with the existing
predominantly black-background Doc3D filter and split checks. Four material-grid
orientations give 8,444 exemplars; rotations do not add new captured shapes.

Each training coordinate field is sampled on the 177 × 121 material lattice.
A homography maps its four corners to a unit square, leaving the deformation
between the corners. For each development capture, another homography maps that
square to the annotated native-photo corners. The experiment compares every
complete exemplar in that frame. Each selection uses one whole exemplar for the
capture; it cannot choose a different exemplar at each point.

Two selection rules are evaluated separately: minimum per-capture p95 and minimum
per-capture median. A corner-only homography supplies the planar reference.
Native errors and 320-equivalent errors are pooled from the retained per-point
arrays. Source-outside points and projective poles receive source-diagonal
penalties. Cell overlap, cell orientation and boundary-tap support are unchecked.

The native coordinate frames come from the frozen composition transforms in an
existing 126-capture report. Its predicted geometry is unused. Training and
scoring read hash-checked coordinate annotations without decoding the cached
training RGB. The repeatedly used development split cannot establish unseen-data
generalization.

## Results

| Annotation-assisted method | Native median (px) | Native p95 (px) | 320-equivalent median (px) | 320-equivalent p95 (px) |
| --- | --- | --- | --- | --- |
| Corner-only homography | 8.614 | 38.174 | 1.888 | 8.477 |
| Whole exemplar selected by per-capture median | 4.162 | 17.013 | 0.934 | 3.873 |
| Whole exemplar selected by per-capture p95 | 4.880 | 14.756 | 1.082 | 3.517 |

The p95-selected results on the common cases are:

| Capture | Native median (px) | Native p95 (px) |
| --- | --- | --- |
| `08_00010_1`, curled portrait | 12.882 | 20.292 |
| `08_00018_1`, deep fold | 12.789 | 25.505 |
| `10_00041_1`, landscape | 3.127 | 6.857 |

The p95 rule selected UVDoc shapes for 108 captures and Doc3D shapes for 18.
It used 106 distinct training captures. The curled-page and deep-fold selections
also had relative aspect errors of 8.09% and 21.34%, respectively. Selecting a
shape by coordinate error does not ensure accurate proportions.

These results reject the tested corner-aligned, single-exemplar construction as
a route to the requested accuracy. They do not give a mathematical lower bound
for other pose fits, combinations of shapes or local deformation models.

## Implementation and validation

The implementation is in `src/oneshotscan/geometry/exemplar_atlas.py` and
`src/oneshotscan/evaluation/exemplar_atlas.py`. The geometry library is stored as
float32 coordinates; projective transforms and scoring use float64. Selected GPU
hypotheses are checked independently with NumPy float64 calculations.

The component suite passed 41 tests on CPU, with one CUDA-only skip, and all
42 tests on an RTX 3070. Controls cover whole-exemplar selection, native pixel
units, all four page endpoints, all four photograph rotations, half-pixel image
resizing, source penalties, file hashes, split exclusion and CPU/CUDA agreement.
The earlier full-repository validation receipt predates these files.

The complete diagnostic took 326.26 seconds on an RTX 3070. Peak allocated CUDA
memory was 117,019,648 bytes and peak process RAM was 3,000,328,192 bytes. These
are measurements of the annotation-assisted experiment, not phone inference.

The [result record](exemplar-atlas-results.json) identifies the canonical report,
source hashes, training library and retained error arrays. Existing outputs are
never overwritten. With the permitted data and referenced native-frame report
available, a new run uses:

```bash
PYTHONPATH=src python -m oneshotscan.evaluation.exemplar_atlas \
  --manifest "$TRAINING_ROOT/manifest-expanded640-v4.json" \
  --frame-report "$TRAINING_ROOT/experiments/oneshotscan-native-flowmatching640-eval-v1/report.json" \
  --output "$TRAINING_ROOT/experiments/atlas-new-run" \
  --device cuda
```

Set `TRAINING_ROOT` to the shared training-data directory and choose an unused
output directory. The recorded manifest and native-frame report hashes are
required by this fixed-protocol driver.

## Research context

[Aubry et al., Seeing 3D Chairs](https://www.di.ens.fr/willow/research/seeing3Dchairs/)
uses exemplar-based 2D-to-3D alignment for object categories. It motivates testing
complete shape exemplars; this experiment uses no chair data, models or code.
[DocMatcher](https://felixhertlein.github.io/doc-matcher/) uses knowledge of the
expected document structure at inference. The proposed atlas stores training
page deformations and requires no known template of the photographed content.
Neither source establishes the accuracy of this document-specific construction.
