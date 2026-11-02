# Single-object symmetry cue

Across 126 native development captures, an affine-normalized half-turn symmetry
score preferred the annotation-derived reference map in 48.3% of comparisons at a
maximum perturbation of 0.5 source pixels. At 2 pixels, that fraction was 53.7%.
These aggregate results do not support using this score as the main objective
for the requested scanner accuracy.

## What the cue measures

Adaptive RGB thresholding produces connected ink components. The detector
retains up to 64 approximately centrally symmetric contours per photograph and
samples up to 160 source points on each contour. It ranks candidates by their
source-image radius and symmetry score. Selection uses ordinary RGB, with no
learned weights or geometry annotations, and stays fixed throughout the
candidate-map comparisons.

For each contour, the score subtracts its centroid and whitens the coordinates
using their covariance matrix. It then measures the RMS nearest-contour distance
after a half turn about the centroid. This normalization makes the score
invariant to invertible affine transformations. It also leaves the global
affine placement and paper aspect ratio undetermined.

This hypothesis tests a symmetry relation within each object. It needs neither
an image-space straight segment nor a match between repeated characters. It
assumes no known font, circular outline or camera calibration. The
continuous-symmetry concept is described by
[Zabrodsky, Peleg and Avnir (1992)](https://cris.huji.ac.il/en/publications/continuous-symmetry-measures/);
the covariance-normalized score here is a separate implementation.

## Full native cue screen

The screen selected 7,922 objects across the 126 photographs. Each capture
contributed six signed interior perturbations at each of four amplitudes.
Perturbations kept the page boundary fixed. All 756 comparisons at each amplitude
retained supported objects, and no RGB frontend failed.

| Maximum displacement in source pixels | Supported comparisons | Reference preferred |
| --- | ---: | ---: |
| 0.5 | 756 | 48.3% |
| 2 | 756 | 53.7% |
| 8 | 756 | 60.1% |
| 32 | 756 | 75.0% |

Geometry annotations define the reference and perturbed maps only after RGB
feature selection. This is an annotation-assisted objective-sensitivity
diagnostic. It does not recover a page mapping from RGB, estimate aspect ratio
or demonstrate scanner accuracy. The six perturbations within each photograph
are correlated; the 756 comparisons are not independent photographs.

Preference for the reference increases at larger displacements, while the
fine-scale comparisons remain close to one half. Covariance normalization
deliberately removes the local affine signal. Any remaining geometric signal
must come from changes in shape within an individual selected object. This
screen does not establish that all symmetry-based methods lack useful geometric
information.

## The same three photographs

The table below links the original native-resolution PNGs. Red contours mark
the objects actually selected from RGB; they are candidate observations without
calibrated geometric confidence. The coordinate JSON files preserve the sampled
source locations.

The deep-fold example contains selected text fragments, diagram boxes and
picture outlines. Some selected contours follow the fold's intensity edge.
Blank margins provide few object observations. These visible selections should
not be read as a dense geometry measurement.

| Stage | Curled page | Deep fold | Landscape page |
| --- | --- | --- | --- |
| Input | <a href="examples/connection-symmetry-v1/08_00010_1-input.png"><img src="examples/connection-symmetry-v1/08_00010_1-input.png" width="220" alt="08_00010_1: input"></a> | <a href="examples/connection-symmetry-v1/08_00018_1-input.png"><img src="examples/connection-symmetry-v1/08_00018_1-input.png" width="220" alt="08_00018_1: input"></a> | <a href="examples/connection-symmetry-v1/10_00041_1-input.png"><img src="examples/connection-symmetry-v1/10_00041_1-input.png" width="220" alt="10_00041_1: input"></a> |
| RGB-selected object contours | <a href="examples/connection-symmetry-v1/08_00010_1-selected-objects.png"><img src="examples/connection-symmetry-v1/08_00010_1-selected-objects.png" width="220" alt="08_00010_1: rgb-selected object contours"></a> | <a href="examples/connection-symmetry-v1/08_00018_1-selected-objects.png"><img src="examples/connection-symmetry-v1/08_00018_1-selected-objects.png" width="220" alt="08_00018_1: rgb-selected object contours"></a> | <a href="examples/connection-symmetry-v1/10_00041_1-selected-objects.png"><img src="examples/connection-symmetry-v1/10_00041_1-selected-objects.png" width="220" alt="10_00041_1: rgb-selected object contours"></a> |
| Sampled contour coordinates | [08_00010_1](examples/connection-symmetry-v1/08_00010_1-objects.json) | [08_00018_1](examples/connection-symmetry-v1/08_00018_1-objects.json) | [10_00041_1](examples/connection-symmetry-v1/10_00041_1-objects.json) |

## Reproduce the diagnostic

Run `python -m oneshotscan.evaluation.object_symmetry_screen --help` with
`PYTHONPATH=src` for the required manifest, native RGB root and new output path.
The fixed development protocol uses the expanded Doc3D/UVDoc manifest with 126
UVDoc validation captures. The implementation and tests are under
`src/oneshotscan/geometry/object_symmetry.py`,
`src/oneshotscan/evaluation/object_symmetry_screen.py` and their corresponding
test files. The adjacent [results JSON](symmetry-cue-results.json) records the
report hash and scope.

The development captures have been used repeatedly for experiment selection.
Their results cannot establish unseen-data generalization.
