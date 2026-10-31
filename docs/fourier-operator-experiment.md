# RGB Fourier-operator geometry

This experiment predicts the page's complete source-coordinate grid and aspect
ratio from an ordinary RGB photograph. It has no dependency on an earlier learned
mapper or boundary detector. The output passes to the shared source-pixel renderer
and classical illumination correction.

## Model

The model packs each 8 × 8 RGB patch into a feature vector without averaging its
pixels. A linear layer combines these values with image-position coordinates.
Six blocks mix features across the image using learned Fourier-domain kernels
and pointwise channel layers. Each block retains 20 frequency modes in each
spatial direction. The default input is 640 × 640 pixels, with 64 feature channels
and eight cells of padding along the bottom and right edges.

The layer construction follows the Fourier Neural Operator described by
[Li et al.](https://arxiv.org/abs/2010.08895). That paper studies partial
differential equations. Its reported accuracy does not establish accuracy for
this document-scanning task.

Separable linear interpolation maps the features to an 89 × 61 page grid. A
coordinate head predicts offsets from a fixed rectangular grid. A second head
uses the spatial mean of the features to predict the logarithm of page width
divided by height. The fixed rectangle supplies initialization; it contains no
capture-specific geometry.

This is a different feature-mixing architecture from the earlier convolutional
and attention models. It shares their complete-grid output and supervised
coordinate targets. It therefore tests the feature representation while leaving
those parts of the problem formulation in place.

## Training and coordinates

Training uses the expanded Doc3D/UVDoc manifest with 1,337 Doc3D training captures,
774 UVDoc training captures and 126 UVDoc development captures. The shared loader
checks split separation and file hashes. Conservative Doc3D geometry-group IDs
are recorded separately from capture counts; captures do not establish the same
number of independent physical paper shapes.

The capacity control selects four training captures from each source and freezes
one RGB composition per capture. The full-corpus trial samples both sources with
equal probability and creates new training compositions. Geometry annotations
supply training targets and post-inference scores. Scanner inference receives
only the RGB photograph.

Training targets use the same cyclic corner convention as the evaluator: the
corner with the smallest image x + y becomes the grid origin. This convention
does not infer the reading direction of text. The target aspect ratio comes from
material-space arc lengths. Source coordinates are encoded as
`(xy + 0.5) / [width, height]`; the scanner applies the inverse transformation
using the native photograph's dimensions.

The loss combines mean coordinate distance, the largest 10% of coordinate
distances, error along all four page edges and absolute log-aspect error.
Coordinate distances use pixels in the prepared 640 × 640 frame. Training logs
in that frame require separate native-photo evaluation before comparison with
the scanner target of median below 1 pixel and p95 below 2 pixels.

## Training-capacity control

After 2,500 steps on eight fixed training compositions, the model reached
0.1100 pixels median and 0.2283 pixels p95 in the prepared 640 × 640 frame.
The largest error was 1.4602 pixels. The control used four Doc3D and four UVDoc
captures, spanning two conservative Doc3D geometry groups and four UVDoc groups.
These are training-set measurements; the native development target remains
unmeasured for this model.

The model has 39,472,195 real scalar parameters. The run took 305.70 seconds
including data loading and checkpoint writes, with peak CUDA allocation of
1,564,749,312 bytes and peak process RSS of 16,943,480,832 bytes. The loader reads
the full training corpus before selecting eight captures, so that RSS is not an
inference-memory measurement. Exact report hashes, selected capture IDs and
validation references are recorded in
[`fourier-operator-results.json`](fourier-operator-results.json).

## Reproduction

From the repository root, use the training environment with the expanded
manifest:

```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m oneshotscan.geometry.fourier_training train \
  --manifest /proj/ciptmp/at69yvos/oneshotscan-training/manifest-expanded640-v4.json \
  --output /path/to/a/fresh/trial \
  --steps 25000 --batch-size 4 --device cuda --seed 6211
```

For the fixed-composition capacity control, add `--fixed-eight` and use
`--steps 2500`. The output directory must be new. `--segment-steps` bounds an
optimizer segment; `--resume` explicitly restores a saved run. Resume checks the
configuration, manifest, selected captures, implementation hashes, runtime
versions and target step count. It restores optimizer state and the random-number
generators used for model operations, sampling and composition.

Completed training writes `geometry.pt`, `checkpoint.pt` and `summary.json`.
Native evaluation accepts the model checkpoint through
`python -m oneshotscan.geometry.fourier_training evaluate`. The evaluator retains
all 126 development captures, including rejections and unsupported samples, and
checks exact resampling from the original RGB pixels.

## Implementation checks

The focused suite passed 33 tests on CPU and CUDA. It checks the Fourier layers
against an independent NumPy calculation, endpoint interpolation, RGB-dependent
predictions, finite gradients, checkpoint loading and traced-model replay. Actual
training tests compare uninterrupted runs with saved-and-resumed runs, requiring
bit-exact model parameters on both devices. Scanner tests check native
pixel-center decoding and exact replay of the source image and validity mask.

The full CPU/export regression run passed 2,118 tests, skipped 75 and failed
three tests in the parked forest family. The failing forest files are unchanged
from the committed baseline. Their fixtures omit the current cache-coordinate
convention and expect an earlier exception message. The run's source hashes and
logs are retained in
`oneshotscan-fourier-regression-v1/receipt.json` beneath the shared experiment
root. This is a failed full-suite run; the focused Fourier suite passed.

These checks establish implementation behavior. Development capture accuracy
requires the separate native evaluation, and deployment qualification remains
outstanding.
