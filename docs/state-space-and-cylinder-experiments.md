# State-space and physical-surface experiments

Full native evaluations are complete for the independent selective state-space model and the
weight-free physical-surface scanner. The state-space model achieved 7.014 pixels median mapping
error and 21.764 pixels p95. The physical-surface scanner achieved 6.914 pixels median and
49.093 pixels p95. Both missed the accuracy target.

The requirement remains a median mapping error below 1 pixel and a p95 below 2 pixels in
original source-photo coordinates across all 126 captures. Rejections and unsupported points
keep their penalties. Repeated use of this development split for model selection limits claims
about unseen documents.

## Full native results

All three configurations returned scans for all 126 captures. Unsupported mapping points retain
source-diagonal penalties. Source-pixel resampling replayed exactly for every capture.

| Configuration | Accepted / 126 | Source median (px) | Source p95 (px) |
| --- | --- | --- | --- |
| Independent state-space model | 126 | 7.014 | 21.764 |
| Physical surface with scored content chains | 126 | 6.914 | 49.093 |
| Physical surface, boundary-only control | 126 | 7.234 | 46.231 |

Content chains reduced the physical model's median error and increased its p95. The matched
control provides no evidence that the current chain objective improves both target quantiles.
The state-space scanner renders its predicted grid directly. It has no boundary-fitting stage
that could make its output converge to an older mapper's solution.

The [complete comparison](architecture-comparison.md#visual-comparison-on-the-same-three-captures)
shows the same curled portrait, deep-fold and landscape photographs for each configuration.
Both new methods retain visibly curved text in the curled-page case. The state-space model's
deep-fold scan retains bent paragraph baselines. The physical model stretches the deep-fold
page and leaves white unsupported regions. Its deep-fold output has 98.745% valid resampled
pixels; its bilinear grid has zero invalid cells and zero overlapping cell pairs. The source
mask also limits sampling, so grid validity alone does not establish complete content coverage.

Exact measurements, report hashes, training resources and per-case diagnostics are recorded in
[state-space-and-cylinder-results.json](state-space-and-cylinder-results.json). The exported
[gallery metadata](examples/architecture-comparison-v16/gallery.json) records unchanged image
hashes and links to the saved geometry arrays. Each new row includes the rectified scan,
illumination-corrected scan, raw illumination display, actual sampling overlay and sampling
density. Green overlay points show observations used by the fit; they are absent from the
state-space model, which predicts geometry directly from RGB.

## Selective state-space mapper

`src/oneshotscan/geometry/selective_scan.py` defines a 12,068,867-parameter model with 12 state
blocks and 256 feature channels. A stride-eight projection produces an 80 × 80 feature grid from
a 640 × 640 RGB image. Each block propagates an input-dependent diagonal state along four
complete raster sequences: row order, column order and their reversals. Recursive affine
composition computes the recurrence. Although the computation connects the full sequence, the
learned decay determines how much information survives over long distances.

The decoder predicts all 89 × 61 source-coordinate nodes and the page's width-to-height ratio.
Training starts from scratch. The model has no frozen coarse mapper, coordinate-query network or
deformation dictionary.

The expanded training manifest contains 2,111 captures: 1,337 Doc3D and 774 UVDoc. The run
completed 25,000 optimizer steps and 100,000 page compositions, with two images per microbatch
and two accumulated microbatches per update. Source selection is balanced between the datasets. The objective includes every geometry
node, the worst 10% of node errors within each capture, all four edges, supervised first
differences and log aspect ratio. Geometry annotations construct training targets and score
completed predictions.

At inference, RGB is the only input. The scanner converts the complete predicted grid into
native source coordinates and infers orientation from its predicted corners. Classical bilinear
resampling reads the original photo pixels. The shared illumination stage estimates a
bright-pixel envelope in encoded RGB; physical albedo remains unidentified.

An RTX 2080 resource preflight used two random 640 × 640 RGB tensors per batch and discarded its
weights. Its second and third forward/backward/optimizer steps took 0.832 and 0.841 seconds. The
focused CPU/CUDA suite passed 23 tests, including recurrence equivalence, gradient checks,
strict deterministic CUDA backward and original-pixel replay. These checks measure
implementation behavior and resource feasibility.

Training took 45,205.7 seconds on the RTX 2080 and allocated a peak of 1,569,208,832 CUDA
bytes. Native evaluation took 1.253 seconds median per scan, including geometry rendering.
A separate recovery check passed 26 focused CPU/CUDA tests. Restoring the checkpoint reproduced
the next batch, loss, parameters and AdamW moments bit-for-bit on both devices.

## Weight-free generalized cylinder

`src/oneshotscan/geometry/cylinder_surface.py` represents paper as a cross-section extruded
along one direction. Nine tangent-angle knots define the cross-section. Exact integration of
each linear-angle segment gives a unit-arc-length horizontal coordinate. The optimizer fits
sheet height, camera pose and focal length from image evidence. Unit width fixes an arbitrary
scale; inference receives no real paper dimensions or camera calibration.

The scanner detects a contrast contour and retains its four curved sides. A provisional
perspective view supports connected-component extraction. Character components form local chains
that may curve in the photograph. Their scores depend on component count, extent, spacing
regularity and size consistency. The score does not require an image-space chain to be straight.
After intersecting camera rays with the surface, the optimizer penalizes variation in each
chain's corresponding paper coordinate.

The fit tests both bending directions and three focal-length initializations. A robust loss
limits the influence of outlying observations. The complete material domain is retained. A
matched boundary-only control disables character-chain constraints while keeping the same
surface family, candidate budget and rendering protocol.

The model assumes bending along one direction. Irregular creases can violate that assumption.
Character chains may join unrelated components, and contrast segmentation can select the wrong
object. Camera parameters serve as latent fitting variables and lack physical-calibration
validation.

The 12 focused physical-surface tests cover arc-length derivatives, forward/inverse camera
consistency, curved-chain association, source-pixel replay and inference with ML-runtime imports
blocked.

## Regression evidence

The full working-tree CPU/export suite passed 1,954 tests, with 66 skips. A clean archive
containing the committed baseline and the 15 new-method/shared-interface files passed 1,368
tests, with 52 skips. The focused CUDA suite for those files passed 45 tests. Optional data and
CUDA availability account for the clean CPU suite's skips. Source and test hashes were unchanged
during validation.

## Reproduction

Set `MANIFEST` to the expanded Doc3D/UVDoc RGB manifest and `TRAINING_OUTPUT` to a new
experiment directory. Training requires a compatible CUDA PyTorch installation.

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=src python -m \
  oneshotscan.evaluation.state_space_training \
  --manifest "$MANIFEST" --output "$TRAINING_OUTPUT" \
  --steps 25000 --image-edge 640 --batch-size 2 --accumulation 2 \
  --width 256 --depth 12 --seed 6143 --device cuda
```

The trainer writes atomic `last.pt` checkpoints every 250 optimizer steps. Resume requires the
same configuration, manifest and source hashes. Inspect an interrupted run before resuming it.

For native evaluation, set `NATIVE_RGB_ROOT` to the native UVDoc RGB directory and
`EVALUATION_OUTPUT` to a new directory.

```sh
PYTHONPATH=src python -m oneshotscan.evaluation.rgb_scanner \
  --method state-space --checkpoint "$TRAINING_OUTPUT/last.pt" \
  --device cuda --manifest "$MANIFEST" \
  --native-rgb-root "$NATIVE_RGB_ROOT" --output "$EVALUATION_OUTPUT"
```

For weight-free inference, use `--method cylinder` and omit the checkpoint. Use `--method
cylinder-boundary` for the matched control. The evaluator requires all 126 fixed captures and
saves `08_00010_1`, `08_00018_1` and `10_00041_1`. Saved arrays retain actual sampling
coordinates, constraint locations and the raw illumination field. Green overlay points show
geometric observations. Red points show a stored stride of the actual backward map. Density
images show sampled locations and carry no learned-attention claim.

## Research context

The state recurrence is informed by [VMamba](https://arxiv.org/html/2401.10166v3). This
implementation uses a single diagonal state per feature channel and makes no reproduction claim.
The [DocMamba chapter record](https://link.springer.com/chapter/10.1007/978-981-96-2054-8_23)
describes a related use of selective state-space modeling for dewarping. Only its abstract was
available for this study.

Classical camera-and-surface fitting from text and line observations is described by [Kil et
al.](https://snu.elsevierpure.com/en/publications/robust-document-image-dewarping-method-using-text-lines-and-line-/).
The [doc-dewarping implementation](https://github.com/PINTO0309/doc-dewarping) documents a
generalized-cylinder method and its limitations. The present implementation was written
independently and does not reproduce either method's reported results.
