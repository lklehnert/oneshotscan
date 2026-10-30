# State-space and physical-surface experiments

Two new RGB-only geometry experiments are running on the full native development protocol. One
trains a selective state-space model on Doc3D and UVDoc. The other fits a paper surface to
contrast boundaries and connected character chains without learned weights. Neither has a native
accuracy result yet.

The requirement remains a median mapping error below 1 pixel and a p95 below 2 pixels in
original source-photo coordinates across all 126 captures. Rejections and unsupported points
keep their penalties. Repeated use of this development split for model selection limits claims
about unseen documents.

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
schedules 25,000 optimizer steps, two images per microbatch and two accumulated microbatches per
update. Source selection is balanced between the datasets. The objective includes every geometry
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
