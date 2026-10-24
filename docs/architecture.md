# Architecture and geometric assumptions

## Coordinate and index contracts

`GridSpec(rows, cols)` uses row-major nominal indices: `index = row * cols + col`.
Page coordinates are `(u, v)` in `[0, 1]²`; columns increase rightward and rows
increase downward. Image coordinates are `(x, y)` pixel centers, with `(0, 0)` at
the top-left pixel center. Shapes use `(height, width)`. Resizing follows the
half-pixel rule `(xy + 0.5) * scale - 0.5`.

A regular grid has translation and orientation ambiguities. The detector's
indexed channels do not remove those ambiguities as an information-theoretic
matter. `verify_anchors` requires at least three distinct, noncollinear nominal
and image anchors, verifies their positive-confidence predictions within a
pixel tolerance, and records that reference check. This is not proof that every
interior index is correct. The default inference tolerance is 5 px.

The synthetic renderer includes differentiated corner appearances. The current
runtime has no corner-code decoder; anchors must be supplied by an external
measurement or identification process. Evaluation labels oracle anchor access
explicitly.

## Detector

`src/flatscan/model.py` implements a stride-8 convolutional encoder with
batch normalization, ReLU6, depthwise-separable blocks, and dilated context
blocks with dilation rates 1, 2, 4, 8, 16, and 32. Two fixed coordinate channels
are fused before the prediction heads. At the default input and grid sizes,
outputs are:

| Output | Shape, batch size 1 | Meaning |
| --- | --- | --- |
| Heatmap logits | `1 × 63 × 64 × 64` | One spatial field per nominal index |
| Offsets | `1 × 126 × 64 × 64` | Two bounded subcell offsets per index |
| Confidence logits | `1 × 63` | Probability of visible localization success |
| Neighbors | `1 × 63 × 4` | Right/down displacement predictions |

Heatmap argmax selects a stride-8 cell. Offsets in `[-0.5, 0.5]` head pixels
refine the location before conversion to input pixel centers. Confidence has a
separate pooled-feature head; it is not the peak heatmap score. The neighbor head
is an auxiliary supervised consistency mechanism, not a discrete graph solver.
Its outputs do not repair indices at inference time.

`losses.py` combines a Gaussian-target focal heatmap loss, smooth-L1 subpixel
loss, confidence BCE and Brier terms, and neighbor regression/consistency losses.
Training confidence targets use visible localization within 4 px; post-training
calibration fits temperature and bias on validation data at the requested
3 px success tolerance. The smooth neighbor loss follows observed neighbor
vectors; it does not independently detect crease locations.

The default network has 47,344 parameters. Output storage scales with the number
of indexed channels. Merely increasing the grid to UVDoc's 89 × 61 layout gives
2,150,816 parameters and about 254.6 MiB of FP32 output tensors, calculated from
shapes without a forward pass. Dense physical grids therefore need subsampling
or a different indexing representation to retain the small-model budget.

## Synthetic capture

`render.py` provides triangle rasterization, pinhole projection, and explicit
ray/mesh intersections. `synthetic.py` constructs developable strips with
piecewise folds and known material coordinates, then renders markers either on
the material or from projector rays. Occlusion and visibility are represented
separately from coordinates. Texture, diffuse shading, blur, noise, glare, and
marker appearance vary across samples.

Each sample retains registered marker RGB, original RGB, unshaded RGB, and flat
texture, plus geometric labels. These paired planes simulate a registered
marker channel; they are not evidence of simultaneous real-camera capture.
The strip family is much narrower than general crumpled paper and does not
establish broad real-world coverage.

## Material-grid restoration

`geometry.py` solves a confidence-weighted coordinate fit with a sparse
second-difference bending penalty and robust residual reweighting. Confidence
is a heuristic weight, not an inverse variance. Missing coordinates can be
interpolated when the prior is constrained; imputed nodes keep zero effective
observation confidence. Sparse observations on crease-separated patches can
leave the system underconstrained and cause rejection.

An external `Creases` mask removes bending terms that cross marked links. It
preserves supplied discontinuities in surface slope; it is not an estimated
fold map. There is no B-spline implementation. Available maps are:

- **Bilinear cells:** continuous shared edges and an explicit coarse-grid map.
- **Thin-plate spline:** a global RBF interpolation of fitted image coordinates.
- **Per-cell homographies:** projective cell maps with shared-edge disagreement
  checks. Sharing corners alone does not guarantee matching edge parameterization.

Local orientation/degeneracy checks and coarse cell-overlap checks reject unsafe
regions. Dense-map Jacobian checks add local validation. These checks are not a
complete physical visibility proof, especially for a globally interpolated TPS.
The resulting 2D map is sufficient for resampling known material coordinates;
image-plane smoothing is not a metric isometry constraint.

## Metric 3D paths

`camera.py` assumes undistorted pinhole images and calibrated world-to-camera
extrinsics. Identified projector and camera rays triangulate by their closest
points. Acceptance checks cover positive depth, ray angle, ray gap, and
reprojection error. Defaults are at least 1 degree, at most 0.005 calibration
units of gap, and at most 2 px reprojection error. Calibration and thresholds
must use consistent units; synthetic data uses meters.

`surface.py` provides two distinct operations:

1. `refine_material_surface` fits measured 3D printed-grid nodes to known
   material edge and diagonal lengths, with optional crease-aware bending.
   It requires actual 3D observations and known page scale.
2. `flatten_isometric_grid` fits planar triangle edge lengths from a complete
   triangulated grid. A pinned first edge fixes the planar gauge. Reversed
   triangles and relative edge RMSE above 5% are rejected.

3D chords approximate material arc lengths only when the mesh resolves bends
and folds. Fine-scale crumpling can violate that approximation. Printed-grid
2D correspondences alone do not provide unique depth; a single view with a
calibrated, nonzero-baseline projector provides additional rays.

`restore_projected` uses triangulation and intrinsic flattening, then rasterizes
a triangle backward map over the illuminated patch. It requires every node to
have reliable depth. No validated occluded-depth completion is implemented.
Self-occluded page content is unavailable to either path.

## Pixel provenance and export

`resample.py` samples the original RGB via bilinear interpolation or a bounded
Jacobian/SVD-based anisotropic reference filter. Invalid regions are filled white
and retain a validity mask. Filtering cannot recover undersampled detail.
Marker inpainting is a separate helper with an explicit changed-pixel mask.
There is no albedo/lighting separation or synthetic paper-grain output step.

`export.py` checks ONNX output parity and mirrors the same trained weights into
a TensorFlow graph with folded batch normalization. Full-integer conversion uses
training images for representative calibration, then measures decoded coordinate
and confidence drift on held-out validation images. Tensor layouts and scales
are reported in `export-report.json`. A failed drift gate leaves diagnostic
artifacts available and must prevent deployment downstream.
