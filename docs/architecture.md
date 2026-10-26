# Architecture and geometric assumptions
The current `infer-uvdoc` path extends the fixed interior grid to the observed
paper silhouette and outputs a complete page by default. The boundary mapper
in `src/oneshotscan/markers/page_extent.py` rejects truncated outlines and any fitted collar
that would invalidate previously usable interior cells. It resamples the same
registered source RGB. [Complete-page restoration](full-page.md) documents the
boundary algorithm and its separate validation.

An optional post-processing stage estimates illumination after resampling.
Its 391,443-parameter U-Net refines an observed-paper lighting prior and applies
bounded linear-RGB gains. It leaves the saved geometric scan and map unchanged.
[Illumination correction](illumination.md) documents the training data, measured
shadow removal and remaining color and OCR limitations.

The frozen experiments below used the earlier interior-only extent. Their
model and graph are unchanged by the page-extent correction.

## Coordinate contract

`GridSpec(rows, cols)` uses row-major index `row * cols + col`. Image points are
pixel-center `(x, y)`; array shapes use `(height, width)`. The upper-left pixel
center is `(0, 0)`. Resizing uses `(xy + 0.5) * scale - 0.5`. Displacement vectors
scale without the origin shift.

A printed material index identifies a position on the sheet. A projected index
identifies a projector ray. These require different reconstruction models.
The selected UVDoc system uses material indices and a 2D backward map.

## Selected CNN

`model.py` retains the original `legacy` architecture for checkpoint compatibility.
The selected configuration is `pyramid`, width 128, 512 × 512 RGB and 9 × 7 indexed
nodes. It has 216,628 parameters and 1,628,569,088 counted Conv/Linear MACs.
Normalization, activation and interpolation operations are excluded from that
MAC count.

A stride-2 stem and two depthwise-separable downsampling blocks produce fine
stride-4 and contextual stride-8 features. Dilated context blocks have rates
1, 2, 4, 8, 16 and 32. Bilinear upsampling fuses context with the fine branch.
Two fixed coordinate channels are added before the prediction heads.

| Output | Shape, batch size 1 | Selected semantics |
| --- | --- | --- |
| Heatmaps | `1 × 63 × 128 × 128` | One field per nominal coarse index |
| Shared offsets | `1 × 2 × 128 × 128` | Bounded subcell xy correction |
| Confidence | `1 × 63` | Local confidence sampled at each heatmap peak |
| Neighbors | `1 × 63 × 4` | Coarse right/down displacement vectors |

The selected calibrated artifact emits confidence probabilities. The historical
wire name `confidence_logits` is retained; `DetectorConfig.confidence_output`
defines the actual encoding. Heatmap argmax selects a stride-4 cell; offsets in
`[-0.5, 0.5]` head pixels refine it. The selected export floors logits at −12;
this encoding was checked before test access. Raw coordinate and final-map
quantization gates are evaluated separately.

`losses.py` combines Gaussian-target focal heatmap loss, smooth-L1 offset loss,
confidence BCE/Brier, neighbor regression and neighbor-consistency terms.
Training confidence uses visible localization within 4 px; validation-only
calibration uses a 3 px success tolerance. High-resolution training explicitly
converts confidence errors back to the common metric frame.

The trainer supports deterministic CUDA, sample-weighted gradient accumulation,
native PNG loading and training-only photometric augmentation. Full geometric
augmentation cannot silently transform dense-pitch targets. Source declarations
outside Doc3D/UVDoc are rejected. Optional spatial-anchor, reference-token,
local-pitch, dense-pitch, fake-quantization and 1200-pixel detail variants remain
experimental; they are not part of the selected freeze.

## Hierarchical marker measurement

The selected material pattern has fine dots plus larger dots at the 9 × 7
coarse-node locations and four coded references. Marker exposure synthesis uses
UVDoc geometry and a median dot tile fitted from 16 training captures. Its clean
RGB plane is separate and unmodified. The benchmark marker image is therefore a
derived measurement channel, not a real newly captured UV exposure.

Inference follows these stages:

1. `framing.py` optionally centers a native-scale UVDoc crop in a 1920 × 1080
   camera canvas using boundary-median padding. Point origins translate back;
   displacement units remain unchanged. This profile assumes that camera scale
   and externally known orientation. Dense-field outputs are unsupported.
2. `marker_graph.py` extracts fluorescent difference-of-Gaussians components at
   native resolution and integrates their contrast-weighted centroids. Size
   checks reject broad glare and merged marks.
3. `macro_directions.py` identifies observed larger-dot hypotheses supported by
   CNN coarse predictions. At least twelve are needed for an inverse TPS from
   image coordinates to nominal row/column coordinates. Its local derivatives
   provide fine-grid directions. Insufficient evidence asserts no links.
4. `coded_reference.py` decodes exact ArUco 4 × 4 reference bits and subpixel
   corners. Quiet zones are excluded from dot candidates. Each code contributes
   eight outside probes. A component requires at least two different code IDs,
   at least three matched probes per supporting code, 75% origin agreement and
   a consistent nominal window. An observed ambiguous code rejects the component.
5. Integer graph components use mutually supported local links and reject
   inconsistent cycles. Optional reference-constrained repair acts on originally
   unverified components only. It requires strictly greater agreement with
   original geometric edges and the unchanged reference proof. A separate
   physical connectivity structure prevents code seeds from joining islands.

Larger-dot hypotheses establish directions, not absolute identity. Reference
proof establishes an origin, not correctness of every interior edge. Dense-index
scoring remains necessary. Geometric consensus weights are heuristic, not
calibrated probabilities.

The selected profile is `coded`, `constrain_references=true`, centroid mode
`components`, direction mode `macro-tps` and input frame `uvdoc-canvas`.
Experimental cycle optimization and observation-support filters are disabled.
No labels, known node coordinates or 3D arrays enter this inference path.

## Material restoration and pixel provenance

The demonstrated region is dense rows 4..84 and columns 3..57: an 81 × 55 lattice
inside the 89 × 61 UVDoc layout. `uv_pipeline.py` requires at least 90% independently
referenced observations. Missing observations are fitted with robust weights and
second-difference regularization; imputed nodes keep zero observation confidence.

`geometry.py` checks cell orientation, degeneracy and overlap. Shared bilinear
cells give continuous edges. TPS and per-cell homographies are also available;
independent homographies require shared-edge agreement checks. Externally
supplied crease masks can remove cross-crease bending terms. No B-spline or
learned fold detector is claimed. Image-plane smoothing is not intrinsic metric
isometry.

`resample.py` reads original RGB through the backward map. Bilinear sampling is
used in the frozen benchmark; a bounded Jacobian/SVD anisotropic reference filter
is also available. Invalid pixels are white with explicit validity/support
masks. Filtering cannot recover undersampled or occluded text. The selected
pipeline performs no inpainting, lighting synthesis or paper-grain generation.
The CLI saves its map, fitted grid and masks for independent pixel checks.

## Separate metric 3D APIs

`camera.py` triangulates identified calibrated camera/projector rays with positive
depth, ray-angle, ray-gap and reprojection checks. Inputs must be undistorted and
share consistent extrinsic units. Projected nominal indices do not parameterize
the material sheet.

`surface.py` can refine measured 3D material nodes against known edge/diagonal
lengths and crease-aware bending, or flatten a complete triangulated grid using
intrinsic edge lengths. The projected pipeline rejects incomplete reliable depth;
validated depth completion is not implemented. Chord lengths approximate material
arc lengths only when the mesh resolves the bends. These APIs have numerical
tests, but the UVDoc 2D results do not validate their physical accuracy.

## Export and renderer integration

`export.py` exports ONNX and mirrors trained weights to TensorFlow with folded
batch normalization. TFLite calibration uses training images only. Integer graph
auditing checks INT8 input/output and zero float tensors; decoded drift is still
measured because integer-only execution does not guarantee stable peak identity.

The selected full hybrid passes its final-map drift gate; its standalone CNN
fails the maximum-coordinate gate. A consumer must retain the measured geometric
decoder and failure policy. `shaders/bilinear_grid.frag` sketches source sampling
from an already fitted, validated grid. It is not an Android implementation of
the CNN, reference decoder or graph solver. See [the shader contract](shader.md).
