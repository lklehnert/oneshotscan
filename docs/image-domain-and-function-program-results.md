# Image-domain scanner and learning controls

The weight-free image-domain scanner accepted 117 of the fixed 126 native
development captures. Across all captures, including rejections and unsupported
points, its median mapping error was 7.490 native source pixels and p95 was
2,202.907 pixels. Nine captures were rejected. The target remains below 1 pixel
median and 2 pixels p95. Original-pixel replay matched every accepted geometric
scan exactly.

## Image-domain geometry

The scanner detects the page outline from RGB contrast, builds a two-dimensional
mesh inside that outline and solves for harmonic coordinates. It estimates the
page aspect from the coordinate fields' Dirichlet energies. Classical
interpolation then maps the complete predicted page into the original
photograph. A bright-pixel envelope supplies the RGB illumination field used
for correction.

This formulation uses the detected outline without internal text or image
constraints. It assumes that lengths measured in the source image approximate
lengths on the paper. Perspective and paper curvature violate that assumption.
Its measured errors do not establish a limit for other heuristic scanners.

The curled portrait, `08_00010_1`, has 25.867 pixels median error and 66.636 pixels
p95. The mesh for the deep-fold case, `08_00018_1`, was rejected for a collapsed or
folded face. The landscape case, `10_00041_1`, has 3.924 pixels median error and
8.933 pixels p95. The gallery retains all three cases, including the rejected
input. Links open the saved images at their original exported dimensions.
The saved curled-page scan still shows curved text lines and upside-down reading
orientation. The [deep-fold conditional-flow output](examples/image-domain-v1/conditional_flow-08_00018_1-scan.png)
is largely blank, with isolated small source patches.

The sampling-density image records source sampling by this geometry. The method
has no learned heatmap or internal content cues. The gallery also includes
sampled positions, the raw RGB illumination field and the corrected scan.

| Stage | Curled portrait `08_00010_1` | Deep fold `08_00018_1` | Landscape `10_00041_1` |
|---|---|---|---|
| Raw input | <a href="examples/image-domain-v1/08_00010_1-input.png"><img src="examples/image-domain-v1/08_00010_1-input.png" width="240" alt="08_00010_1 raw input"></a> | <a href="examples/image-domain-v1/08_00018_1-input.png"><img src="examples/image-domain-v1/08_00018_1-input.png" width="240" alt="08_00018_1 raw input"></a> | <a href="examples/image-domain-v1/10_00041_1-input.png"><img src="examples/image-domain-v1/10_00041_1-input.png" width="240" alt="10_00041_1 raw input"></a> |
| Geometric scan | <a href="examples/image-domain-v1/image_domain-08_00010_1-scan.png"><img src="examples/image-domain-v1/image_domain-08_00010_1-scan.png" width="240" alt="08_00010_1: geometric scan"></a> | Rejected: collapsed or folded source-domain face | <a href="examples/image-domain-v1/image_domain-10_00041_1-scan.png"><img src="examples/image-domain-v1/image_domain-10_00041_1-scan.png" width="240" alt="10_00041_1: geometric scan"></a> |
| Source sampling density | <a href="examples/image-domain-v1/image_domain-08_00010_1-source-sampling-density.png"><img src="examples/image-domain-v1/image_domain-08_00010_1-source-sampling-density.png" width="240" alt="08_00010_1: source sampling density"></a> | Rejected: collapsed or folded source-domain face | <a href="examples/image-domain-v1/image_domain-10_00041_1-source-sampling-density.png"><img src="examples/image-domain-v1/image_domain-10_00041_1-source-sampling-density.png" width="240" alt="10_00041_1: source sampling density"></a> |
| Sampled source positions | <a href="examples/image-domain-v1/image_domain-08_00010_1-sampled-points.png"><img src="examples/image-domain-v1/image_domain-08_00010_1-sampled-points.png" width="240" alt="08_00010_1: sampled source positions"></a> | Rejected: collapsed or folded source-domain face | <a href="examples/image-domain-v1/image_domain-10_00041_1-sampled-points.png"><img src="examples/image-domain-v1/image_domain-10_00041_1-sampled-points.png" width="240" alt="10_00041_1: sampled source positions"></a> |
| Raw RGB illumination field | <a href="examples/image-domain-v1/image_domain-08_00010_1-illumination.png"><img src="examples/image-domain-v1/image_domain-08_00010_1-illumination.png" width="240" alt="08_00010_1: raw rgb illumination field"></a> | Rejected: collapsed or folded source-domain face | <a href="examples/image-domain-v1/image_domain-10_00041_1-illumination.png"><img src="examples/image-domain-v1/image_domain-10_00041_1-illumination.png" width="240" alt="10_00041_1: raw rgb illumination field"></a> |
| Corrected scan | <a href="examples/image-domain-v1/image_domain-08_00010_1-corrected.png"><img src="examples/image-domain-v1/image_domain-08_00010_1-corrected.png" width="240" alt="08_00010_1: corrected scan"></a> | Rejected: collapsed or folded source-domain face | <a href="examples/image-domain-v1/image_domain-10_00041_1-corrected.png"><img src="examples/image-domain-v1/image_domain-10_00041_1-corrected.png" width="240" alt="10_00041_1: corrected scan"></a> |

## Independently predicted source functions

The new function model predicts thirteen independent function fields and fixes a
fourteenth, constant field to one. Its fields represent source coordinates,
their quadratic products, and sine and cosine functions at two frequencies.
The decoder recovers coordinates by fitting all function values together. The
nonlinear fields are separate network outputs; they are not calculated from a
predicted coordinate map. Algebra constraints penalize inconsistent products
and phases.

A matched control predicts two coordinate fields. Both controls use the same
eight fixed training captures, initialization seed, encoder family, optimizer
schedule and 2,500 training steps. Their output-head sizes and objectives differ.
The eight captures comprise four Doc3D and four UVDoc training examples, with
identifiers disjoint from development.

The function model reached 0.02691 pixels median and 0.13008 pixels p95 on these
fixed compositions. The coordinate control reached 0.02684 and 0.13013 pixels.
These measurements use the prepared 640-by-640 cache frame. They measure
training-set fitting capacity and supply no native development accuracy or
generalization evidence.

A separate annotation-assisted audit covered all 126 native captures. With an
89-by-61 basis, function-field interpolation and coordinate recovery introduced
0.000503 native pixels median error and 0.146142 pixels p95. The audit checks
representation error using known correspondences. It does not run RGB inference,
boundary detection or renderer-validity checks and cannot qualify the scanner
target.

## Composed analytic warp program

The other new representation composes one projective transform, eight hinge
operations and sixteen local anisotropic bumps. It has 168 parameters and no
free residual grid. Its current grammar has fixed operation types and a fixed
maximum length; it does not learn program syntax.

An annotation-assisted fit on the same eight training compositions reached
0.35134 pixels median and 1.22328 pixels p95 after 2,000 steps, in the prepared
640-pixel frame. This control fits operation parameters directly from
correspondences. The RGB program-prediction network has not completed a real-data
training trial.

## Reproducibility

The training controls start from random weights and contain no previous coarse
mapper. They use the expanded Doc3D/UVDoc training corpus's audited manifest to
select the eight examples. The current scanner checkpoint defaults remain
unchanged.

Initial function-model and coordinate-control launches stopped before creating
checkpoints because CUDA adaptive-average-pooling backward did not support
strict deterministic execution. Explicit bin means preserve the pooling values
and gradients in the focused tests and allow deterministic backward at the
actual 384-pixel input size. Fresh versioned runs completed after that correction.
Failed-run metadata and source snapshots remain preserved.

The [result receipt](image-domain-and-function-program-results.json) records
report paths, hashes, coordinate frames and test evidence. The 126-capture
development split has been used repeatedly for selection, so its measurements
cannot establish unseen-data generalization.
