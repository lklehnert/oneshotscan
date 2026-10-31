# Rectification from printed conic shapes

This experimental scanner uses naturally printed ring-like shapes as local geometry
observations. It fits an ellipse to each of two nested contours and scores how closely
their centers and relative axis lengths agree. The geometric hypothesis is that a
selected pair came from concentric circles on the flat page.

That hypothesis can fail for printed ellipses, letter outlines and other graphics.
Concentric image ellipses do not establish that the printed object was circular.
The full native evaluation and its boundary-only control are running; this method
has no completed native accuracy result yet.

## Geometric constraints

A circle viewed through a locally affine deformation becomes an ellipse. The fitted
ellipse supplies its orientation and squared axis lengths. The implementation stores
those quantities in a 2×2 matrix, called its covariance, and removes the unknown
radius by normalizing the matrix's determinant.

The scanner fits a forward chart: a function mapping positions in an initial page
view to positions on the flat page. Its local derivative describes changes in scale
and shear. At each selected ellipse, the objective asks whether that derivative makes
the transformed ellipse locally circular. The residual has two components, measuring
unequal axis scale and shear. The fit also estimates the page aspect ratio. Smoothness
and a weak displacement prior constrain areas without conic observations.

The locally affine approximation can fail when a ring crosses a sharp crease or
covers a region with rapidly changing curvature. Contour-fit residuals and agreement
between the inner and outer ellipses affect observation selection and weight. They
cannot verify the physical circularity assumption.

## Complete scanner

Inference accepts an ordinary, unmarked RGB photograph. It uses no trained weights,
font library, added markers, supplied paper dimensions or camera calibration. The
inference tests reject imports of ML runtimes.

The initial page outline comes from RGB contrast. All four curved sides form a
129×97 source-coordinate mesh. The scanner samples an analysis image with a default
long edge of 1,920 pixels, detects conic observations there and fits a 13×11 forward
chart. The chart fixes all four detected boundary edges. The aspect estimate starts
from the ratio of detected side arc lengths.

The inverse chart supplies an 89×61 material grid. Invalid or nonconvergent inverses
cause rejection. The renderer samples the original photograph and applies a classical
bright-pixel illumination envelope in encoded RGB. It retains unsupported regions.
An incorrect detected outline can still omit content even though the chart preserves
its complete detected extent.

Saved examples include the input photograph, actual sampling points, sampling density,
rectified scan, raw illumination field and corrected scan. The geometry archive also
contains the initial source mesh, forward and inverse charts, ellipse centers,
covariances, scores and inner/outer shape disagreement. These arrays allow inspection
of which source observations changed the geometry.

## Validation and evaluation

The focused suite passed 22 tests. It checks ellipse geometry, local metric constraints,
aspect inference, sparse Jacobian dimensions and dependencies, complete boundary
preservation, inverse convergence, original-pixel replay and operation without an ML
runtime. Synthetic printed rings exercise the detector and numerical model; those
checks provide no native development-set accuracy measurement.

The full evaluation uses all 126 fixed native development captures. Rejected captures
and unsupported points keep their source-diagonal penalties. The matched control
uses the same RGB boundary and rendering path with conic observations disabled.
The requirement remains a median mapping error below 1 pixel and a p95 below 2 pixels
in original source-photo coordinates, including all failures. This repeatedly used
development split cannot establish unseen-document generalization.

Implementation: `src/oneshotscan/geometry/conic_isotropy.py` and
`src/oneshotscan/pipeline/conic_scanner.py`. The scanner module exposes the full-native
evaluation command and a `--boundary-control` option. Scanner defaults and selected
learned checkpoints are unchanged.

The full CPU/export suite passed 2,018 tests with 69 skips. A clean checkout containing
only this new family passed 1,972 tests with 73 skips. Both runs emitted 81 warnings.
Source hashes were unchanged during validation. The receipt and pending native
evaluation paths are recorded in [conic-isotropy-results.json](conic-isotropy-results.json).
