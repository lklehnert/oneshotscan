# Rectification from printed conic shapes

This experimental scanner uses naturally printed ring-like shapes as local geometry
observations. It fits an ellipse to each of two nested contours and scores how closely
their centers and relative axis lengths agree. The geometric hypothesis is that a
selected pair came from concentric circles on the flat page.

That hypothesis can fail for printed ellipses, letter outlines and other graphics.
Concentric image ellipses do not establish that the printed object was circular.
The completed native evaluation returned 126 scans, with 10.316 pixels median
mapping error and 52.428 pixels p95 in original source-photo coordinates. The
boundary-only control returned 126 scans, with 10.141 pixels median error and
51.893 pixels p95. Both scores include unsupported-point penalties. Adding
conic observations slightly worsened both aggregate quantiles.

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
Source hashes were unchanged during validation. The receipt, completed native
reports and their hashes are recorded in
[conic-isotropy-results.json](conic-isotropy-results.json).

## Native examples and failures

The detector found no rings in 70 of the 126 captures. Among the 56 captures with
observations, 29 had a lower per-capture median error than the control and 27 did
not. This diagnostic does not show an improvement in pooled mapping accuracy.

The comparison uses the same curled portrait (`08_00010_1`), deep fold
(`08_00018_1`) and landscape (`10_00041_1`) as every other gallery row. The
[architecture comparison](architecture-comparison.md) links the saved images at
their original dimensions. It includes the input photograph, actual sampling
points, source-sampling density, conic-cue density, rectification, illumination
field and corrected scan for this method and its matched control. The raw
floating-point illumination arrays remain in the referenced geometry archives.

No conic observations were found in the curled portrait or landscape example.
Their median errors were 26.278 and 7.668 native pixels, respectively. Visible
curvature remains. These scans retain the photographed text orientation: the
portrait examples remain upside down and the landscape text remains sideways.

The deep-fold example supplied two conic observations. Its isotropy residual
fell from 0.05367 to 0.00625 during fitting, while its native mapping error
remained 76.437 pixels at the median. Its p95 equals the 2,202.907-pixel
unsupported-point penalty. The projected source mesh contains 1,450 invalid
cells and 1,620 overlapping cell pairs; only 72.53% of rendered pixels have valid
source support. The saved scan exposes large white holes and severely bent text.
The conic objective and local inverse checks do not prevent these source-mesh
failures. This configuration does not meet the scanner accuracy or orientation
requirements.
