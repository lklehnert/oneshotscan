# Raw v3: cross-fitted observed line bundles (experimental protocol)

Design fixed before any new reference scoring. This isolated CPU experiment
starts from the frozen v2 **balanced** backward maps at commit
`39c8b4bb06902ba5427d4d38645a974f35a882b0`; it does not train or replace UVDoc.
All 50 UVDoc captures, three native compositions and 12 WarpDoc captures are
already consumed **development regression data**, not independent holdouts.

## What is different from the historical methods?

The historical `geometry/line_field.py` trains a dense horizontal tangent and
confidence detector, then uses screened-Poisson integration. Its reported native
median/p95 (5.254/21.493 px versus coarse 5.290/21.495) left most error unresolved.
`line_conditioned.py` adds a learned residual U-Net. The weight-free generalized
cylinder fits a one-direction 3D surface/camera from boundaries and component
chains. That family cannot explain general folds and has ambiguous calibration.
The old closed-ink incidence method relies on selected contours and chart edges.

This experiment instead observes ink-band ridge tracks directly in analysis RGB,
fits a **12-parameter, boundary-anchored smooth displacement per supported axis**,
and must predict curvature on held-out *whole lines of the same photograph*.
There is no learned line detector, dense tangent integration, camera fitting,
page mask, annotation or reference image at prediction. This is a deliberately
different low-dimensional residual model, not a claim to solve physical shape
reconstruction or monocular ambiguity.

## Fixed algorithm and confidence rules

1. Render analysis RGB, long edge 1000 px, directly from the original source and
   frozen endpoint map. Preserve the frozen output aspect, with no known page
   dimensions. Only the final composed coordinate map renders deliverable RGB.
2. At both orthogonal material-axis orientations, estimate dark ink using a
   Gaussian local-background subtraction (sigma 9 px, contrast floor 0.025).
   Analyze 37 overlapping vertical strips (10% width, centers 5–95%). Find
   row-density ridges with Gaussian sigma 1.2 px, minimum prominence 0.025 and
   peak spacing 5 px. Associate tracks with one-to-one nearest predicted ridge
   assignments, at most two missed strips and at most 6 px vertical prediction
   error. Tracks need 12 observations and 28% image-width span.
3. Require at least six distinct lines and 30% image-height coverage. Each line
   has nuisance intercept and slope: remove both in the fitting objective, so
   neither global deskew nor forced shared spacing is inferred. The residual
   field uses products of `4*x*(1-x)*(2*x-1)^i`, i=0..3, and
   `4*y*(1-y)*(2*y-1)^j`, j=0..2. It is zero on every chart boundary. Fit with
   line-balanced Huber IRLS (six rounds, 1.5 px threshold), ridge 0.01 and
   squared coefficient penalties from factors [1,2,4,8] × [1,2,4].
4. Split complete lines by alternating vertical order. Fit each half and score
   the other half using only those observed RGB line tracks. Both directions
   need at least 20% aggregate curvature-RMS reduction and 0.15 px median
   per-line RMS improvement. Require baseline RMS at least 0.7 analysis px.
   This cross-fit is internal image confidence, **not independent validation**.
5. Fit all accepted tracks only after the two confidence checks. Maximum chart
   displacement is 3% of its axis; minimum forward chart increment ratio is
   0.5. Invert the monotone forward correction with 32 bisection steps and
   compose orthogonal corrections with the original backward map, not images.
6. Preserve the exact original map if confidence fails, correction is below
   0.25 source px, composition is nonfinite, a cell becomes nonpositive or
   shrinks below 50% of its baseline determinant, or any previously supported
   source node is lost. Check all four determinant corners per bilinear cell.
   Never shorten the map to hide a failed page edge. Invalid starting maps are
   retained as rejected cases in evaluation, never excluded.

## Freezing and scoring

The probe has separate `freeze` and `score` stages. Freeze **every** prediction,
diagnostic, source/map hash and code/protocol hash across all 65 captures before
opening any UVDoc metadata/MAT references, native composition transforms or
WarpDoc digital references. Use only NPZ `xy`, `output_hw` and
`grid_alignment` and the source photo; never archived aligned/reference arrays.
No label-driven tuning or best-method selection follows scoring.
If a frozen v2 baseline map is absent, persist an explicitly rejected empty map
and keep that capture with full unsupported penalties in both arms; never
replace it with a different baseline or omit it. This applies to the archived
missing `balanced` map for WarpDoc `rotate-0001` found during input preflight.

Use a shared baseline-selected C4 gauge for both arms in dense scorers. UVDoc50
uses 45×31 nodes; native3 uses recorded composition of the 89×61 source grid.
Rejected/unsupported queries receive the source-photo diagonal; include every
capture. WarpDoc uses the existing common source/reference SIFT-correspondence
proxy and calibration-only affine gauge, with one-diagonal unsupported penalty.
It is not dense mapping truth, and repeated-text false matches remain possible.
Report every regression, rejection and no-change case, counts and CPU time.

## Identifiability and recommendation boundary

Printed lines can intentionally curve; coherent curvature is not proof of
distorted paper. Sparse text, photographs, small/multicolumn text, vertical
scripts and cropped/occluded content can provide no usable evidence. One line
family cannot identify the coordinate along that family or true line spacing.
Anchored boundaries inherit their errors from v2. Positive local Jacobians do
not prove global injectivity or correct page identity/coverage. Exact source
resampling proves provenance, not accuracy. A negative or unchanged result is
acceptable; do not manufacture an improvement or promote this to production.
