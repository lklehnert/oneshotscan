# V4 follow-up: interior geometry and white-paper illumination

This is development on already consumed public cases, not a new holdout. Keep
the v4 Localized chart and raw RGB as controls. No target image, error array or
dataset identifier is an input to the methods. No default changes. The geometry
and lighting trials are independent: lighting is always compared at fixed v4
geometry, not on the new geometry proposals.

## Geometry: factor interior and border

Hypothesis: v4's localized border and Balanced's four-view interior carry
different evidence. Transfer **half** of the difference from archived Balanced
into v4 Localized. Subtract the Coons extension of the difference of their
boundaries first; this makes the residual exactly zero on all four edges. This
is the opposite intervention to replacing the v4 border with paper contours.
Compare two arms: source-coordinate difference (`interior`), and the same
difference after aligning the four **predicted** Balanced corners to the four
predicted Localized corners by a homography (`interior-projective`). No rotation
selection, reference fitting, OCR or retraining.

Reject incompatible grids/corner directions, unsafe projective denominators,
local folds, over 3% source-diagonal node displacement, four-corner cell
Jacobian ratios outside [0.25, 4], or more than 0.5% lost source support on a
65×65 lattice. An unavailable or rejected candidate returns the exact Localized
map. Keep raster size and boundary fixed. Positive Jacobians and border parity
do not establish accuracy, global injectivity or visibility.

1. Freeze predictions and diagnostics for all 65 public v4 archive entries
   (50 UVDoc, 12 WarpDoc, three native composites), without opening scores.
2. Use archived target coordinates and the unchanged dense metric for UVDoc
   and native; verify Localized replays. For WarpDoc use the archived common
   SIFT query and split, unchanged calibration-only affine gauge/penalties,
   and reference dimensions. Compare per-case median, p95, support; empty
   correspondences remain undefined. Keep separate native rows and all five
   cases emphasized in v4. Report tradeoffs, not just a pooled result.
3. Render all five original WarpDoc cases at common size from the verified
   original photos, exactly one bilinear RGB pass. Neither score nor render
   may rewrite the predictions.

## Illumination: more conservative than channelwise whitening

Test four arms: unmodified RGB, old classical channelwise envelope (original
configuration and gain cap), its achromatic positive-gain counterpart, and an
achromatic variant that smooths *paper evidence* before interpolating gains.
Both new variants use a shared positive linear-RGB gain capped at 3, never
attenuate, and scale the gain back if any channel would newly saturate. The
smoothed arm uses normalized log-domain convolutions over paper seeds, with
fine/coarse standard deviations 0.25% and 1.25% of a short side. Blend the fine
estimate in only with adequate nearby support. Otherwise retain the coarse or
nearest-paper estimate subject to the same confidence fade. This is a bounded
white-paper correction, not albedo recovery, white balance or text restoration.

Synthetic truth: use all 12 previously used WarpDoc digital pages at fixed
768-pixel long edge. Apply fixed same-size linear-light fields: diffuse,
hard shadow with penumbra, and colored cast; include the identity as a clean
negative control. Test the same valid mask (including an excluded region) for
all four arms. Report macro per-page RGB MAE over valid pixels, on paper and
on foreground and saturated colors separately, gradient and chromaticity
errors, and new clipping. Synthetic fields do not certify real shading.

Real check: replay all 12 Localized WarpDoc maps on the original photographs
without geometric changes. Compare the variants at a common 1200-pixel long
edge. Use v4's projected predicted paper mask, intersected with photo bounds,
only as an analysis/support heuristic, not a semantic ground truth or a new
validity mask. Report support and magnitude, and show real examples side by
side; do not use digital RGB as pixel-exact photometric ground truth. Preserve
the raw/v4 scan and validity mask; correction is a separate derived image.
