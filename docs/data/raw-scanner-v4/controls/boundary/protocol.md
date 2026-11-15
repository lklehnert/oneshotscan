# V4 explicit boundary control — development protocol

Motivation: the user-supplied rotate-0000 comparison exposes background/hand in
the output, not merely a local text distortion. Sparse correspondence errors
cannot certify page isolation. Existing v4 pose controls remain immutable.

This is a separate, source-photo-only hypothesis. The largest pinned MBD mask
contour is split at a convex four-corner hull approximation (the unchanged v3
quadrilateral policy). Corner cyclic order is registered ONLY to the predicted
v2 framed chart, never a reference. Its four full contour arcs, rather than four
straight edges or an axis-aligned box, define the page borders. Each arc gets a
fixed 17-coefficient cubic B-spline fit to257 uniform image-arc-length samples,
with exact endpoints and second-difference weight0.001. Image arc length is
not physical/material arc length.

Three fixed89x61 endpoint hypotheses:

* `boundary-coons`: the transfinite Coons patch interpolating all four curves.
* `boundary-model`: Coons plus the v2 framed map's interior residual after
  subtracting the Coons interpolant of THAT map's own borders. Thus the new
  boundaries are exact while a learned non-linear interior component remains.
  A locally invalid proposal falls back to the valid pure Coons patch, with
  the rejected proposal retained. Invalid contours/Coons fall back to the
  EXACT v2 framed field, with an explicit reason.
* `boundary-gated`: model arm only when256x256 uniformly sampled material
  points land on predicted paper less than90% of the time OR its footprint
  covers less than90% of the predicted mask. Otherwise the exact framed map.

All bilinear cell-corner Jacobians must pass the unchanged `check_grid`.
There is no cell-validity threshold relaxation, target-minimized C4 search,
OCR/reference-dependent choice, synthetic RGB, photometric restoration or
claim of metric aspect. Render the untouched oriented original RGB once.

Record sampled paper fraction, mask coverage and raster footprint IoU against
the same predicted mask for EVERY control/new arm. These are self-consistency
diagnostics, not measured segmentation accuracy; forcing borders toward a mask
necessarily helps them. Save source overlays, masks and original-RGB outputs
for all five requested examples, including rejected results. Missing matches
remain undefined. Pixel support masks remain distinct from paper masks.

Freeze all65 predictions, sources, masks, proposals and controls before the
unchanged shared dense/sparse scorer; audit exact original-RGB/mask replay.
All consumed datasets remain development/regression data, not a new holdout.
No production/default promotion follows from predicted-mask agreement alone.
