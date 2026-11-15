# Raw v4 geometry controls — fixed before prediction/score

Scope: consumed development/regression, all existing UVDoc50/native3/WarpDoc12.
The five user-named cases are **not a new independent holdout**. Preserve old
archives and frozen sources. Every arm is compared to both frozen v2 balanced
and framed, with no per-capture choice using a reference or its score.

Source-only mask diagnosis finds both rotated page outlines about42–44 degrees
away from an image axis; their predicted foreground is fairly rectangular.
This motivates **oriented affine normalization**, not the earlier four-corner
projective flattening which already failed the broader v3 comparison. This
attempt only changes model pose/crop, leaving perspective/nonplanar distortion
for the unchanged UVDoc net.

## Fixed arms

- `oriented-balanced`: largest MBD contour; minimum-area rectangle; minimum
  side >=10% of photo short side, rectangle area >=10% of photo area,
  contour/rectangle area >=0.65. Longer axis becomes analysis vertical, with
  sign set by source coordinates. Add5% of the longer side on every side;
  map to488x712 analysis. Run existing four-reflection coordinate consensus,
  invert the affine map, check every bilinear cell. Failure returns ordinary
  v2 framed prediction.
- `rotation-gated`: the above only when the axes depart >=10 degrees from the
  closest source axis. Otherwise return the **exact framed anchor**. This is
  a fixed source-only policy, not a reference-selected best-of comparison.
- `iterative-framed`: start with ordinary framed prediction. Analyze its
  rectified RGB at488x712 with5% linearly extrapolated coordinate context;
  unsupported analysis pixels are black. Run unchanged four-reflection UVDoc
  again. Align its predicted chart to the page footprint implied by our own
  first map; remove its least-squares global affine component. Apply a fixed
  half-step nonlinear correction tapered by sin(pi*u)*sin(pi*v). Every
  original boundary coordinate stays exact. Compose coordinate fields, not
  rendered RGB. Reject >2.5% material movement, departure from the existing
  material domain, nonpositive bilinear-cell Jacobians, any corresponding
  corner Jacobian below25% of the anchor, or >0.5% node photo-support loss.
  Rejection returns the exact anchor, with raw proposal and reason recorded.
  These guards do **not** establish accuracy or global injectivity.

All oriented charts align to an independently **predicted framed map** with
existing reference-free chart alignment. No target-based C4 search, OCR/reading
orientation claim, known format or physical aspect assumption. Original
high-resolution EXIF-oriented RGB is sampled **once** for the final scan; all
transformed RGB is analysis-only. Shadows/marks/captured texture remain. Valid
masks describe photograph bounds, not page visibility.

## Sequence and measurements

1. Synthetic tests of transforms, endpoint composition, exact fallbacks,
   boundaries and guards, before real evaluation.
2. Freeze all65 predictions, explicit failures, raw iterative proposals,
   model/source/protocol hashes and photo identities **before opening
   references/labels**. No inference downloads.
3. Use unchanged v3 scorer: fixed native material chart with all rejection and
   unsupported penalties for dense data; same common mutual-SIFT and fixed
   calibration/evaluation affine-gauge proxy for WarpDoc. **No new per-target
   rotation selection.** Both v2 control rows retained as-is.
4. Audit persisted maps/errors and every saved original-RGB/support replay.
   Report all five cases, rejections, undefined cases, aggregate/tail regressions,
   not just a favorable median. WarpDoc has no measured dense truth; zero
   matches are undefined, never zero error.
5. No promotion on software validity alone. If only a subset benefits, any
   optional mode must disclose its scope. Keep defaults unless broad evidence
   warrants a change. Later hypotheses need new archives/distinct protocols,
   not edits to this frozen attempt.

The image-viewer transport fails even at text-only tool discovery. Numerical
diagnostics/source RGB replay are **not** a visual quality certificate.
