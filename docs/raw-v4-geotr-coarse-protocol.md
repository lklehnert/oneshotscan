# Original DocTr: fixed coarse-coordinate and page-localization control

This is a separate follow-up, not a replacement for the failed dense experiment
in `artifacts/raw-v4-geotr/regression-v1`. That experiment, its protocol, sources,
maps and scores remain byte-identical. Its scores and the user's observation of
background/hand in rotate-0000 were already consumed when defining this control.
This is therefore not a new independent benchmark or a reference-blind research
hypothesis. The new predictions nevertheless freeze before **new** reference
scoring, with all 65 cases and both existing v2 controls retained.

## Fixed coordinate hypothesis

Reuse all 65 immutable CUDA-produced 288x288 GeoTr analysis-coordinate fields.
Apply the published `g = (2 * (bm / 286.8) - 1) * .99`, native-photo-size OpenCV
bilinear resize, and published 3x3 default-border blur, exactly as before. There
is no additional blur, fitting, negative-cell deletion or adaptive resolution.
Represent this native field directly with a globally fixed 45-row x 31-column
endpoint bilinear mesh instead of the original 289x289 representation. This
changes the represented geometry and can remove high-frequency structure; any
accepted coarse map does **not** retroactively make its dense predecessor safe.
Persist dense rejection and four-corner Jacobian statistics alongside every
coarse case. Keep the unchanged shared `store_map` four-corner-per-cell guard at
1e-8, render policy and fixed-native-chart scorer.

The native OpenCV field has pixel-center samples. Call the existing
`sample_grid(field, uv, alignment="opencv", output_hw=source_hw)`. Its domain
conversion is `u' = (u * (W - 1) + .5) / W`, hence field index
`u' * W - .5 = u * (W - 1)`, with the analogous height equation. Test both
endpoints and interior coordinates on asymmetric dimensions. This is an explicit
half-center-to-endpoint conversion, not a learned or reference-based alignment.
Only coordinates are resized; the final accepted scan samples original RGB once.

Freeze two globally fixed arms: `geotr-coarse` and `geotr-coarse-uvdoc-chart`.
The latter uses the unchanged source-only predicted-UVDoc-anchor C4 registration
and records all four source-pixel distances. A quarter-turn may exchange the
45x31 node axes to 31x45; it preserves the same 1395 nodes and bilinear cells,
without reinterpolation or an adaptive mesh. The raw arm remains separate. No
reference rotation, blending, fallback or per-photo model selection is allowed.

## Predicted-mask localization is a required outcome

After a fresh actual CUDA matmul preflight, run the unchanged strict-loaded
published U2NETP segmentation model and full-frame UVDoc anchor on each original
photo, batch one and two CPU threads. Save all 65 float32 288x288 foreground
probability masks, thresholded masks (`p > .5`), predicted anchors and receipts.
No new checkpoint acquisition, CPU model fallback, crop or illumination network.
These masks are predictions, **not** page/hand/occlusion ground truth.

For every map, including rejected maps and both controls, save source-only
localization diagnostics with globally fixed constants:

* 121x81 endpoint output lattice: photo-bounds support, predicted-foreground
  fraction, mean predicted foreground probability; outside-photo probability is
  zero and support is reported separately.
* 101 samples on each of four material edges: the same support/probability
  statistics and distance in 288-mask pixels to the predicted-mask boundary.
  Boundary is thresholded foreground minus one 3x3 all-ones erosion with zero
  border; distance uses OpenCV's precise Euclidean transform. Empty boundary
  gives no distance samples, not a successful zero distance.
* Rasterize the sampled outer-grid polygon on the 288x288 mask lattice: enclosed
  predicted-foreground recall, enclosed background fraction, polygon area and
  foreground fraction. A rejected/folded grid's polygon is diagnostic only and
  is not claimed to describe an invertible scan.

Convert source centers to mask centers with
`(xy + .5) * (288 / W, 288 / H) - .5`. Clamp only the mask interpolation lookup
at the outer half-pixel, while retaining explicit original-photo support. Never
crop, hide or recolor the saved scan using this mask. Save source-image overlays
of the predicted boundary and grid for all cases; these labeled diagnostic
overlays are not raw scan outputs. Raw scans retain the old render subset and
long edge 1200, unchanged RGB and explicit photo-bounds valid mask.

Localization cannot prove correct paper isolation if the predicted mask itself
includes hands/background or misses paper. SIFT interior correspondence gains
are not a page-isolation, crease or rotation fix. Report requested fold-0001,
random-0000, random-0001, rotate-0000 and rotate-0001 individually, including
rejections, sparse/zero-match cases, localization and visible limitations.

## Freeze, scoring and immutable evidence

New implementation: `scripts/compare_raw_v4_geotr_coarse.py`; synthetic tests:
`tests/test_raw_v4_geotr_coarse.py`. New archive only:
`artifacts/raw-v4-geotr/coarse-control/regression-v1`. Preserve old globbed
research sources/README/LICENSE and old experiment bytes. Freeze protocol/source
identities, inherited analysis identities, masks, anchors, localization,
overlays, all maps/failures and both exact controls before references. Read no
reference labels during construction. Reuse unchanged
`scripts.compare_raw_v3_learning.score`; no reference-minimized C4.

Replay source hashes, all controls/failures, all native-to-coarse coordinates,
source-only registration, localization, and every saved RGB/valid-mask output.
Run CPU synthetic convention tests before inference. Retain the dense negative
result and all coarse failures. No production integration, wheel/CLI change,
commercial-license assumption, Git commit/push or success claim based solely on
sparse SIFT statistics.
