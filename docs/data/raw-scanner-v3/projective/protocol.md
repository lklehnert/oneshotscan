# Predicted projective normalization: frozen research control

This is a new inference hypothesis after the unsuccessful v3 learning controls,
not an improvement claim. Neither the published production code nor completed
training/inference archives are modified. Freeze this protocol and code before
the first regression prediction; do not adjust thresholds after scoring.

## Hypothesis and fixed method

UVDoc might localize residual nonplanarity more accurately after a coarse global
perspective normalization than after axis-aligned cropping. Infer a foreground
with the existing pinned MBD model. Take its largest external contour and convex
hull, then one Douglas–Peucker simplification at 2% of hull perimeter. Require
exactly four convex vertices, foreground area >=10% of photo, contour/quad area
>=80%, and every edge >=10% of the shorter photo axis. No parameter sweep,
reference image, annotation, OCR text, known paper dimensions, or training enters
this procedure. This outline is a hypothesis, not measured paper geometry.

Order corners clockwise in source-image coordinates, starting at the smallest
x+y (ties by y). This convention is not reading orientation and can disagree
with an annotated material chart; disclose those errors as-is. Map the corners
to a 5%-inset 488×712 analysis canvas. Reject singular transforms or a horizon
crossing the canvas. The fixed canvas ratio is an analysis normalization only;
it does not recover physical paper size or aspect ratio.

Two fixed arms use the published, unchanged UVDoc checkpoint: single-view and
the existing reference-free four-reflection consensus. Compose their backward
maps through the inverse homography into original source coordinates. Require
positive bilinear-cell Jacobians. Geometry/predicted-outline rejection retries
the existing v2 framed pipeline, and retains its rejection if that also fails.
Record every fallback. These guards do not certify localization/global overlap.

## Evaluation and texture contract

Freeze all 50 UVDoc + 3 native + 12 WarpDoc captures and both immutable v2
balanced/framed controls before a separate reference-scoring action. Use the
same fixed-native-chart dense scorer and common-SIFT calibration/evaluation
proxy as the previous follow-ups, without reference-dependent C4 alignment or
per-capture arm choice. Include all queries, explicit rejections, undefined
zero-match cases, support/tails, and fixed v2-framed fold-0001 spatial tiles.
These are consumed development/regression captures, not a fresh holdout.

Analysis RGB is disposable geometry input. Every deliverable is independently
sampled once from untouched EXIF-oriented original RGB through the composed
map, never from the projectively normalized canvas. No generated, whitened,
denoised or relit texture. Replay all saved scans/support masks from originals.
Numerical replay is not visual certification. Only integrate this branch if
the completed comparison demonstrates a useful benefit with acceptable costs.
