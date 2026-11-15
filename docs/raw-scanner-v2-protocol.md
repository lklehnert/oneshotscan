# Further-improvement protocol (before running new ablations)

## Additional frozen hypothesis before confirmation scoring

After the five fixed variants and development-only sparse scores, add a
conservative learned-framing policy: use the padded mask box only if at least
one image axis would retain less than 80% of its original extent. Otherwise
keep full-frame analysis. This fixed, round cutoff avoids changing the framing
of nearly page-filling captures; it is not fitted by a threshold sweep. Use
four-view consensus, falling back to its valid single-view anchor if the mean
folds. If a cropped anchor itself fails, retry the full frame. Neither fallback
proves correct localization or accuracy. Freeze this rule before opening the
0001 sparse scores. Retain the original five variants unchanged in reports.

Also compare DocScanner-L as a separately licensed, non-commercial research
comparator, not a permissively licensed production dependency. Retain both its
dense coordinates and a fixed 45x31 endpoint projection (same low-frequency
coordinate representation as UVDoc). This diagnoses dense local fold noise;
both variants must keep rejected cases and their penalties. Do not tune the
projection lattice or the network on confirmation results. No source texture
restoration or model-generated RGB is allowed.

The 80%-axis rule did not separate the useful native framing from ordinary
UVDoc framing: its UVDoc aggregate is unchanged from unconditional mask+flip4.
Retain this negative result, without sweeping its threshold. Before any 0001
scoring, test one more physically motivated gate instead: compare the full-frame
single-view predicted sheet bounding box with the unpadded learned-mask extent.
Only reframe if their intersection-over-union is below a fixed 0.75. Gross
localization disagreement warrants re-analysis; agreement does not prove a
correct interior warp. Reuse the full-frame anchor on the no-crop branch and
keep the same positive-Jacobian fallbacks. This is not reference-dependent
method selection or a calibrated confidence score. Freeze this final framing
policy now; do not optimize either framing gate on confirmation scores.

Final pre-confirmation deployment decision: both proposed gates produced the
same UVDoc aggregate as unconditional mask+flip4; neither protected its tail.
Do not advertise either gate as a reliable automatic selector or pay the extra
anchor forward in the production CLI. Keep both as recorded research variants.
CLI `framed` therefore uses the simpler explicit mask+flip4 option with the
same validity fallbacks; `balanced` remains full-frame. Boundary refinement is
opt-in because its aggregate improvement still includes individual regressions.
All these decisions precede the first 0001 score read; confirmation will not
be used to adjust the model, framing thresholds or refinement configuration.

The v1 full-frame UVDoc baseline and all its saved evidence remain untouched.
Current source-photo-node errors on the previously used 50-image UVDoc set:
5.266 px median / 13.512 px p95. This set and the three native development
compositions are **not a fresh holdout**. Model weights may overlap their
geometries. They are regression/development diagnostics, not a source of new
generalization claims.

First, run predefined no-training hypotheses: horizontal/vertical-reflection
consensus (four views), all D4 views (eight views) with mean/median coordinates,
and composition of a second residual UVDoc pass (half/full). All domain gauges
in inference are resolved against the original predicted map, never a label.
Rejected/unsupported maps are retained with penalties. Record every hypothesis,
including regressions; do not report only the winning image/method combinations.

In parallel, find a stronger published geometry-only model and an independent
real-photo source. Pin software and weights, inspect licenses, use source RGB
and no label-dependent framing/orientation. Select sensible configurations on
development evidence; then freeze them before scoring a new real-photo check.
Record the split before inspecting method scores. Public sets used by the
original model paper are reproduction evidence, not newly independent model
holdouts. Do not pretend dense ground-truth geometry exists where there is only
a flat scan; distinguish geometry, image registration and OCR measurements.

Keep output rendering separate: inference may use resized/rectified *analysis*
images, but the final output samples the original EXIF-oriented captured RGB
once from the composed coordinate map. No appearance restoration, generative
RGB, labels, page dimensions or camera parameters in ordinary inference.

A practical plateau means multiple distinct justified changes have been run
and their gains/tails/costs compared, not that a global optimum is proven.
If inference tricks bring only modest gains, test a genuinely different model
or geometric formulation instead of endlessly fitting this benchmark.

## Locked next comparison, before WarpDoc scores

Five variants: v1 full-frame UVDoc; four-view axis-reflection consensus;
MBD-predicted foreground bounding box plus5% context (one UVDoc view); that
framing plus four-view consensus; and official DocRes dewarping-only with MBD.
The5% context is carried over from the initial development framing method,
not tuned on WarpDoc. DocRes uses its published preprocessing, 15 geometry
blurs and index/256 coordinate convention; OpenCV half-pixel map resizing is
explicitly represented, rather than silently borrowing UVDoc's endpoint rule.

Official WarpDoc member selection is fixed at0000/0001 in each of six categories
(`curved,fold,incomplete,perspective,random,rotate`). All twelve photos are
inferred and saved with no reference access. Only0000 scores are examined for
development first, then0001 scores are run separately without modifying these
variants. They are distinct captures in a public model-paper benchmark, not
necessarily distinct source documents or unknown model-training images.

WarpDoc's sparse metric is deliberately a separate proxy, not native dense
mapping error: common mutual-ratio SIFT matches are obtained once from original
photo/reference, with no method-dependent outlier filtering. Predicted maps are
numerically inverted and replay-checked; a global affine gauge is fitted on
half the matches, and all other matches (including unsupported points) are
scored. Rejected/unsupported points receive one reference-image diagonal. False
feature matches and repeated text can remain; never label these points measured
ground truth or compare their units to UVDoc's measured grid-node px.
