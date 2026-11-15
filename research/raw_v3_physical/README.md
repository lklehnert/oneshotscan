# Raw-v3 observed line-bundle experiment: negative regression result

**This is not an improvement release. Do not integrate this candidate into the
production scanner.** It can correct synthetic interior curvature, but found no
confident correction in the consumed development captures. In particular, it
does **not** repair the user-reported WarpDoc `fold-0001` deformation.

## Distinct hypothesis, fixed before scoring

The historical learned tangent/Poisson, learned line-conditioned residual and
generalized-cylinder approaches were inspected first. This candidate instead
tracks dark-ink density ridges directly in analysis RGB, jointly fits a small
12-coefficient smooth displacement field per supported material axis, eliminates
each line's nuisance intercept/slope, and requires prediction of curvature on
held-out **whole lines in the same image**. This internal image-confidence test
is not independent validation. No camera, page dimensions, OCR reconstruction,
flat references, learned line detector or appearance correction enters inference.

Unlike the earlier narrow boundary refiner, this field acts in the **interior**
and can use either/both orthogonal line families. It preserves all four chart
boundaries exactly. Coordinate corrections are inverted/composed before the
original source photograph is sampled once for each deliverable rendering.
Confidence failure gives exact coordinate identity. Jacobian, chart-trust and
source-support guards are retained. The complete fixed design is
`docs/raw-v3-physical-protocol.md`; implementation is `line_bundle.py`.

All 65 balanced maps were frozen before any new reference access. Following the
parent's specific request, an additional **unchanged-config** framed map for
`fold-0001` was separately frozen before any scores. The parent/user did not
specify one gallery column, so both balanced and framed are disclosed, with no
per-image method selection. See `fold_protocol.md` and `fold_diagnostic.py`.
Prediction code/config did not change after freezing; later additions are tests,
audit and reporting only. No threshold was relaxed to force a visible change.

## All-65 regression results

The inputs are frozen v2 **balanced** maps, not the earlier v1 maps. Every valid
map was returned **exactly unchanged**: 50 UVDoc + 3 native + 11 WarpDoc maps.
WarpDoc `rotate-0001` has no archived balanced map; it was persisted as an
explicit retained rejection, not replaced by another method or dropped.

**Historical scoring convention, not fixed-native-chart performance:** the
already-completed UVDoc50 and native3 dense scorers selected a quarter turn by
minimizing the baseline's median error against that capture's reference, then
used that **same baseline-selected C4 gauge** for both frozen arms. This is
reference-dependent orientation selection in the historical metric, not a
reference-free image-space convention or inferred reading orientation. The
per-capture choice is recorded as `metric_only_shared_C4_turns` in the report.
These numbers are **not numerically interchangeable** with the parent's new
fixed-native-chart neural-development scores or a separately predeclared
corner-only convention. No frozen output map was changed by scoring.

WarpDoc (including the local fold diagnostic) used **no C4 minimum search**:
one common ordinary-photo/reference SIFT set, a calibration-only affine gauge
for each arm, and all held-out match residuals/unsupported penalties. This is
still a reference-assisted sparse metric, never prediction input. All outcomes
below remain the original archived outcomes; this clarification does not
rescore, relabel, or rewrite them. No new reference-dependent gauge selection
is being run or implemented in response to the later scoring review.

| Data / scoring frame | Queries | Baseline median | Candidate median | Baseline p95 | Candidate p95 |
|---|---:|---:|---:|---:|---:|
| UVDoc50, native source pixels, 45×31 nodes | 69,750 | 4.687623363 | 4.687623363 | 13.153307057 | 13.153307057 |
| Native3, composed-source pixels, 89×61 nodes | 16,287 | 186.445303865 | 186.445303865 | 433.728654415 | 433.728654415 |
| WarpDoc12, noisy held-out common-SIFT residual / reference diagonal | 565 | 0.004429054 | 0.004429054 | 0.014949948 | 0.014949948 |

Maxima are unchanged: 38.503036263 source px, 542.597620857 composed-source px,
and 1.0 reference diagonal respectively. **No measured improvement or regression
was introduced**, because all valid maps are identical. The large native3
balanced errors reproduce the archived v2 per-capture scores exactly; they are
not an improvement or an error introduced by this candidate.

All 12 WarpDoc captures remain in the report, but only **9 have nonempty held-out
proxy queries**. `perspective-0000`, `perspective-0001` and rejected `rotate-0001`
have no such queries, so their metrics are undefined, not zero. Unsupported
existing queries receive one-diagonal penalties; a capture with no feature
matches cannot receive an invented geometric score. Do not confuse this sparse
proxy with dense geometry, coverage certification or an independent holdout.
All 65 captures were already consumed development/regression data.

Refinement-only CPU median/p95: UVDoc 0.385/0.528 s, native 0.321/0.355 s,
WarpDoc 0.552/0.642 s, excluding source loading/preview encoding. Across 128 valid
axis hypotheses, 98 failed whole-line cross-fit, 15 lacked tracks, 13 were already
sufficiently straight and 2 lacked spatial coverage. None passed all gates.

## Explicit fold-0001 failure and spatial diagnostics

Both balanced+physical and framed+physical are **exactly their corresponding
baselines**. Thus the reported visible local deformation necessarily remains;
these results must not be presented as having fixed that example.

- Balanced horizontal ridge tracks: 41, baseline curvature RMS 2.447 analysis px;
  cross-fit reductions only 12.15% / 7.32%, with median per-line gains
  0.051 / 0.029 analysis px (required: both ≥20% and ≥0.15 px).
- Framed horizontal ridge tracks: 48, baseline RMS 1.852 analysis px;
  cross-fit reductions 0.25% / **−0.96%**, gains 0.009 / 0.030 px.
- The orthogonal hypotheses also failed. Smooth shared curvature is not
  reliably identified; these diagnostics do not distinguish false ridge
  association, intended layout or non-smooth crease deformation.

One common SIFT set has 368 matches, split into 184 calibration and 184 held-out
matches. Balanced median/p95 is 0.003724098 / 0.012793681 diagonals; framed is
0.002294620 / 0.007778689. Candidate numbers are exactly equal to each baseline.
Framed's maximum is **worse** (0.043058289 vs 0.024071591), despite its better
pooled median. These are noisy correspondence residuals after an affine gauge,
not a visual-quality verdict or dense crease truth.

Fixed 3×3 tiles use the framed baseline's material coordinates to assign the
**same source matches to every arm**. Numbers below are median / p95 in
**percent of reference diagonal**; candidate values are identical.

| Tile (row,column) | Held-out matches | Balanced | Framed |
|---|---:|---:|---:|
| (0,0) | 0 | undefined | undefined |
| (0,1) | 4 | 2.1872 / 2.3776 | 0.1458 / 3.6822 |
| (0,2) | 26 | 0.3756 / 1.4446 | 0.2493 / 1.1620 |
| (1,0) | 26 | 0.6162 / 1.2932 | 0.3513 / 0.7781 |
| (1,1) | 14 | 0.4074 / 1.2051 | 0.1739 / 0.7746 |
| (1,2) | 15 | 0.2209 / 0.8614 | 0.2028 / 0.4466 |
| (2,0) | 30 | 0.4032 / 0.8207 | 0.1869 / 0.8536 |
| (2,1) | 59 | 0.3567 / 0.8848 | 0.2327 / 0.4134 |
| (2,2) | 10 | 0.2556 / 0.9554 | 0.2222 / 0.2710 |

The top-left tile is unmeasured; the top-middle tile has only four held-out
matches and an outlier-sensitive p95. Sparse matches cannot establish complete
page or crease accuracy. No match was removed based on a method's residual.

Generated diagnostic artifacts under `artifacts/raw-v3-physical/fold-framed/`:

- `local-report.json`, `local-errors.npz`: all spatial residuals/indices and counts.
- `four-arm-full-contact-sheet.png`: both baselines and both physical candidates.
- `four-arm-interior-contact-sheet.png`: fixed u=[0.15,0.85], v=[0.25,0.75] crops.
- `observed-line-contact-sheet.png`: actual ridge-track overlays on both baselines.
- `*-interior-original-sample.png`: individual direct-original-RGB diagnostic crops.

The crops were not selected from errors. Contact sheets/overlays are annotated
diagnostic views, not scanner outputs. Their generation is not claimed to be
a completed human/native-image visual inspection.

## Verification and recommendation

There are **27 focused physical tests**; the final physical + previous boundary
+ raw-scan compatibility run passed **70 tests in 21.04 s**. Fixtures exercise
known horizontal/vertical interior deformation, straight/noisy/sparse fallback,
whole-line inconsistency, monotone inversion, boundary preservation, excessive
curvature, independent support/Jacobian guards, no input mutation, original-pixel
replay and freeze-before-reference contracts. Synthetic fixtures are not proof
of realistic text-line detection or real-photo accuracy.

`audit.py` rechecked all frozen hashes, raw-input map equality, exact fallback,
positive valid-map determinants (minimum 292.438686 source px²), ratio 1.0, no
support loss, and unchanged boundaries. Both additional framed previews replay
from the untouched original RGB with **zero uint8 pixel difference**. Syntax
and whitespace checks passed. Environment: Python 3.12.16, NumPy 1.26.4, SciPy
1.14.1, OpenCV 4.10.0; CPU only, no installs/downloads/GPU jobs/production edits.

**Recommendation:** retain as a reproducible failed hypothesis, not an opt-in
feature advertised as a fix. It adds compute but no useful correction here.
Do not use pooled SIFT or threshold relaxation on the named example to claim
progress. It inherits boundary/frame/spacing errors and cannot infer arbitrary
folds or intended print geometry from sparse line evidence. Overall v3 learning,
other comparisons and production decisions remain the parent's separate work.

## Reproduce, preserving freeze order

The commands below document the **historical** experiment and its historical
dense C4 scorer. They are not a new-comparison protocol and must not be used to
work around the later restriction on new per-label orientation selection. Any
new fixed-convention comparison is separate parent-owned work; its results
must not silently replace this archive.

From the repository root with the existing assets/dependencies, use fresh
output directories:

```sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:.
export TMPDIR=/home/zentrale/scan-tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHON=/home/zentrale/scan-venv/bin/python
MAIN=artifacts/raw-v3-physical/reproduce-main
FOLD=artifacts/raw-v3-physical/reproduce-fold
"$PYTHON" scripts/probe_raw_v3_physical.py freeze --output "$MAIN"
"$PYTHON" -m research.raw_v3_physical.fold_diagnostic freeze --main "$MAIN" --output "$FOLD"
"$PYTHON" scripts/probe_raw_v3_physical.py score --output "$MAIN"
"$PYTHON" -m research.raw_v3_physical.fold_diagnostic analyze --main "$MAIN" --output "$FOLD"
"$PYTHON" -m research.raw_v3_physical.audit --main "$MAIN" --fold "$FOLD" \
  --output artifacts/raw-v3-physical/reproduce-audit.json
"$PYTHON" -m pytest tests/test_raw_v3_physical.py -q -p no:cacheprovider \
  --basetemp artifacts/raw-v3-physical/reproduce-tests
```

Authoritative run artifacts: `probe/{freeze.json,protocol.json,predictions.json,
report.json,predictions/,errors/}`, `fold-framed/{freeze.json,maps.npz,
local-report.json}`, `audit.json`, `freeze.log`, `score.log`, `fold-freeze.log`,
`fold-analysis.log`, `compatibility-tests.log`, all under
`artifacts/raw-v3-physical/`. `freeze-preflight.log` preserves the initial missing
map discovery; the final run retains that failure explicitly. Reports refuse
overwrite and edited prediction source invalidates its frozen receipt.
