# Raw-v3 fine-tuning controls: useful diagnosis, not a replacement release

The head-only and full-network controls both completed **2,000 real CUDA
updates** on separate validated RTX 2080 hosts. Better additional-training
development scores did **not** transfer reliably to the consumed regression
captures. These checkpoints are not integrated into the production scanner.
In particular, this experiment does not establish that WarpDoc `fold-0001`
has been repaired.

## Reproducible experiment

The design, data acquisition, identities and leakage limitations are in
[`docs/raw-scanner-v3-protocol.md`](../../docs/raw-scanner-v3-protocol.md).
`data.py` verifies the 512-train/64-development shape/source-family split and
file hashes. The published starting model already used UVDoc_final, so this
development split is **not independent of original pretraining**. Sessions
12/13 stay locked; WarpDoc references never enter training or inference.

The two runs start independently from the same pinned published checkpoint.
Head-only tuning changes 104,067 parameters; full tuning changes 7,898,595.
Both freeze BatchNorm statistics and the auxiliary 3D head. The precise
optimizer, loss, augmentation, fixed evaluation intervals and RNG/checkpoint
rules are recorded before training in the protocol and executable driver.
All geometry is learned in the fixed native chart, without target-dependent
orientation search. No RGB decoder or appearance correction is involved.

```sh
PYTHONPATH=src:. python -m research.raw_v3_learning.fine_tune \
  --mode head --output artifacts/raw-v3-learning/head-v1

PYTHONPATH=src:. python -m research.raw_v3_learning.fine_tune \
  --mode full --output artifacts/raw-v3-learning/full-v1

PYTHONPATH=src:. python scripts/compare_raw_v3_learning.py freeze
PYTHONPATH=src:. python scripts/compare_raw_v3_learning.py score
```

Use an appropriate CUDA-enabled environment for training and the inference
freeze. No CPU fallback is allowed for those actions. The separate reference
scorer is CPU-only. Output directories must be new; completed results are not
silently overwritten. Corpus, model and checkpoint assets remain outside Git.

## Additional-training development outcomes

Each observation below covers all 64 development captures. A single global
checkpoint is selected by mean per-capture median, including the untrained
control and diagonal penalties. It is not chosen separately for regression
images or from their references.

| Checkpoint | Median source px | p95 source px | Selection mean capture-median px |
|---|---:|---:|---:|
| Published starting model, step 0 | 5.875795 | 72.370082 | 16.272845 |
| Head-only, globally selected step 1500 | 5.559357 | 69.290394 | 15.739673 |
| Full-network, globally selected step 2000 | 2.089578 | 6.002781 | 2.429189 |

Neither run rejected a development map at the listed steps. These values are
fixed-native-chart development scores, **not** the historical C4 metric and
not independent-generalization evidence.

Selected checkpoint hashes:

* Head step 1500:
  `851b3847d7fb6dfca6b169ecf8f4ad4fce5126925c787eb0308eb74fc8bbb33b`.
* Full step 2000:
  `1c9d891268b53919c992873259c15457ec97b7fd8e3f2b40c2b93cdefc5390b4`.

`predictor.py` recomputes global selection from every fixed-interval report,
checks the exact source/data/config identities, preserves the production
upstream hash pin, and loads these own checkpoints with `weights_only=True`.
The actual regression freeze recorded no unsafe pickle globals for either
checkpoint.

## Regression outcome: do not promote

All **65 captures and 966 inference artifacts** were frozen and hashed before
the new scorer opened regression labels. The archive is
`artifacts/raw-v3-learning/regression-v1/`; its `freeze.json` records checkpoint
receipts and every inference artifact hash. The separate scorer verifies them
again and writes `scores/report.json` and per-capture arrays.

UVDoc50 below uses all 69,750 queries at the same 45×31 native nodes and the
**same fixed native chart for every arm**, no C4 search. These are newly
recomputed comparisons, not values selected from old historical metric tables.

| Method | Median source px | p95 source px | Rejected captures |
|---|---:|---:|---:|
| Frozen v2 balanced | 4.687623 | 13.153307 | 0 |
| Frozen v2 framed | 4.770169 | 15.214752 | 0 |
| Head fast | 7.050877 | 16.898232 | 0 |
| Head balanced | 5.835999 | 14.007252 | 0 |
| Head framed | 5.932049 | 15.748950 | 0 |
| Full fast | 5.981835 | 26.852714 | 0 |
| Full balanced | 5.724633 | 27.332530 | 0 |
| Full framed | 5.852077 | 43.848761 | 0 |

Thus the impressive full-network development improvement is insufficient for
deployment: it regresses on this other consumed appearance/geometry group.
Domain specialization/forgetting is a plausible explanation, not a proven
causal diagnosis. Neither a more attractive training curve nor one better
named example justifies hiding this regression.

Native3 retains all 16,287 queries at its recorded 89×61 composed-source nodes.
Its fixed-chart errors are large, including the frozen v2 controls (pooled
median 672.673302 for balanced, 502.306572 for framed). This metric penalizes
material quarter-turn disagreement; do **not** compare these numbers to the
historical C4-aligned native table or portray them as newly introduced errors.
Per-capture results remain in the report, rather than being discarded.

Across WarpDoc12, the frozen v2 balanced and head fast/balanced each retain the
`rotate-0001` rejection. The full-network arms produce valid maps there, but
the sparse proxy has no held-out matches for this capture: valid geometry is
not evidence that the localized page or unwarp is correct. Framed arms have no
rejections. Zero-match captures remain explicit and receive no invented score.

## Named failure: WarpDoc fold-0001

The same original-photo/reference matching set has 368 common mutual matches,
184 calibration and 184 held-out queries. All listed maps support those
matches. Errors below are residual/reference-diagonal **sparse proxy** values,
not measured dense geometry or a visual-quality certification.

| Method | Median | p95 | Maximum |
|---|---:|---:|---:|
| Frozen v2 balanced | .003724098 | .012793681 | .024071591 |
| Frozen v2 framed | .002294620 | .007778689 | .043058289 |
| Head fast | .003634665 | .010656774 | .024511821 |
| Head balanced | .003533985 | .011643352 | .023065993 |
| Head framed | .001751483 | .006932376 | .043944745 |
| Full fast | .003362424 | .013189439 | .030595788 |
| Full balanced | .004364152 | .011562457 | .029040215 |
| Full framed | .002752820 | .008281141 | .039967655 |

The head-framed median/p95 improve here, but its maximum is slightly worse and
the broader UVDoc regression is worse. This is **not a sufficient fix**.
Fixed 3×3 spatial memberships come exclusively from the frozen v2 framed map.
The top-left tile has no held-out matches; the upper-middle tile has only four
and retains a large tail. Their full counts and residual distributions are
saved for every arm. No per-reference output/chart/crop selection is made.

The experiment includes original-RGB-only previews for every WarpDoc/native
capture and four predeclared UVDoc captures, with coordinate maps and bounds
validity masks. Preview construction samples the original photograph once;
it does not reconstruct invisible content or certify page segmentation.

## Verification and next hypotheses

The parent executed 15 targeted regression/learning/data tests in 11.35 s,
including no-target-rotation selection, global checkpoint selection, explicit
failure/outside penalties and exact PNG/mask replay from original RGB.
This is not a claim about the entire historical repository test suite.

The separate physical line-bundle experiment was also independently verified
by the parent: 70 tests in 20.06 s and a hash/map/Jacobian/support/RGB-replay
audit. It returns every valid regression map unchanged and does not solve
the named crease; it is likewise not promoted.

A separately frozen native-resolution learned residual experiment is under
investigation. Broader geometry/appearance augmentation and preservation of
the published model's useful behavior are further hypotheses, not completed
improvements. The official Doc3D source remains gated; the user currently
cannot supply it. Do not bypass that gate or pretend the missing corpus was
used.
