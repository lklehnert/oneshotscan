# Raw Scanner V4: measuring narrow creases and mixed lighting

The geometry and original RGB sample are fixed throughout. A lighting method
may only change the multiplicative field applied to that sample. A low error
on white paper alone is not a pass: print, colored materials, and clean
replays are separate checks.

## Differential relighting on real photographs

We imposed four known multiplicative fields on each of twelve original
WarpDoc photos, including the photographed surroundings. Both versions use
the same V4 backward map and paper support. Below is mean absolute sRGB
difference between the scan of the original and the scan of the relit input
after applying the same correction method to each. The crease columns use
the narrow center of the injected band; the other columns use the full
eligible page (all values on [0,1]).

| Method | Step | Gradient | Crease | Mixed | Crease center | Mixed crease center |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw | .13181 | .08510 | .01515 | .20233 | .11878 | .23245 |
| Classical | .00216 | .00115 | .00137 | .00414 | .00913 | .00840 |
| Bounded classical | .01218 | .00437 | .00221 | .02575 | .01596 | .02960 |
| v1 context | .04064 | .04779 | .01545 | .05049 | — | .07974 |
| v2 paired | .04454 | .04694 | .01714 | .05462 | — | — |
| v4 relight + detail | .03975 | .06318 | .00991 | .08436 | .05846 | — |

A method can miscorrect both inputs in the same way and score well here.
The classical result is evidence that the method responds to the injected
field, not that an absolute white-paper assumption is correct. On the real
Kligler pairs that assumption gives .24552 RGB MAE vs .08594 for v2 paired.
The [full differential report](data/raw-v4-light-detail/differential.json)
also records the field error and the change on unshaded areas. Focusing on
whole-page error would understate the predicted fields' failures on creases.

## Original-photo check without injecting light

The [paper-flatness report](data/raw-v4-light-detail/warpdoc-paper-flatness.json)
contains four WarpDoc cases that pass an independent alignment and area gate.
Digital white regions define the scoring area, not reference RGB. On those
regions the mean per-page p90–p10 log-luminance spread is .373 raw, .105 for
relative RGB gated, .153 for v4 relight + detail, .043 for bounded classical,
and .034 for classical. The corresponding median sRGB is .810 raw vs .964
bounded classical. The latter changes paper brightness as well as the
spatial profile. This check does not establish correct print color or tone,
and eight of the twelve pages cannot be scored this way.

## Exposure-preserving training experiments

Replacing the v2 recipe's extra training samples with procedurally relit
real print did not beat v2: v4 relight scores .08744 on
[Kligler](data/raw-v4-light-detail/relight-kligler.json) and .11081 on
[Jung](data/raw-v4-light-detail/relight-jung.json), versus .08594 and .10094
for v2. Kligler's clean replay also changes (.01170 vs effectively zero).

For a different source of supervision, sample 96 photographed blank sheets
from UVDoc sessions 00–07 and 24 from sessions 08 and 10 for selection. The
UVDoc50 test sessions (09 and 11) are excluded. For each interior paper
region, use its channelwise 95th percentile as a relative light reference.
Render known print multiplicatively inside the photographed sheet while
keeping the original surroundings. The resulting samples have real blank
capture structure, but their print and absolute reflectance are not measured.
The [acquisition receipt](data/raw-v4-light-detail/uvdoc-blank-training-manifest.json)
pins per-member hashes from the official archive. The V6 capture recipe
uses 768 training replays and 96 selection replays, separate from the paired
and procedural subsets. Step 1400 minimized the
[selection criterion](data/raw-v4-light-detail/train-capture.jsonl) at
.15864; this is not a test result. The separate V5 384-pixel detail arm keeps
v2 frozen and uses compact GPU staging so the high-resolution data are not
also retained in guest RAM. Its [selection log](data/raw-v4-light-detail/train-detail.jsonl)
shows a drop in detail-weighted log error from .48943 to .37106 on held-out
real training documents and from .52883 to .37739 on the held-out simulator
at the selected step 1600. The overall simulator error increases slightly
(.16480 to .16665). These are selection measurements, not a reason to
replace the current pipeline.

```sh
export PYTHONPATH=src:.
root=artifacts/raw-v4-intrinsic
python -m scripts.fetch_raw_v4_blank_captures --output data/raw-v4-blank-training
python -m scripts.adapt_raw_v4_intrinsic --recipe capture \
  --captures data/raw-v4-blank-training --initial "$root/train-v2-paired/best.pt" \
  --output "$root/train-v6-capture"
python -m scripts.train_raw_v4_intrinsic_detail \
  --initial "$root/train-v2-paired/best.pt" --output "$root/train-v5-detail-compact"
```

These commands need h5py for acquisition and CUDA for training. We publish
the metrics and input receipts, not images from external real-pair archives
or models derived from them.

### Held-out results: more detail is not enough

| Test set (sRGB MAE) | v2 paired | v5 high-resolution head | v6 capture replay |
| --- | ---: | ---: | ---: |
| Kligler, 28 real pairs | .08594 | .08504 | .09302 |
| Jung, 20 real pairs | .10094 | .10701 | .10652 |
| Procedural, 96 | .03291 | .03803 | .04243 |
| Surface stress, 96 | .07390 | .06976 | .05520 |
| Mixed stress, 192 | .04142 | .04296 | .04822 |
| Mixed stress, only internal step + gradient + crease | .06901 | .07618 | .14338 |

V5 changes Kligler's clean replays by about .00001 MAE, but fails to
transfer its small improvement to Jung. V6 improves surface stress,
but the raw scan still has lower *exposure-aligned* error on those surfaces
(.03129 vs .04666), and V6 leaves more shadow on the internal three-way mix.
Neither is a general upgrade. The [compact report](data/raw-v4-light-detail/capture-resolution-summary.json)
includes checkpoint hashes, per-profile numbers, p95 and named regressions.
On UVDoc50, v2, v5 and v6 score .14723, .15725 and .16153 respectively,
versus .05230 for bounded classical. V6 improves the exposure-aligned score
over v2 (.08873 vs .09336), not the absolute score. The UVDoc target is a
composition using a blank capture, not a measurement of physical reflectance.
The [archive report](data/raw-v4-light-detail/capture-resolution-archive-summary.json)
does not rank the twelve original WarpDoc photos by RGB error: there is no
registered reflectance measurement for those photos.

### Crease tracing and exposure-anchored fusion

The opt-in evaluation arm `--refine-crease` searches for tapered valleys
along eight orientations after applying the learned gain. It closes along
the trace (to suppress text crossings), not across it, and estimates the
central deficit relative to the two flanks. On the differential WarpDoc test,
the v2 RGB error on crease centers moves from .10839 to .10281 (isolated)
and .08329 to .07972 (mixed), still far above classical. On Jung it reduces
RGB MAE .10094 → .09964 but increases foreground (.08447 → .08634) and clean
error (.01514 → .02314). On Kligler it increases both test and clean error;
the p95 test error rises from .11981 to .12831. A directional filter is not
enough to distinguish creases from print. See the [report](data/raw-v4-light-detail/directional-summary.json).

`--fuse-anchor` tests adding envelope-derived luminance detail or full spatial
structure to the source-photo prior. It estimates exposure from the bright
paper *as predicted by that prior*, not by setting the page to white. It
limits extrapolation away from samples that have consistent paper chroma.
An isolated printed gray band can still look like a shadow. The unit tests
cover warm paper under mixed attenuation and identity on flat tint, not
generalization. Neither of these research flags changes the live pipeline.

The `anchored-budget` arm redistributes the prior's mean log gain instead of
letting the envelope change that mean. A scalar offset solves a constrained
balance on the active paper support; gains may not fall below one, and the
offset does not alter prior chroma. The conserved budget is before rendering:
headroom and gain limits can change the mean of the applied field.

| Test set (sRGB MAE) | v2 | Anchored spatial | Anchored budget |
| --- | ---: | ---: | ---: |
| Kligler, 28 real pairs | .08594 | .07168 | — |
| Jung, 20 real pairs | .10094 | .09653 | .10113 |
| Mixed stress, 192 | .04142 | .04170 | .03989 |
| Internal step + gradient + crease | .06901 | .07693 | .06389 |
| Shared step + gradient + crease | .06755 | .08423 | .06289 |
| Matched materials, no lighting change | .13500 | .13446 | .13642 |

On internal mixed lighting, the budget arm reduces the exposure-aligned
MAE from .04231 to .01861. The same arm does not recover the clean
matched-materials case (raw error is zero). Spatial fusion improves both
sets of real shadowed pairs but increases clean-replay changes, from near
zero to .01325 on Kligler and from .01514 to .04747 on Jung. Clean Jung
foreground error also increases for the budget arm (.01595 to .02023), even
though overall clean error falls slightly. See [per-profile and p95 results](data/raw-v4-light-detail/anchor-summary.json).
The separate `anchored-gated` experiment requires prior evidence for added
gain and allows less borrowing far from the prior shadow. It is not a live
mode or a claim that ambiguous materials can be identified.

### Does the original photo's surroundings help?

`scripts.evaluate_raw_v4_context_counterfactual` uses the same twelve real
WarpDoc photos, four known attenuation profiles, and the same V4 grids. It
compares applying the profile everywhere, applying it only to the page and
a small collar, masking the context at inference, and changing only the
exterior. The evaluator asserts that the relevant pairs have identical
bilinear page samples. Each change is scored against that arm's own unrelit
output. This is a response test, not a claim about the physically correct
light on the unrelit photograph.

| Injection | Shared | Page/collar only | Masked | Exterior only |
| --- | ---: | ---: | ---: | ---: |
| Hard edge | .04454 | .04428 | .03846 | .00976 |
| Gradient | .04694 | .04412 | .04221 | .01056 |
| Crease | .01714 | .01710 | .01725 | .00015 |
| Mixed | .05462 | .05700 | .05878 | .01241 |

Shared context helps the full-page mixed score, but the unchanged part of
those pages moves more than with the masked input (.05141 vs .02659). It
also increases gradient error. On the crease center, context beats masking
(.11494 vs .12660), but virtually the same improvement occurs when the
applied crease doesn't extend beyond the page/collar (.11468). Exterior-only
change ought to give zero in this experiment; the nonzero results measure
spillover into the page, not a gain from observing the surroundings. The
[counterfactual summary](data/raw-v4-light-detail/context-counterfactual-summary.json)
contains per-profile worst cases and field errors.

```sh
PYTHONPATH=src:. python -m scripts.evaluate_raw_v4_context_counterfactual \
  --device cpu --weights artifacts/raw-v4-intrinsic/train-v2-paired/best.pt \
  --labels paired --output artifacts/raw-v4-intrinsic/eval-context-counterfactual
```

### Learned response to changes on the same print

The next learned arm `--equivariance` adds a relative loss on the *same* real
training photograph under known extra attenuation, including clean replays.
The base image still supplies absolute/clean supervision. The fine head must
change its gain by the injected step, gradient, crease, or mixture, without
changing its prediction where no extra light was removed. Validation uses a
separate seed and held-out training documents. The real paired crops used for
this loss do not contain room context; the other simulator examples do.
The second view is cached in host RAM, and only the active patches or
validation batches are sent to CUDA. Keeping both views resident exceeded
the 8 GiB GPU's available memory.

```sh
root=artifacts/raw-v4-intrinsic
PYTHONPATH=src:. python -m scripts.train_raw_v4_intrinsic_detail --equivariance \
  --initial "$root/train-v2-paired/best.pt" --output "$root/train-v7-equivariance-host-cache"
```

The V7 detail checkpoint selected step 1800. The held-out replay log-gain
delta MAE falls from .09584 to .07218 (.20385 → .14467 on changed pixels),
but the latter is not an absolute reflectance score. On held-out real pairs:

| sRGB MAE | V2 | V2 gated anchor | V7 | V7 gated anchor |
| --- | ---: | ---: | ---: | ---: |
| Kligler | .08594 | .07229 | .07437 | .07052 |
| Jung | .10094 | .09833 | .10949 | .10103 |
| Jung, clean replay | .01514 | .01427 | .01476 | .01725 |
| Worst Kligler, `natiCHW02_08` | .15905 | .17538 | .16178 | .17919 |
| Worst Jung, `rect_6` | .31638 | .31789 | .28647 | .29257 |

Gating keeps Kligler clean changes small, but it does not improve the worst
Kligler case. Absolute Jung error for V7 rises even as its exposure-aligned
error drops (.06506 → .05946). All four learned arms above introduce no new
saturation in these pair tests. V2 gated fusion worsens RGB error on the
synthetic internal mix (.06901 → .07757) and the shared mix (.06755 → .08667),
where the budget-locked arm instead scores .06389 and .06289. On UVDoc50,
V2 gated fusion scores .14628 overall and .09347 on foreground, versus
.05230 and .06504 for bounded classical. See the
[gated fusion results](data/raw-v4-light-detail/gated-anchor-summary.json).

On the original WarpDoc geometries with *injected* illumination, the isolated
crease-center RGB error falls from .10839 (V2) to .08030 (V7) or .05038
(V7 with gating); bounded classical already scores .01596. On the mixture,
full-page error rises from .05462 (V2) to .06431 (V7). Gated V7 scores .05382,
versus .04670 for budget-locked V2 or .02575 for bounded classical. When a
digital reference is used only to select white paper on four registered
WarpDoc pages, V7 with the budget lock reduces the average log-lightness
spread from .37278 (raw) to .18364; bounded classical gives .04255 but moves
median paper sRGB from .81018 to .96400. Neither test measures absolute
physical reflectance. See the [V7 summary](data/raw-v4-light-detail/equivariance-summary.json)
and [white-zone receipt](data/raw-v4-light-detail/anchored-flatness-summary.json).

### Interpret the worst cases before changing the exposure rule

An attenuation-only renderer cannot darken pixels. Its channelwise sRGB
MAE to a paired reference is at least `mean(max(raw - reference, 0))`, even
with an oracle that knows the reference. On Kligler this lower bound averages
.01263 (.00185 in shadow, .01735 outside), but reaches **.11609** on
`natiCHW02_08`, where two thirds of the pixels exceed the reference by more
than .025 in all three channels. On Jung the average bound is only .00115;
it cannot explain the large residual in `rect_6`. These are constraints on
matching the reference RGB, not evidence that the brighter observations
are physically wrong. Exposure differences, registration and highlights can
all contribute. The [bounds receipt](data/raw-v4-light-detail/brightening-bound-summary.json)
records the source reports and individual floors. `--bounds-only` computes
this diagnostic without loading any network or outputting corrected RGB.

Generate full-page and matched worst-region crops for local inspection, with
the same crop for every arm. Select cases explicitly, because a crop selected
for one arm need not be the worst region of another:

```sh
root=artifacts/raw-v4-intrinsic
PYTHONPATH=src:. python -m scripts.evaluate_raw_v4_intrinsic Kligler \
  --device cpu --fuse-anchor --audit-only \
  --audit-case natiCHW02_08 --audit-case natiCHW02_06 \
  --weights "$root/train-v2-paired/best.pt" "$root/train-v7-equivariance-host-cache/best.pt" \
  --labels paired equiv --audit-arms learned-paired-anchored-gated learned-paired \
  learned-equiv-anchored-gated bounded-classical --output "$root/inspection-Kligler"
```

The external pair images are not published. The local crops are supplied for
visual review; they do not constitute that review. An `--audit-only` report
describes only its explicitly selected subset.

### Follow-up interventions: change the room or change the print

Two follow-up recipes keep the same network. `--recipe context` adapts the
source prior on procedural and captured-blank replays: changing only the
outside, with a pixel-identical page and collar, should leave the field on
the page unchanged. Shared attenuation should add its known log-depth.
`--recipe material` also adds independently drawn neutral and tinted
two-column print regions, with flat tone and tone gradients. The same linear
RGB reflectance multiplier is applied to both input and target; the correct
illumination stays fixed. The images inside the page change, unlike in the
exterior-only experiment. Separate validation seeds record errors on edited
and untouched portions; none of this augmentation is applied to real test
pairs. These are training hypotheses, not accepted pipelines.

```sh
root=artifacts/raw-v4-intrinsic
for recipe in context material; do
  PYTHONPATH=src:. python -m scripts.adapt_raw_v4_intrinsic --recipe "$recipe" \
    --captures data/raw-v4-blank-training --initial "$root/train-v2-paired/best.pt" \
    --output "$root/train-$recipe"
done
```

## Equivariance transfer and an independent comparator

The [transfer receipt](data/raw-v4-light-detail/equivariance-transfer-summary.json)
extends the V7 evaluation beyond the pairs. On the 192-case mixed stress set,
the mean RGB MAE is .04617 for V7, .04286 with exposure-locked anchors and
.04132 with gated anchors. V2 with exposure-locked anchors remains better
in absolute RGB (.03989), including the page-internal mixed subset
(.06389 vs .08681 for V7 with the same anchors). V7 with gated anchors is
better in exposure-aligned mixed stress error (.01706 vs .01823 for V2 with
exposure-locked anchors). These differences do not support a V7 default.
On UVDoc50 the bounded classical reference is still far ahead on the
composition target (.05230 vs .14628 for V2 gated and .15485 for V7 gated).
The WarpDoc12 scan tests have no RGB target; their field magnitudes are
recorded but are not accuracy scores.

[DocShadow-ONNX-TensorRT v1.0.0](https://github.com/fabio-sim/DocShadow-ONNX-TensorRT/releases/tag/v1.0.0)
provides a public SD7K-trained comparator (not the Jung/Kligler fine-tuned
exports). Use `docshadow_sd7k.onnx`, release asset `123980214`, 120041674
bytes, SHA-256 `8c09b9320a0fb3c53806cdf9cb8410b3706c77caed81f4ec1cb0bf2cbd14b049`.
No checkpoint is redistributed here. This comparison uses ONNX Runtime
1.23.2 CPU, a long edge of at most 512 px and edge padding to stride 16;
it is not a reproduction of the author's full-resolution benchmarks.
The direct arm upsamples the proposed RGB and can change print. The field
arm estimates a smoothed log-ratio, weighting bright samples, then applies
it with our non-darkening renderer to the unchanged benchmark input.

| Real pairs | Raw MAE | DocShadow direct | DocShadow field | Direct / field clean replay | Best prior comparison |
|---|---:|---:|---:|---:|---:|
| Jung20 | .21443 | .14024 | .13572 | .04059 / .01677 | .08941 classical |
| Kligler28 | .15240 | .12432 | .13318 | .04052 / .03479 | .07052 V7 gated |

Both external arms leave a large Jung `rect_6` residual (.29625/.30258),
and the Kligler direct arm's p95 is worse than raw (.20691 vs .20136)
despite its improved mean. See the [pair receipt](data/raw-v4-light-detail/docshadow-summary.json)
for foreground, saturation, aligned-error and worst-case statistics.

```sh
root=artifacts/raw-v4-intrinsic
for split in Jung Kligler; do
  PYTHONPATH=src:. python -m scripts.evaluate_raw_v4_docshadow "$split" \
    --edge 512 --model "$root/third-party-baselines/docshadow_sd7k.onnx" \
    --output "$root/eval-docshadow-safe-512/$split"
done
```

## Inspect the classical baseline from photo to scan

For approximately white paper the bounded classical baseline is now
available without a lighting checkpoint:

```sh
PYTHONPATH=src:. python -m scripts.scan_raw_v4_pipeline \
  --image photo.jpg --output out --light bounded-classical
```

The default geometry is unchanged. `scan.png`, `valid.png` and
`backward-map.npz` are byte-identical to the `classical` lighting arm in a
live WarpDoc fold check. `corrected.png` is separate, as is
`illumination.npz` (schema 1, requested and applied linear RGB transmission,
plus a support mask). The applied field reconstructs the observed scan from
the corrected one up to PNG quantization. This opt-in baseline does not use
photo surroundings and is not a general replacement for the relative methods.
