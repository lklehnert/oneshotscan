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
