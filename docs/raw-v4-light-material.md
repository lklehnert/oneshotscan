# V4 illumination: preserve print without giving up mixed-shadow correction

The V4 map, single bilinear resampling of EXIF-oriented original RGB, and
paper support are held fixed. Learned models predict a separate linear-RGB
relative light field; they do not synthesize document texture. None of the
experiments here changes the live scanner.

## Does training on reflectance interventions protect real page content?

Start from V2 and adapt it for 1,800 steps. Both replay arms use the same
Kligler training groups, analytic images, and captured UVDoc blank-field
replays. `context` adds a differential loss: respond to shared dimming,
but do not react to an exterior-only change behind an untouched page collar.
`material` also dims shaped print regions in both the photo and the target in
linear RGB, so the required light field is unchanged. It adds a supervised
restoration loss and a light-field invariance loss for those edits. Kligler
test documents and the evaluated WarpDoc photos do not enter training;
the development selection criteria differ between the two arms.

On **12 original WarpDoc photos**, test three held-out material edits on each
photo. The pinned V4 map renders the original and edited photos. The comparator
renders the **edited** raw scan with the original photo's inferred field frozen.
All effects below are deviations from that comparator, not errors against
measured reflectance or estimates of image restorability.

| Source-photo arm | RGB error on edit | Absolute field change, mean log gain |
|---|---:|---:|
| V2 | .04383 | .07010 |
| V6 capture replay | .04306 | .05945 |
| Context replay | .04788 | .06620 |
| Material replay | **.02169** | **.03229** |
| Material replay, exterior masked | .02565 | .03588 |

Material replay helps on the neutral panel (.07319 → .02825 changed RGB),
the tinted ramp (.05059 → .03105), and the narrow rule (.00772 → .00576).
The modest benefit from the exterior here is conditional on this model and
intervention. It does not mean the environment resolves arbitrary shadows.
An independent four-way test (`--crossed`) adds the same hard edge, gradient
and crease to the printed and unprinted inputs. It measures response to the
light and erroneous response to print separately, including their overlap.
This distinguishes a safe-looking model that simply ignores both changes
from one that removes light but keeps print.

### Paired and mixed transfer

Normalized sRGB MAE; the values in parentheses are clean replay error on
registered pairs, and exposure-aligned error on the controlled mixed set.
These Kligler and Jung pairs are cropped; they cannot test camera surroundings.

| Arm | Jung 20 | Kligler 28 | Mixed stress 192 |
|---|---:|---:|---:|
| V2 | .10094 (.01514) | .08594 (<.00001) | .04142 (.02510) |
| Context replay | .09384 (.05053) | .08920 (.01037) | .04485 (.02031) |
| Material replay | .10572 (.02140) | .09015 (.01330) | .05156 (.02305) |
| V2 + gated anchors | .09833 (.01427) | .07229 (<.00001) | .04112 (.01871) |
| Context replay + gated anchors | .09296 (.05167) | .07332 (.01145) | .04257 (.01507) |
| Material replay + gated anchors | .09971 (.02244) | .07358 (.01378) | .04521 (.01539) |

Context replay with anchors improves the mixed spatial error, but not absolute
mixed error, clean Jung, or Kligler versus the best earlier arms. Material
replay protects the controlled edits but does not improve the paired means.
Both require a matched capture-only continuation before attributing their
overall results to the added loss rather than the additional training.

## Local crease guard: verify contrast before lifting a dark strip

The directional arm identifies narrow, elongated dark regions with two bright
flanks. The new guard compares low/high quantiles in three parallel strips and
looks for a joint log-luma drop of dark print and bright paper, as expected under
multiplicative shading. If there is insufficient texture, it falls back on the
shape score rather than inventing a contrast measurement.

The guard does **not** solve the mixed failure: V2 → directional → guarded
directional has sRGB MAE `.04142 → .05369 → .05355` on the controlled mixed
set and foreground MAE `.04070 → .07289 → .07245`. Jung changes marginally
(`.10094 → .09964 → .09964`) with a clean penalty (`.01514 → .02292`). Kligler
regresses (`.08594 → .08742 → .08736`). Keep this arm research-only. In
particular, even the quantile test can be fooled by a multiplicative gray print
whose observed edge is identical to a shadow edge.

On the separate differential test on 12 WarpDoc photos, the isolated crease
core is `.10839 → .10281 → .10282`, and the mixed crease core is
`.08329 → .07972 → .07976`. Bounded classical yields `.01596` and `.02960`
on those two comparisons. Differential scores can hide errors common to the
two corrected images; they do not establish correct reflectance.

## Global brightness is a separate decision, not extra shadow correction

Fit a bounded signed scalar log shift on Kligler training groups and select
ridge strength on the two reserved development groups. The fit uses only
source/restored tonal percentiles and field statistics at inference. Weak
predicted attenuation gates the shift to zero. Compare to an unchanged V2
relative result and to a heuristic that targets approximately white paper.

| Convention | Jung MAE / clean | Kligler MAE / clean |
|---|---:|---:|
| V2, no additional shift | .10094 / .01514 | .08594 / <.00001 |
| Fixed white | .08040 / .04975 | .19676 / .22349 |
| Calibrated signed shift | .09836 / .01500 | .07985 / <.00001 |

The signed shift changes Jung `rect_6` from .31638 to .27807 and Kligler
`natiCHW02_08` from .15905 to .15114, while slightly worsening `natiCHW02_06`
(.11843 to .12054). The exposure-aligned means remain essentially unchanged:
this is not a gain in spatial shadow separation. No single exposure convention
is appropriate for both white-paper scans and unknown original paper tones.
The signed adjustment remains separate from the scanner's light-field export.

## Reproduce

With the data and V2 checkpoint from the [original experiment](raw-v4-intrinsic.md)
and [capture replay](raw-v4-light-detail.md), the main research invocations are:

```sh
export PYTHONPATH=src:.
root=artifacts/raw-v4-intrinsic
for recipe in context material; do
  python -m scripts.adapt_raw_v4_intrinsic --recipe "$recipe" \
    --initial "$root/train-v2-paired/best.pt" \
    --captures data/raw-v4-blank-training --output "$root/train-$recipe"
done

python -m scripts.evaluate_raw_v4_context_counterfactual --material-only \
  --weights "$root/train-v2-paired/best.pt" "$root/train-v6-capture/best.pt" \
    "$root/train-context/best.pt" "$root/train-material/best.pt" \
  --labels paired capture context-replay material-replay \
  --output "$root/eval-context-material/material-counterfactual"

python -m scripts.evaluate_raw_v4_exposure \
  --weights "$root/train-v2-paired/best.pt" --output "$root/eval-signed-exposure-v2"
```

Use `scripts.evaluate_raw_v4_intrinsic --fuse-anchor` for the paired and mixed
transfer, and `--verify-crease-contrast` to compare both directional arms.
The compact [transfer results](data/raw-v4-light-detail/material-transfer-summary.json)
and the [material](data/raw-v4-light-detail/material-counterfactual-summary.json),
[crease](data/raw-v4-light-detail/contrast-crease-summary.json) and
[exposure](data/raw-v4-light-detail/signed-exposure-summary.json) results
include per-arm error tails, checkpoint hashes and source-report digests.
No paired dataset images or trained weights are redistributed here.
