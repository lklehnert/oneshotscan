# V4: predicting a separate illumination field

**Research milestone, not a new default.** The model sees the original EXIF-oriented
photo and V4's predicted paper mask. It predicts a relative RGB attenuation field,
not a new image of the document. The localized V4 warp still samples the original
photo once. A separate operation transports only the estimated field through the
same backward map and applies it to the raw scan in linear RGB.

This differs from making the page uniformly white: dark paper, printed gradients,
and ink are part of the document. The single-photo ambiguity is real (one image can
be explained by a dark stripe in the print or a shadow of the same shape); context
helps only when it contains relevant evidence. The field is therefore an estimate
relative to a reference level, not a measurement of the light in physical units.

[Evaluation protocol](raw-v4-intrinsic-protocol.md) ·
[Per-case reports and training logs](data/raw-v4-intrinsic/) ·
[Example comparisons](examples/raw-v4-intrinsic/)

## First learned model

RTX 2080; 1,536 procedural training scenes and 144 validation scenes, generated
with distinct seeds and no paired benchmark photos. Square analysis raster at
192 px, width 24, 1,500 optimizer steps per arm. The full-photo arm also saw
masked-only inputs in every fifth training batch. Validation selected step 1500
for full-photo and step 1400 for masked-only (field log-MAE .09172 and .08891).

```sh
PYTHONPATH=src:. python -m scripts.train_raw_v4_intrinsic \
  --output artifacts/raw-v4-intrinsic/train-v1 --steps 1500
```

### RGB MAE, lower is better

Equal weight per case. The UVDoc target is an sRGB blank-replay proxy, not
ground-truth physical reflectance. Jung and Kligler are already aligned images;
the 28 Kligler observations come from just three documents. The analytic
procedural holdout has 96 new scenes at 256 px; it tests controlled illumination,
not true 3D folds. External paired test images are not redistributed.

| Split | Raw | Bounded classical | Relative RGB gated | Learned full photo | Same, context hidden | Learned masked-only | Full photo + white exposure |
|---|---:|---:|---:|---:|---:|---:|---:|
| UVDoc (50) | .26895 | **.05230** | .17280 | .14640 | .14837 | .15492 | .13248 |
| Jung (20) | .21443 | .09186 | .12243 | .10219 | .10219 | .10747 | **.07940** |
| Kligler (28) | .15240 | .25795 | **.09239** | .09925 | .09925 | .09431 | .20081 |
| Analytic procedural (96) | .11875 | .10215 | .05815 | **.03439** | .03470 | .03466 | .07754 |

- **No cross-dataset winner.** On Jung, classical (.08941 overall) performs better
  in shadow than learned with white exposure (.07934 vs .08441); the latter has
  better foreground (.08553 vs .12189). On Kligler, the learned relative field
  handles darkness conservatively: clean replay MAE .00077 vs .01123 for gated
  relative RGB, but shadow MAE .21228 vs .17706. White exposure harms Kligler
  (clean replay .22452); it is an evaluation arm only, not used in the CLI.
- **Context is not a general remedy.** On UVDoc it helped the same network slightly
  in absolute RGB but hurt exposure-aligned MAE (.09136 vs .08896 masked at test
  time; bounded classical .04835). Thus the UVDoc gap is not just white balance.
  Jung and Kligler have full-rectangle masks, so the ablation isn't an independent
  test of surrounding light on those datasets.
- **Mixed effects vs isolated creases.** On the new analytic mixtures of all
  three effects, full-photo RGB MAE was .04598 versus .07422 for gated relative
  RGB, .09561 for bounded classical and .24614 raw. On isolated creases the same
  model was indistinguishable from raw at .02287. It likewise left the printed
  stripe negatives alone (.00531). This is insufficient evidence for handling
  creases: the network can avoid damage by doing nothing. The surface-normal
  renderer and region-weighted training in this milestone are follow-up recipes,
  not results from that first trained model.

The [archived mixed scene](examples/raw-v4-intrinsic/mixed-internal-01.png)
shows a controlled improvement (.29315 raw to .07496 with full-photo input),
but is not a substitute for the real cases. On
[UVDoc 00015](examples/raw-v4-intrinsic/uvdoc-00015.png), the learned field
actually increases error relative to raw (.21392 vs .19308); bounded classical
achieves .06264. On [WarpDoc fold-0001](examples/raw-v4-intrinsic/fold-0001.png)
there is no matched photometric reference, so the panels are qualitative only.

## Experimental pipeline

```sh
PYTHONPATH=src:. python -m scripts.scan_raw_v4_pipeline \
  --image photo.jpg --output scan-v4-intrinsic --device cuda \
  --light intrinsic-experimental \
  --light-weights artifacts/raw-v4-intrinsic/train-v1/context/best.pt
```

Besides `scan.png`, `valid.png`, `backward-map.npz`, and `corrected.png`, this
produces a light-only preview (`illumination.png`) and `illumination.npz` (schema 1):

- `requested_transmission`: H×W×3 relative linear-RGB transmission after the
  weak-field suppression and gain cap. 1 is no attenuation.
- `applied_transmission`: H×W×3 reciprocal of the actual gain, accounting for
  shared per-pixel highlight headroom. Before 8-bit quantization,
  `linear(corrected) * applied_transmission ≈ linear(raw)`.
- `support`: H×W Boolean intersection of photo coverage and predicted paper.
  Transmission outside it is unknown, represented by 1 in the arrays and magenta
  in the preview. `valid.png` still describes physical photo support alone.

No recovery of clipped, covered or unobserved detail is implied. `pipeline.json`
records the checkpoint hash, whether context was used, and the field units.
