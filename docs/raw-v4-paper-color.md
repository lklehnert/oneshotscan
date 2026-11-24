# V4: paper color and residual shading

[UVDoc `00002` in the full gallery](examples/raw-v4-source-light-gallery/images/uvdoc/00002.jpg)
shows a failure of the source-photo models: the top of the page remains dim
and much of the paper remains blue-violet. A model may improve shadow scores
elsewhere without correcting this page. The old classical arm is a serious
baseline on this case.

![Same V4 raster: raw scan, registered-blank proxy and five corrections](examples/raw-v4-paper-color/00002-shadowed.png)

[Same comparison at a common worst-error crop](examples/raw-v4-paper-color/00002-shadowed-detail.png).
The crop location comes from V7 with gated paper anchors. The reference is
the UVDoc registered-blank composition (`clip(0.97 * raw / blank)` in sRGB),
not an independently captured flat scan or a color-chart calibration. This
reported failure is a regression case, not a held-out model-selection case.

| `00002` correction | RGB MAE ↓ | Neutral-paper log-chroma MAE ↓ | Neutral-paper luma MAE ↓ | Colored-print RGB MAE ↓ |
|---|---:|---:|---:|---:|
| Raw | .26014 | .07447 | .26451 | .18831 |
| V7 + gated paper anchors | .10700 | .07631 | .10890 | .07588 |
| V7 + anchors + neutral paper chroma | .10754 | .00360 | .10947 | .07765 |
| Bounded classical | .00710 | .00492 | .00679 | .00560 |
| Bounded classical + neutral paper chroma | .00724 | .00360 | .00681 | .00776 |
| Joint signed white-paper estimate | .01256 | .00360 | .01210 | .01452 |
| Classical (unbounded comparison) | .00498 | .00300 | .00463 | .00560 |

The new chroma-only arm substantially reduces the paper tint in V7, but does
not remove its residual shading and slightly worsens colored-print RGB. The
joint signed white-paper estimate addresses both errors together, but does
not beat either classical arm on this case. No default was changed. “Neutral
paper” in these scores means a bright, nearly achromatic **reference** pixel;
the reference is never used to choose the correction. Colored-print scores
exclude near-black pixels and require a reference channel spread above .14.
Luma here is the sRGB channel mean, not a calibrated physical luminance.
The [numeric receipt](data/raw-v4-light-detail/paper-color-initial-summary.json)
includes checkpoint, report and inspection-image hashes.

## Color and luminance as separate field components

The experimental arms use joint RGB measurements on candidate paper instead
of interpreting independent per-channel maxima as a single measured color.
They interpolate these measurements where nearby paper supports them, switch
towards the nearest observation across strong luminance changes, and reduce
the correction far from paper. One arm preserves the dominant paper hue and
only removes spatial color variation; the neutral arm adopts a white-stock
color convention, and `paper-white-signed` also adopts a white-stock exposure
convention. A signed RGB gain may decrease a channel, and a common highlight
limit preserves the requested chroma direction instead of clipping RGB
independently. Pixels outside V4 support remain unchanged.

A homogeneous pale-purple sheet and a white sheet under a pale-purple cast
can give the same image. The explicit neutral convention is therefore not a
safe default for colored stock. Conversely, preserving the global paper hue
left most of the cast in `00002`. This example requires a good estimate of the
spatial brightness *and* a defensible choice of page color.

Reproduce the targeted comparison from the benchmark assets and the V7
checkpoint recorded in the [V7 transfer study](raw-v4-light-detail.md):

```sh
PYTHONPATH=src:. python -m scripts.evaluate_raw_v4_intrinsic uvdoc \
  --device cpu --paper-color --fuse-anchor --weights /path/to/v7/best.pt \
  --labels v7 --audit-only --audit-case 00002 \
  --audit-arms learned-v7-anchored-gated learned-v7-anchored-gated-paper-neutral \
    bounded-classical classical paper-white-signed --output /path/to/new-output
```

Omit the audit flags to evaluate all cases of a split. The same `--paper-color`
option is available for Jung, Kligler and the stress suites, and in the real-photo
differential evaluator for hard steps, gradients, creases and their mixture.
These separate tests compare real paired references, controlled compositing,
and the response to a known change on a real but unpaired original.

## Related ablations

On the paired tests, a three-model median with gated anchors scores .09977 on
Jung and .07203 on Kligler, compared to .10103 and .07052 for V7 with gated
anchors. This is not a consistent win. A separately trained signed *scalar*
exposure adjustment for V7 with gated anchors changes those same scores to
.09907 and .06566 (clean replays .01529 and .00002); this does not correct hue.

In the WarpDoc crossed test, material-replay with context improves invariance
to a material edit under the original light (log MAE .15217 → .06870 versus
V2 with context). It responds less accurately to the known mixed light in
isolation (.16473 → .23863), while improving the response in the overlapping
edited area (.28330 → .23647). These four-way interventions are not absolute
albedo measurements. The follow-up `material-crossed` training recipe gives
explicit supervision to the light response *on* modified print as well as
print invariance *under* modified lighting. Its training result is not used
in the comparisons above.
