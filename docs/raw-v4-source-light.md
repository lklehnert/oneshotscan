# Lighting from the original photograph: sharp folds, gradients and creases

This experiment keeps the V4 Localized warp fixed and asks what the **original
photo** can contribute that the rectangular scan cannot. A cast shadow may
continue onto the background; a fold on the sheet may not. The color of the
table is never taken as a target for the paper. We compare independent
relative-light trends in the two regions, with separate unknown surface tones.

## What was implemented

1. **Sharp step**: look for a straight same-sign relative light transition;
   compare page-only fits with fits corroborated on both sides outside the
   page. A strong page-only step is also tested because a real fold can be
   entirely internal.
2. **Broad gradient**: fit a robust log-luminance plane to locally bright
   paper samples. Use the background to confirm the slope, not the intercept.
3. **Narrow crease shadow**: estimate a local dark trough using two envelopes
   after suppressing small ink-like dips. This is not a detector of physical
   paper geometry; a printed band can give identical evidence.

The mixed arm fits these in sequence (step, then plane, then local residual).
The sum is capped at 4× linear and limited by output headroom. The field is
sampled through the original V4 map and applied only where both predicted
paper and photo support hold. No new RGB content is generated and no raw or
geometric outputs are modified. See the [protocol](raw-v4-source-light-protocol.md)
for the separate context and page-only ablations.

## Results: what helps, and where it does not

We rendered 12 layouts under 16 controlled conditions (192 observations of
12 layouts, not 192 independent documents). The table gives mean per-image
sRGB MAE to the known unshadowed targets, 0–1. The three cue-only columns show
what the isolated specialist did; blank cells mean the table does not report
that specialist for that condition. All arms and all cases are in the
[synthetic report](data/raw-v4-source-light/synthetic.json).

| Condition | Raw | Bounded classical | Relative RGB | Shared step | Shared plane | Crease only | Mixed with context |
|---|---:|---:|---:|---:|---:|---:|---:|
| A shared sharp edge | .12240 | .10025 | **.01227** | .04944 | — | — | .05005 |
| A shared soft edge | .12261 | .10050 | **.01253** | .03959 | — | — | .03991 |
| A shared broad gradient | .19515 | **.10301** | .13041 | — | .15180 | — | .15121 |
| Narrow crease alone | .00323 | .10597 | .01355 | — | — | **.00186** | .00186 |
| Mixed, internal fold step | .28467 | **.09939** | .13718 | — | — | .28260 | .21344 |
| Mixed, shared step | .28467 | **.09939** | .13718 | — | — | .28260 | .21344 |
| Printed band, no shadow | **.00000** | .10874 | .01466 | — | — | .00314 | .00314 |

- **What the surroundings add:** on shared soft edges, confirmation found
  eight of 12 versus six of 12 for paper alone; the error fell from .06007 to
  .03959 for that specialist. Exterior confirmation appropriately abstained
  on all 12 backdrop-only shadows and on all 12 images with narrow margins.
  It vetoed the eight detected broad gradients that were confined to the
  paper, which is a missed correction, not a success. It also endorsed seven
  of 12 matched material steps and eight of 12 matched material gradients,
  even though neither scene type has a shadow. Matching evidence is helpful
  but cannot prove what caused it.
- **Mixed pages:** all 24 improved over raw with the mixed arm, but the mean
  improvement (.28467 → .21344) did not beat either prior correction. Both
  the sharp and broad terms activated on only four of 12 pages in each mixed
  profile; on some others the fit mistook printed areas for the paper
  surface or lacked a reliable step. The page-only mixed arm had the same
  aggregate scores here. In `mixed-internal-01`, all three components fired
  and .29315 → .13701 was possible; that example is not typical of the full set.
- **Creases versus print:** the local arm reduced narrow-crease error by
  about 42% in isolation, without wholesale brightening of the rest of the
  page. `printed-band` is pixel-identical to `crease-only` at the input but
  has a different target; correcting it changed the printed band in all 12
  illustrations. The test demonstrates an ambiguity, not a classifier failure
  that can be eliminated by adjusting one threshold.
- **Photograph transfer:** no exterior step or broad plane passed the checks
  in either the 50 [UVDoc replays](data/raw-v4-source-light/uvdoc.json) or the
  12 [WarpDoc photos](data/raw-v4-source-light/warpdoc.json). UVDoc RGB MAE was
  .26895 raw, .24759 mixed with context, .22783 mixed without context, .17280
  relative, and .05230 bounded classical; note that its target prefers bright
  paper. Mixed with context was worse than raw on `00015` (+.00540). On WarpDoc
  `fold-0001` only the local term fired; it changed 35.9% of rendered pixels
  after 8-bit rounding. There is no paired light truth for that photograph,
  and its geometric fold distortion remains.

**Decision:** No replacement for the V4 lighting shortlist. The useful result
is evidence for separating physical discontinuities, low-frequency light and
local crease shadows, not for requiring a table cue on arbitrary scans. The
next meaningful test is registered captures of the same printed white and
tinted sheets with a crease, an acute fold and a broad gradient present at
once. Include camera views or lighting changes that separate an internal fold
from printed content, and score geometry and illumination separately. This
prototype does not infer piecewise geometry or recover an occluded backside.

## Examples

After the original-photo column, all scan columns for a case share one warp;
`Reference`/`Target` is available only for synthetic examples. The
[full V4 gallery](examples/raw-v4-full-gallery/README.md)
continues to show the existing lighting shortlist.

- [Mixed page where all three terms fired](examples/raw-v4-source-light/mixed-internal-01.png)
- [Dense graphics: a mixed page where the plane abstained](examples/raw-v4-source-light/mixed-internal-02.png)
- [Mixture with a shared shadow](examples/raw-v4-source-light/mixed-shared-02.png)
- [Broad gradient](examples/raw-v4-source-light/shared-gradient-00.png) ·
  [Soft edge](examples/raw-v4-source-light/shared-penumbra-02.png) ·
  [Printed crease lookalike](examples/raw-v4-source-light/printed-band-02.png)
- WarpDoc: [`fold-0000`](examples/raw-v4-source-light/warpdoc-fold-0000.png) ·
  [`fold-0001`](examples/raw-v4-source-light/warpdoc-fold-0001.png) ·
  [`rotate-0000`](examples/raw-v4-source-light/warpdoc-rotate-0000.png)

## Reproduce

```sh
for split in synthetic uvdoc warpdoc; do
  PYTHONPATH=src:. python -m scripts.evaluate_raw_v4_source_light "$split" \
    --output "artifacts/source-light-replay/$split"
done
```

The synthetic scenes are procedural and need no download. The two photo
splits use the existing V4 archive and the original images in
`data/raw-scan-benchmark`, `data/raw-v4-registered-blank`, and
`data/warpdoc-check-v2`; see the [previous data setup](raw-v4-methods.md).
UVDoc uses the previous registered sRGB blank-page composition proxy, not
measured absolute reflectance. WarpDoc uses real original photographs and
frozen predicted masks but has no matched illumination ground truth. The
light stage trains no model, fits no thresholds to the public test sets,
and cannot access the reference at inference.
