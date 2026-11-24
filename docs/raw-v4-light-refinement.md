# Raw Scanner V4: separating shadow shape from paper exposure

The comparisons below freeze V4's grid, source support and RGB sample. No
variant replaces ink or re-renders the page. The numbers are sRGB MAE on
[0,1], macro-averaged over images. The relative methods estimate a light
field; a paper-exposure rule sets a separate global reference level.

## Real pairs and blank replays

| Method | Kligler (28) | Jung (20) | UVDoc proxy (50) |
|---|---:|---:|---:|
| Raw | .15240 | .21443 | .26895 |
| Classical | .24552 | .08941 | .05463 |
| Bounded classical | .25795 | .09186 | **.05230** |
| Relative RGB gated | .09239 | .12243 | .17280 |
| v2 paired | .08594 | .10094 | .14723 |
| v2 + local envelope/detail | **.08096** | .12771 | .18697 |
| v2 + detail + crease ridge | .08180 | .12525 | .18671 |
| v2 + detail + explicit white-paper exposure | .24434 | **.08702** | .06567 |

Kligler comprises 28 shadows on **three** printed scenes unseen during
adaptation. The v2 detail result improves shadow MAE from .17041 to .15612 and
has .04560 nonshadow MAE (v2: .04466; relative RGB gated: .04924). Clean
replay is unchanged at 8 bits. The unconstrained white-paper convention
instead changes clean Kligler by .27835. Do not infer white paper there.

On Jung, v2 detail improves **exposure-aligned** error from .06506 to .05234
(classical: .05783), but worsens absolute error. The aligned metric gives
each method the same diagnostic opportunity to fit one global scalar to its
reference. It is not an inference change. The white-paper convention helps
absolute Jung error, including foreground (.09029 versus classical .12189),
but changes clean Jung by .06013 and still trails bounded classical on the
UVDoc registered-blank proxy. Neither an absolute nor a relative benchmark
alone is sufficient. UVDoc's target is a proxy in the dataset's compositing
space, not measured reflectance. The paired tests do not score unwarping.

## Does fold geometry help predict illumination?

The gate admitted the geometry-derived normals on 8/50 UVDoc raw fits and
0/12 WarpDoc raw fits. Estimated grids had acceptable alignment on 49/50
and 3/12 respectively. Relative to the planar control on UVDoc, gating in
normals takes RGB MAE from .20855 to .20665. Adding a planar residual to the
relit v4 estimate takes .16356 to .15229; the normal-gated residual is .15207.
Neither closes the gap to bounded classical. These alignment and fit checks
do not establish a calibrated light direction, and the absence of accepted
fits on WarpDoc is not evidence that real normals would be unhelpful.

## A separate check on the original WarpDoc photographs

`evaluate_raw_v4_paper_flatness` uses WarpDoc's digital page only to select
likely blank regions for **scoring**, never as a restoration input or target
RGB. It inverts pre-existing feature matches through the frozen chart, fits
on calibration points, checks alignment on held-out points, and erodes the
digital blank mask by an alignment-dependent margin. Only four of the twelve
photos meet the alignment, coverage and paper-support criteria. A small
log-luminance spread there is not sufficient evidence: changing the document
color, over-exposing it or miscorrecting the print can also reduce spread.

## Recovering fine light structure

Two experimental routes add information without re-rendering the source:

- **Recurring ink marks.** Match similar connected shapes on opposite sides
  of an existing light hypothesis. An estimate is admitted only when both the
  ink and surrounding paper agree on the same per-channel log light ratio,
  and several reference matches agree. The residual propagates preferentially
  within the same part of the light field. A synthetic print test recovers
  missing gain, and changing only the material around the ink is rejected.
  This is not OCR or proof of equal pigments. The arm has **no score effect**
  on the Jung test; it needs recurring, resolved print and is not a general
  edge detector. Evaluate it using `--refine-glyphs`.
- **Learned detail residual.** Freeze a full-photo 192-pixel field predictor
  and train a bounded residual at 384 pixels, on randomly cropped regions of
  the full image and its frozen prior. Use real training pairs for print and
  known simulation fields for extra supervision around narrow deficits. The
  branch starts at identity, uses mostly achromatic residuals, and still
  predicts only a light field. This training/evaluation path is experimental;
  the detail unit tests alone do not establish a real-photo improvement.

Reproduce the refinement and normal comparisons locally after preparing the
inputs in the [protocol](raw-v4-intrinsic-protocol.md). Keep the real pair
archive and weights derived from it local pending license clarification.

```sh
export PYTHONPATH=src:.
root=artifacts/raw-v4-intrinsic
for split in Kligler Jung uvdoc; do
  python -m scripts.evaluate_raw_v4_intrinsic "$split" --refine-envelope \
    --weights "$root/train-v2-paired/best.pt" --labels paired \
    --output "$root/eval-refine/$split"
done
python -m scripts.adapt_raw_v4_intrinsic --recipe relight \
  --initial "$root/train-v2-paired/best.pt" --output "$root/train-v4-relight"
for split in warpdoc uvdoc; do
  python -m scripts.evaluate_raw_v4_normal_light "$split" \
    --weights "$root/train-v4-relight/best.pt" --output "$root/eval-normals/$split"
done
python -m scripts.train_raw_v4_intrinsic_detail \
  --initial "$root/train-v2-paired/best.pt" --output "$root/train-v5-detail"
```

The [numeric reports](data/raw-v4-light-refinement/) contain per-case results,
color and foreground errors, and, where available, clean and shadow-region
measures. No default change is supported by these trials.
