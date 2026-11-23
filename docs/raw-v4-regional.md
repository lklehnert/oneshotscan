# V4 lighting: tonal blending and correction towards observed paper

This follow-up holds V4 Localized geometry fixed and tests two different ways to
keep a bright paper background from coming at the expense of print. One family
interpolates between limited chroma correction and a fixed white-paper target;
the other changes the target itself, using the brighter paper in the same scan.
Neither family generates or replaces pixels in the raw scan. See the
[protocol](raw-v4-regional-protocol.md) for the fixed parameters and controls.

The [complete V4 gallery](examples/raw-v4-full-gallery/README.md) shows the
65 archived inputs, raw scans and four lighting treatments, including failures
of the historical geometry comparison where relevant.

## Datasets and reproduction

- **UVDoc**: all 50 previously reported registered blank replays, with the
  frozen V4 Localized map, predicted paper mask and source photograph. The
  target is the published-composition proxy `clip(0.97 × raw / blank)`, not
  measured absolute paper color. Follow the [earlier setup](raw-v4-methods.md)
  for the photos, metadata and registered blanks.
- **Jung**: 20 test pairs from the public
  [Jung mirror](https://www.kaggle.com/datasets/xuhangc/jungs-dataset).
- **Kligler**: 28 test pairs from the public
  [Kligler mirror](https://www.kaggle.com/datasets/xuhangc/kliglers-dataset).
  These cover just three filename groups (`natiCHW01`, `02`, `03`: 10/11/7),
  not 28 independent pages. Report these groups as well as the per-image means.

The external mirrors are linked by the
[SD7K authors](https://github.com/CXH-Research/DocShadow-SD7K); we did not use
SD7K itself or the Jung/Kligler train splits. The external pairs have matching
rasters and are a lighting-stage transfer test, **not** an end-to-end geometry
benchmark. Each external input is scored on its supplied raster, reduced by
area interpolation only if its long edge exceeds 760. The reference mask
(shadow = value ≥128) is resized by nearest-neighbor and is used only for
scoring. The target image is separately processed as a clean-input control.
Dataset images from these two mirrors are not redistributed here.

```sh
mkdir -p data/paired-shadow-research
curl -fL https://www.kaggle.com/api/v1/datasets/download/xuhangc/jungs-dataset \
  -o data/paired-shadow-research/jung.zip
curl -fL https://www.kaggle.com/api/v1/datasets/download/xuhangc/kliglers-dataset \
  -o data/paired-shadow-research/kligler.zip
PYTHONPATH=src:. python -m scripts.evaluate_raw_v4_regional \
  --output artifacts/raw-v4-regional-replay
python -m scripts.summarize_raw_v4_regional \
  artifacts/raw-v4-regional-replay/report.json > artifacts/raw-v4-regional-replay/paired.json
```

The evaluator checks the exact archive SHA-256 values, published test-pair
counts, member uniqueness, shape and EXIF orientation. UVDoc input and blank
hashes are also checked. No external reference is supplied to a correction
method. The evaluator writes diagnostic strips to the local output directory.

## Results

Mean of per-image sRGB MAEs, on the 0–1 scale (lower is better). The paper
subset is defined by reference `min(R,G,B) ≥ .90`, foreground by reference
mean RGB `< .70`, and color by channel range `> .15`. These are intensity
proxies, not semantic masks. Empty subsets are excluded and counted in the
[full per-case report](data/raw-v4-regional/report.json). Kligler has **no**
eligible white-paper subset; its foreground error must not be read as a
text-only score. The [paired breakdown](data/raw-v4-regional/paired.json)
includes the worst cases and the three Kligler groups. On UVDoc, every original
metric for raw, classical and global chroma matched the previous replay exactly.

| Lighting | UVDoc RGB | UVDoc paper | UVDoc foreground | Jung RGB | Jung shadow | Kligler RGB | Kligler shadow | Kligler outside shadow |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | .26895 | .30361 | .15465 | .21443 | .32903 | .15240 | .34722 | .05109 |
| Classical | .05463 | **.01896** | .10445 | **.08941** | **.07934** | .24552 | **.14186** | .30305 |
| Chroma global | .10534 | .11203 | .06363 | .09776 | .10122 | .26537 | .22181 | .28846 |
| Bounded classical | .05230 | .03406 | .06504 | .09186 | .09050 | .25795 | .19231 | .29509 |
| Fixed half blend | .07863 | .07384 | **.06206** | .09217 | .08981 | .26111 | .20599 | .29148 |
| Regional tone | .05202 | .03548 | .06843 | .09571 | .09856 | .26975 | .22578 | .29496 |
| Regional support | **.05194** | .03550 | .06823 | .09568 | .09857 | .26973 | .22576 | .29494 |
| Relative RGB | .16423 | .18922 | .10311 | .11347 | .12940 | **.09209** | .17718 | **.04905** |
| Relative RGB gated | .17280 | .19976 | .10763 | .12243 | .13088 | .09239 | .17706 | .04924 |
| Relative neutral gated | .17920 | .20870 | .10959 | .12226 | .13059 | .09233 | .17698 | .04922 |

- **White-paper target:** On UVDoc, the new regional support arm cuts RGB MAE
  in half versus global chroma, and wins on 44/50 images. It still loses to
  classical on 30/50 despite the slightly better mean (`00041`: +.08233 RGB
  MAE). The simple bounded-classical control gets almost the same RGB score
  (.05230), has better foreground MAE (.06504 vs .06823), and also introduces
  zero new 8-bit saturation. On Jung the two regional selectors are nearly
  indistinguishable and their mean scores trail both classical and its bounded
  control; `rect_6` is +.13634 above classical for regional support. There is no
  robust reason to adopt the more elaborate regional selectors.
- **Preserve the observed paper tone:** On Kligler, gated relative RGB lowers
  RGB MAE by **39% vs raw** and **62% vs classical**. It beats raw on 26/28 and
  classical and global chroma on all 28 images, in all three groups (mean
  differences to classical −.140, −.176 and −.137). Classical corrects the
  annotated shadow more aggressively, but raises the error outside it from
  .05109 raw to .30305; the relative arm leaves it at .04924. Our worst
  paired regression against raw is +.01688 on `natiCHW02_06`. UVDoc and Jung
  are counterexamples: the same reference-preserving target leaves too much
  attenuation for a bright-page target (on Jung, gated relative RGB wins over
  classical on just 5/20 and is +.18722 worse on `rect_6`). Do not pool these
  datasets into a single win or attribute the difference entirely to paper
  material: their reference exposures and shadow conditions differ too.
- **Clean replay matters:** The gate buys much less unwanted alteration for
  virtually unchanged Kligler shadow-input scores. On Kligler clean inputs,
  ungated → gated relative RGB reduces error .02641 → .01123 and modified
  8-bit pixels 93.5% → 22.8% (classical .29538 / 100%). On Jung it reduces
  .06003 → .03117 and 91.4% → 47.9% (classical .08750 / 100%), but gives up
  shadow-input accuracy. Even gated is **not** an identity operation on real
  clean inputs: `rect_2` reaches .05966 clean-input MAE. Gated neutral and
  gated RGB are very close on Kligler, so these data do not establish a need
  for channel-specific gains. None of the positive bounded arms added 8-bit
  saturation on any panel.

**Decision:** Keep V4 Localized, offer the gated observed-paper arm as an
opt-in for preserving paper tone, and leave the existing white-paper and
limited-chroma options unchanged. Bounded classical is a stronger simple
white-paper candidate for the next comparison, not a new default. The next
discriminating experiment is a held-out capture series of the **same** pages
under uniform lighting and hard shadows, including white and tinted paper and
large color patches. That would separate paper color from unit exposure and
let us test whether the intended output target can be inferred at all, or
should remain an explicit user choice. Neither UVDoc's proxy nor these
already-aligned external pairs validate a universal end-to-end optimum.

## Original photo to corrected scan

`relative-rgb-gated` is explicitly experimental; it does not replace the
geometry pipeline or either previous lighting choice. With the usual v4 model
checkpoints installed:

```sh
PYTHONPATH=src:. python -m scripts.scan_raw_v4_pipeline \
  --image photo.jpg --output scan-relative --device cuda \
  --long-edge 1200 --light relative-rgb-gated
```

This saves `scan.png`, `valid.png`, the backward map and a separate
`corrected.png`. The light stage receives the reprojected predicted paper mask;
no target geometry or light annotation is required. The relative correction
may be a no-op when the image is uniformly dim; matching the brighter plateaus
in the same image cannot recover an unobserved white point or clipped ink.

A live CPU run on `fold-0001` (all three lighting choices, after running the
V4 networks from the source photo each time) produced byte-identical
`scan.png`, `valid.png` and `backward-map.npz` and three different corrected
images ([checksums](data/raw-v4-regional/live-fold-0001.json)). The CUDA
device in the sample command is optional; only geometry
inference uses it. The new correction itself uses CPU array operations.

The examples below replay the archived V4 predictions directly on the original
WarpDoc photographs, with the long edge at 1,200. Each row shows the original
photo, raw scan, classical, limited global chroma, and gated relative RGB
from left to right. They are demonstrations, not reference-color measurements.
The relative arm changed about 50.4% / 47.6% of the floating-point pixels on
these two scans, respectively (about 99.9% / 100.0% for classical).

![WarpDoc fold-0001, original to corrected scan](examples/raw-v4-regional/fold-0001.png)

![WarpDoc rotate-0000, original to corrected scan](examples/raw-v4-regional/rotate-0000.png)
