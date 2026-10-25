# Illumination correction

An optional post-processing stage estimates lighting and applies bounded gains to
an already rectified scan. The geometric scan, backward map and validity mask
remain available unchanged. The [README gallery](../README.md#visual-examples)
shows the feature-visible input, full-page rectification and actual trained
U-Net output in separate columns.

The correction estimates reflectance relative to predominantly white paper.
Absolute material albedo is ambiguous under unknown illumination. Large graphics,
colored paper, narrow creases, deep shadows and clipped highlights can therefore
remain unresolved. Missing or occluded text cannot be reconstructed faithfully.

## Lighting-field U-Net

The selected model has 391,443 parameters and three U-Net skip levels, with
16/32/64/96 feature channels. Its inputs are RGB, an illumination prior derived
from the same observed pixels, and a paper-support confidence channel. The prior
uses a morphological paper envelope, with ink exclusion and conservative support
around large colored regions.

The network predicts a bounded log-illumination residual around that prior.
A zero residual reproduces the classical envelope correction. Support confidence
limits the residual, and correction leaves unsupported or geometrically invalid
pixels unchanged. The predicted residual can change the prior by at most a
factor of two before the final gain cap.

Inference resizes the RGB/prior/support inputs to 320 × 224, then interpolates
only the predicted field back to the scan dimensions. At the default 881 × 601
output size, the text and illustration pixels are not resized again. Linear RGB
is multiplied by the saved per-channel gains, capped at eight by default, and
converted back to sRGB. The network has no RGB content output.

The selected PyTorch checkpoint is 1,609,465 bytes. Illumination-model ONNX/INT8
export and Android qualification have not been performed. The separately frozen
geometric detector retains its existing ONNX and INT8 TFLite artifacts.

## UVDoc-only training and selection

The illumination data uses captured blank-paper RGB lighting and document
textures from [UVDoc](https://github.com/tanguymagne/UVDoc-Dataset). No additional
image dataset or pretrained image model was used for this stage.

| Asset | Training | Validation |
| --- | --- | --- |
| Lighting geometries | 774 | 126 |
| Geometry sessions | 00–07 | 08 and 10 |
| Document textures | 132 | 27 |
| Whole texture source families | 44 | 9 |

The numeric texture families 06–59 are split as whole families; family 40 is
absent. Families divisible by five form the validation texture split. All
numeric families 01–05 and all nonnumeric texture names were excluded to avoid
using the benchmark document sources. File selection was fixed from metadata
before fetching those textures.

Annotations rectify blank-paper lighting for supervised data preparation. Model
inference receives only the observed scan and its validity mask. Training pairs
combine UVDoc reflectance textures and captured lighting in linear RGB, with
exposure, mild color and texture variations. The fixed validation compositions
use separate geometries and texture families.

Both U-Net experiments used 4,000 GPU steps, batch size eight, seed 61 and a
cosine learning-rate schedule starting at 0.001. The selected residual model
trained on the remote RTX 3070 in 817.2 seconds, with 614.6 MB peak allocated CUDA
memory. Checkpoint selection minimized mean corrected RGB absolute error over
126 validation compositions; step 4,000 was selected.

| Method | Validation mean RGB absolute error |
| --- | --- |
| Uncorrected | 0.25537 |
| Classical paper-envelope correction | 0.03051 |
| Direct-field U-Net, earlier experiment | 0.06898 |
| Residual-envelope U-Net, selected | 0.02964 |

Errors use normalized sRGB values in [0, 1]. These are means of per-composition
errors over valid pixels. The residual model improved the dominant paper region;
its validation ink error was 0.17916 versus 0.17884 for the classical baseline.
The earlier direct model and its worse overall result remain in the artifacts.

## Full-page regression and shadow-heavy examples

After development selection, the methods were compared on the already-consumed
50-case benchmark. This is a post-hoc regression. The complete-page mapper still
accepts 49 scans and rejects `00012` because of unsafe boundary cells. There is
no cropped fallback. Illumination processing neither changes this decision nor
supplies a replacement image for the rejected case.

The benchmark images are composited documents. The upstream
[creation code](https://github.com/tanguymagne/UVDoc-Dataset/blob/main/create_final.py)
uses captured RGB shading in encoded-image space. For this diagnostic, the
registered blank exposure is sampled through the same predicted full-page map,
and the reference is `clip(0.97 × scan_RGB / blank_RGB, 0, 1)`. Both correction
methods finish before the evaluator opens that reference blank image.

This reference cancels the dataset's compositing illumination; it is not a
calibrated physical albedo measurement. Scoring retains valid pixels whose
blank-reference channels are strictly between 0.08 and 0.995. There are
24,824,687 scored pixels across 49 accepted scans. The smallest eligible
fraction in one accepted scan is 63.97%. Saturated or very dark reference pixels
are excluded from these color-error metrics.

| Diagnostic, 49 accepted scans | Uncorrected | Classical | Residual U-Net |
| --- | --- | --- | --- |
| Pooled RGB absolute error | 0.26816 | 0.04984 | 0.05049 |
| Pooled RGB RMSE | 0.30082 | 0.10974 | 0.11049 |
| Paper-region absolute error | 0.30323 | 0.00844 | 0.00871 |
| Ink/graphics-region absolute error | 0.14583 | 0.19276 | 0.19401 |
| Pooled OCR-reference disagreement | 49.73% | 29.21% | 28.91% |

Paper means a minimum reference RGB channel above 0.9; ink/graphics means a
reference mean below 0.7. The improved paper background dominates global image
error. Ink/graphics error increases after correction. These results support
white-paper illumination normalization, but do not establish general texture or
color fidelity. The U-Net is slightly worse than the classical baseline on
benchmark image error; its small development advantage did not generalize.

OCR uses Tesseract 5.5.0, English, page segmentation mode 3, with the same engine
and normalization for scans and compositing-reference images. The pooled
comparison has 73,343 reference codepoints and four empty reference outputs.
The counts include all 49 accepted scans, while the geometric rejection is
reported separately. These are comparisons between OCR outputs; human transcript
CER and official benchmark OCR metrics remain unavailable.

| README case | RGB error before → U-Net | OCR-reference disagreement before → U-Net |
| --- | --- | --- |
| `00001`, folded illustration | 0.23147 → 0.00882 | 0.71% → 3.36% |
| `00023`, curved page | 0.30751 → 0.00514 | 2.76% → 0.10% |
| `00016`, crumpled contents | 0.28762 → 0.01938 | 96.10% → 28.23% |
| `00041`, strong upper shadow | 0.34175 → 0.01501 | 64.97% → 27.70% |

The two shadow-heavy cases become more uniformly lit, but crease lines and hard
shadow boundaries persist. The classical method has lower OCR disagreement than
the U-Net on `00041` (22.25%). The correction also worsens OCR on `00001`.
Neither the examples nor the aggregate OCR result imply improvement for every
page.

Measured resident-array processing took a median 144.8 ms for the classical
method and 212.8 ms for the U-Net path, using two CPU threads on the remote
machine. These observations exclude checkpoint loading, image file I/O and the
geometric pipeline. They do not establish Android latency or total scan latency.

## Run the correction

Use PyTorch from the project's `train` optional dependency. To normalize an
existing full-page scan:

```bash
PYTHONPATH=src .venv/bin/python -m oneshotscan normalize-illumination \
    --image artifacts/capture-restoration/restored.png \
    --valid artifacts/capture-restoration/valid.png \
    --checkpoint artifacts/illumination-unet-residual-4000/best.pt \
    --output artifacts/capture-restoration/photometric
```

To integrate the U-Net after geometry, add
`--normalize-illumination --illumination-checkpoint PATH` to `infer-uvdoc`.
Omitting the lighting checkpoint selects the classical baseline. Normalization
is optional and leaves `restored.png` unchanged.

The separate output bundle contains:

- `corrected.png`, the illumination-corrected scan;
- `illumination.png`, the estimated effective lighting field;
- `confidence.png`, `paper-support.png`, `correction-limited.png` and
  `sensor-clipping.png`, which expose support and correction limits;
- `illumination.npz`, including the gains, lighting field and masks;
- `illumination.json`, including settings, input hash and model provenance.

Output directories must be new. The default gain cap can be reduced with
`--max-gain` in the standalone command or `--illumination-max-gain` in the
combined command. Gains amplify noise as well as signal; clipped highlights,
black pixels and hidden text cannot be recovered by division.

## Reproduce the measured runs

With the prepared, hash-checked UVDoc illumination manifest:

```bash
PYTHONPATH=src .venv/bin/python -m oneshotscan.illumination_model \
    --manifest data/uvdoc-illumination-v1/manifest.json \
    --architecture residual-envelope --steps 4000 \
    --output artifacts/illumination-unet-residual-repeat
```

Training requires CUDA and keeps the established 60% per-process VRAM cap. It
fails if CUDA is unavailable. The data preparer is
`scripts/prepare_illumination_data.py`; its saved protocol records source hashes,
geometry sessions, texture families and benchmark exclusions.

To repeat the consumed-benchmark diagnostic with existing data and predictions:

```bash
PYTHONPATH=src .venv/bin/python scripts/evaluate_illumination.py \
    --manifest data/uvdoc-benchmark-derived-v2/manifest.json \
    --raw data/uvdoc-benchmark-raw-v2 \
    --predictions artifacts/uvdoc-research-freeze-v2/heldout-detection-int8 \
    --checkpoint artifacts/illumination-unet-residual-4000/best.pt \
    --output artifacts/illumination-full-page-regression-repeat \
    --allow-regression --ocr
```

The script keeps geometry rejections visible, records eligible pixel counts and
checks that every saved U-Net pixel is reproduced exactly by the saved gains.
All 49 evaluated raw scan PNGs remained unchanged. A real combined CLI run on
`00041` also matched the documented raw and corrected PNGs byte-for-byte; its
saved backward coordinates, validity and support matched the regression exactly.

The current full suite passed 375 tests with six CUDA-only skips in the CPU
runtime. Both lighting architectures passed deterministic backward checks on
the actual GPU. Tests cover hard shadows, small colored print, unsupported
regions, gain caps, invalid masks, native-resolution inference, checkpoint
provenance and exact saved-pixel reproduction.

[illumination-results.json](illumination-results.json) records evidence hashes
and machine-readable measurements. The geometric full-page report and older
frozen interior benchmark retain their separate scopes and unchanged artifacts.
