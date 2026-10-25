# Frozen UVDoc research results

This document describes the archived interior-grid evaluation and its artifacts.
The current CLI defaults to complete-page restoration. See the
[full-page correction](full-page.md) for the separate follow-up results and
current extent options. The original freeze, wheel and research archive retain
the cropped implementation.

This report replaces the initial smoke-only status. The selected hybrid system
was trained on UVDoc geometry and evaluated on 50 independent UVDoc benchmark
geometries after a model/source/protocol freeze. Its marker exposure is rendered
from held-out geometry; its document RGB is the unchanged benchmark input.
This is a derived-marker research track, not an official RGB-only benchmark run
or a physical one-shot capture test.

Machine-readable results, environment, artifact hashes and negative ablations
are retained in [quality-results.json](quality-results.json). Complete local
reports reside in `artifacts/uvdoc-research-freeze-v2/`. Freeze SHA-256:

```text
a307135e98d17e7c95240cfde12f123cf126224c28b26bdf65f401682f244097
```

## Training and independent testing

The selected model has 216,628 parameters, 512 × 512 RGB input, stride-4 heads
and 63 indexed coarse nodes. It was trained from scratch for 12,000 optimizer
steps, batch 8, seed 71, on an RTX 3070 with CUDA. Training used 774 UVDoc
geometries; validation used 126 captures from separate sessions. Mild
training-only photometric augmentation and a clean/degraded validation criterion
were used. Training took 1,454.7 seconds. No Doc3D or other dataset was used.

The hierarchical marker channel was rendered on real UVDoc geometry using a
median dot tile fitted from 1,024 patches in sixteen training captures. Larger
coarse dots support image-observed local directions; four coded references
establish lattice origin. Native image centroids refine the CNN's coarse
predictions. All original source-RGB pixels remain separate from marker rendering.

The final test has 50 geometries from sessions 09/11, disjoint from all raw
training/validation/earlier-test geometry identities. Model, renderer, appearance,
reference decoder, camera framing, quality limits and OCR settings were pinned
before test images/coordinates were downloaded. No test-based selection followed.
The earlier v1 test on 108 different captures failed and remains preserved as
consumed test evidence.

## Frozen test detection

The dense evaluation rectangle has 4,455 nominal nodes per capture, including
locations hidden by code quiet zones. Missing, unverified and rejected nodes count
as misses. Localization below uses the stored 512 × 512 sample frame after
transforming predictions back from the padded network input.

| Reference-backed measurement | Float | INT8 |
| --- | --- | --- |
| Captures with verified references | 50 / 50 | 50 / 50 |
| Coarse observations assigned / nominal | 3,148 / 3,150 | 3,149 / 3,150 |
| Coarse wrong dense indices | 0 | 0 |
| Dense observations assigned / nominal | 217,696 / 222,750 | 217,697 / 222,750 |
| Dense wrong indices among assignments | 0 | 0 |
| Dense all-node recall within 1 px | 97.7270% | 97.7275% |
| Dense matched median / p95 error, px | 0.03751 / 0.11933 | 0.03750 / 0.11953 |

Zero observed index errors applies to these assigned markers on this test track;
it does not establish zero deployment risk. Dense coverage is 97.7315% for INT8.
The raw CNN alone has median/p95 localization of 0.23344/0.67939 px and a 0.5714%
nearest-dense-label index-error rate. The refined system and the raw CNN are
reported separately.

## Original-RGB restoration and baselines

All five methods produced maps for all 50 test captures. Map errors compare
predicted source coordinates with the dense annotation map over the predefined
interior region. These restoration and paired-drift statistics sample
321 × 217 output maps (height × width). The homography receives true corner
coordinates, giving it a privileged corner-detection baseline. The separate
OCR evaluation and audited CLI output use 801 × 541.

| INT8-derived method | Pooled p95, 512-sample px | Pooled p95, native source px |
| --- | --- | --- |
| True-corner homography | 18.2938 | 39.1973 |
| Raw CNN bilinear diagnostic | 1.8696 | 3.9493 |
| Raw CNN TPS diagnostic | 1.5678 | 3.2946 |
| Reference-backed coarse bilinear | 1.6015 | 3.3564 |
| Reference-backed dense bilinear | 0.1502 | 0.3104 |

For dense bilinear restoration, pooled native median error is 0.06753 px.
All-reference mapping recall within one pixel is 99.9958% in the stored sample
frame and 99.1458% in native source pixels. Every output map was valid over the
measured rectangle; accepted/rejected captures were 50/0.

Deformation labels overlap. Mean per-capture p95 errors in the stored sample
frame for dense restoration are 0.1804 px for 13 crumpled cases, 0.1319 px for
18 folded cases, 0.1095 px for 17 curved cases and 0.1052 px for four perspective
cases. These are per-capture means, not the pooled quantile in the table.

A production CLI run on the predetermined first case, `00000`, used only its
marker image, original RGB and frozen profile. The saved 801 × 541 output matched
independent resampling of the saved map at **every uint8 pixel**. The source PNG
was byte-identical to the benchmark original. The audit is
`cli-benchmark-00000/source-pixel-audit.json`; no labels, generator, inpainting or
paper-texture synthesis entered that CLI inference.

The measured output covers rows 4..84 and columns 3..57 of the UVDoc material
layout. It is not full-page restoration or unique 3D reconstruction. Annotation
agreement in image pixels is not a physical millimeter-accuracy measurement.

## Quantization qualification

The ONNX file is 1,014,771 bytes; INT8 TFLite is 336,320 bytes. TFLite has INT8 I/O
and zero float tensors. Calibration used 256 training-derived representative
exposures. Native-crop ONNX validation on all 126 validation captures had maximum
heatmap discrepancy 0.00009251, within the 0.0002 tolerance.

| Frozen test drift metric | Measured | Limit | Result |
| --- | --- | --- | --- |
| Raw CNN coordinate p95, stored-sample px | 0.20664 | 1 | Pass |
| Raw CNN coordinate maximum, stored-sample px | 101.31189 | 8 | **Fail** |
| Raw confidence MAE | 0.001922 | 0.03 | Pass |
| Raw acceptance change | 0% | 1% | Pass |
| Final-map p95 drift, native px | 0.002058 | 1 | Pass |
| Final-map maximum drift, native px | 1.186489 | 8 | Pass |
| Final capture-acceptance change | 0% | 1% | Pass |
| Final valid-mask change | 0% | 1% | Pass |

The raw maximum failure remains in the release report. The complete hybrid passes
its independently frozen final-map gate on the sampled 321 × 217 maps and all
four research-quality targets. This measured maximum is not a bound over every
higher-resolution or continuous-map location.
This does not qualify raw CNN coordinates as a standalone INT8 product.

## Validation coverage and negative cases

Canonical validation accepted 121/126 restorations in both runtimes. A separate
pixel-mask-cropped validation corpus accepted 121/126 float and 120/126 INT8.
Crop bounds came from marker pixels; labels only transformed/scored coordinates.
For cropped INT8 validation, all-reference map recall within one stored-sample
pixel was 95.2129%, pooled native p95 map error 0.30675 px and assigned marker
index error 26/522,523. Native one-pixel mapping recall was 94.3872%; its frame
must not be confused with the 95% stored-sample research threshold.

On 24 fixed cropped validation captures, blur/exposure perturbation retained
22 verified captures with one wrong index among 95,800 assigned markers.
Retaining two codes gave 22 verified captures and zero wrong indices among
94,744 assignments. One-code, no-code and blank cases all produced zero verified
references. The system rejects unsupported identities rather than asserting a
periodic-grid origin from appearance alone.

## Resolution ablation

Increasing input resolution preserves more native marker evidence, but only
when the input is read from the original image. Upsampling a stored 512-pixel
image or adding layers after downsampling cannot recover discarded samples.

The existing GPU supported real 1200 × 1200 forward/backward training. The
following development experiments preceded the final hierarchical pattern and
used 3,000-step transfer runs. Their metric frame is the same stored 512-pixel
sample frame. They are single-seed training-budget comparisons, not evidence
that high resolution can never help.

| Variant | Conv/Linear GMAC | FP32 output bytes | Clean raw p95 | Worst clean/degraded p95 |
| --- | --- | --- | --- | --- |
| 512 native baseline | 1.629 | 4,261,100 | 6.368 | 6.368 |
| 1200 native | 8.946 | 23,401,260 | 15.580 | 15.580 |
| 1200 with context transfer | 8.946 | 23,401,260 | 8.075 | 10.942 |
| Global 512 + shallow detail 1200 | 3.314 | 23,401,260 | 6.410 | 6.461 |

The dual-resolution branch added 4,272 parameters, for a total of 220,900. It
reduced the high-resolution arithmetic compared with running the entire CNN at
1200, but did not improve this validation criterion. The selected system keeps
global CNN input at 512 and obtains precise dot centers/directions from native
pixels in the geometric stage. Parameter count remains small while native marker
detail is retained. Feature maps, output storage, receptive field and latency
still grow with resolution.

## Other measured negative experiments

Legacy 47k-parameter UVDoc training achieved 6.622 px raw validation p95 after
12,000 steps; strong augmentation alone worsened it to 8.241 px. A 48-channel
stride-4 pyramid reached 6.564 px, and a width-128 pyramid reached 5.350 px on the
original marker channel. Low median errors concealed adjacent fine-dot errors,
which motivated explicit dense-index scoring and reference-backed graph checks.

Margin/fake-quantization fine-tunes, continuous heatmap decoding, global pooled
anchor regression, local/dense pitch heads and later tail-focused branches were
measured and retained as negative or unselected experiments. Dense inverse-index
regression reached only 46.54% correctly rounded indices on clean validation.
A stronger raw localization or pitch score did not reliably improve final graph
indexing, so those branches were not substituted into the freeze. Detailed
reports remain in their original `artifacts/uvdoc-*` directories; selected
ablations are hash-linked in `quality-results.json`.

## OCR and image diagnostics

Text was evaluated at 801 × 541 using pinned Tesseract 5.5.0 English/PSM 3.
References are OCR outputs from annotation-resampled RGB and the nominal digital
texture crop, not human transcripts. All 50 cases completed; normalization is
NFC plus whitespace collapse, preserving case and punctuation.

| Method | Disagreement vs annotation OCR | Disagreement vs digital OCR | MS-SSIM vs annotation / digital |
| --- | --- | --- | --- |
| True-corner homography | 46.28% | 59.89% | 0.5532 / 0.4340 |
| Raw CNN TPS | 34.72% | 50.27% | 0.9520 / 0.7565 |
| Coarse graph bilinear | 33.35% | 48.45% | 0.9459 / 0.7510 |
| Dense graph bilinear | 22.30% | 47.67% | 0.9993 / 0.7951 |
| Dense annotation oracle | 0% | 47.78% | 1.0000 / 0.7954 |

Disagreement is pooled code-point edit distance divided by reference code points.
Annotation OCR contains 51,500 code points and seven empty-reference captures;
digital OCR contains 72,450 code points and three empty-reference captures.
The large disagreement even for the dense oracle limits conclusions about text
recognition. Accurate geometry and high MS-SSIM do not establish low human CER.
These diagnostics were not used to retune the frozen system.

The initial OCR phase stopped before completing a capture because its frozen
cache path expected an extra subdirectory. Byte-identical hard links corrected
only that path; frozen source and settings remained unchanged. The error and
per-file hashes are retained in `ocr-cache-path-erratum.json`.

## Desktop runtime and validation

Model-only TFLite invocation has median/p95 7.007/7.130 ms over 30 repeats after
five warmups. It excludes tensor I/O, preprocessing and all geometry.

A separate resident-input profile used the first five development crop captures,
three repeats each, one warmup, and two threads for TFLite/OpenCV/PyTorch. All
15 measured calls were retained. Median times were 38.58 ms for framed inference
including preprocessing/decoding, 238.48 ms for marker graph construction,
623.17 ms for geometry/resampling, and 901.55 ms end-to-end. End-to-end p95 was
1,017.79 ms. Disk and acquisition were excluded. Whole-process peak RSS was
1,184.30 MiB, including Python, PyTorch and TensorFlow; this is not mobile model
working memory. The single-digit-millisecond mobile system target is unproven.

Before the test freeze, the full suite passed 325 tests with four CUDA-only skips
in the CPU environment; three selected deterministic CUDA regressions passed on
the RTX 3070. After adding packaging and compatibility-helper regressions, the
final suite passed 336 tests with the same four CPU-environment skips. All 45
maintained inference/evaluation modules still match the pre-test freeze.
There are no Android measurements, physical spectral capture
validation, full-page accuracy results, official external neural-baseline runs,
Doc3D pretraining results or human-transcript OCR scores. The artifact is a
validated research hybrid for its stated derived-marker domain.
