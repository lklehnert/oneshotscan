# Evaluation protocol

This document describes the archived interior-grid evaluation and its artifacts.
The current CLI defaults to complete-page restoration. See the
[full-page correction](full-page.md) for the separate follow-up results and
current extent options. The original freeze, wheel and research archive retain
the cropped implementation.

## Split, selection and freeze

The selected system uses 774 UVDoc training geometries and 126 session-held-out
validation captures. Checkpoint selection, temperature/bias calibration, pattern
choice, geometric decoder and failure thresholds use development data only.
TFLite representative inputs comprise 128 uniformly selected training exposures
and 128 reproducible degraded variants with the same training ancestry.

Before downloading independent benchmark images or coordinates, freeze v2 pinned:

- the selected PyTorch, ONNX and INT8 artifacts;
- all 45 maintained `src/oneshotscan/*.py` files and a source/test snapshot;
- the training-only appearance tile and rendering profile;
- native-canvas framing, centroid, direction and reference-decoding settings;
- raw-detector, final-map and research-quality limits;
- Tesseract executable/language hashes, OCR normalization and output resolution.

The 50 benchmark geometry identities were checked for disjointness using metadata
before image access. All are test-only. After freezing, every case was evaluated
with both float and INT8 inference. There was no test-based model, threshold or
renderer fitting. The full benchmark is now consumed test evidence.

An earlier 108-capture frozen test failed under v1. Its snapshot and failed
qualification remain preserved. Those captures were not relabeled as unseen
for v2. V2 uses independent benchmark sessions 09/11.

## Input information and pixel frames

The measured benchmark is a **derived-marker research track**. Its auxiliary
marker exposure is rendered on held-out UVDoc geometry with the frozen pattern
and training-only appearance. Its original benchmark RGB PNG is copied
byte-for-byte. Geometry labels supply rendering/scoring, never inference.
Comparisons with RGB-only neural methods would need to disclose this extra
measurement channel; this is not an official unmodified UVDoc leaderboard score.

Three coordinate frames are kept explicit:

1. 512 × 512 network input, after native-crop canvas padding and resize;
2. stored 512 × 512 sample coordinates, used for marker and prototype quality
   thresholds after predictions are transformed back;
3. original native source pixels, used for physical image sampling and paired
   final-map drift.

An error in the stored sample frame is not automatically the same number of
native pixels. The reports retain both mapping error frames. All comparisons
below use the same predefined interior rows 4..84 and columns 3..57.

## Detection and index measurements

`quality.py` reports raw coarse heatmap errors separately from refined marker
observations. A nearest original dense-grid label identifies adjacent-dot slips
that a coarse 9 × 7 index metric can miss.

The `reference_verified_coarse` and `reference_verified_dense` blocks include
only independently referenced observations. Missing, unverified and rejected
nodes count as misses in all-node recall. Conditional median/p95 localization
must be accompanied by assigned/total counts and recall. Wrong-index rate uses
all assigned reference-backed nodes as its denominator. The older top-level
all-assignment diagnostics include unverified components and are labeled as such;
they are not the qualification measurements.

Geometric consensus confidence is heuristic. Raw CNN Brier measures predicted
3 px localization success, with validation-only calibration. Finite coordinates
for invisible points are guesses, not recovered observations. Real finger/glare
occlusion recall is not established by these rendered tests.

## Restoration baselines and source-pixel checks

`uv_evaluation.py` compares five methods:

| Report key | Input information |
| --- | --- |
| `oracle-corner-homography` | True four interior corner coordinates; privileged baseline |
| `cnn-bilinear-unverified-diagnostic` | Raw CNN coarse coordinates; no reference certification |
| `cnn-tps-unverified-diagnostic` | Raw CNN coarse coordinates with TPS |
| `graph-coarse-bilinear` | Reference-backed coarse graph nodes |
| `graph-dense-bilinear` | Reference-backed dense observations plus weighted interpolation |

The dense annotation map supplies the scoring reference. Mapping errors are
pooled source-coordinate distances over comparable valid pixels. All-reference
recall keeps rejected captures and invalid estimates in its denominator.
Per-category mean capture-p95 diagnostics are separate from pooled quantiles;
UVDoc deformation flags overlap. The frozen restoration and paired-drift reports
sample 321 × 217 output maps (height × width). Their maxima apply to those sampled
locations, not every possible higher-resolution or continuous-map location.
OCR, the audited CLI example and desktop profiling use 801 × 541 outputs.

The final map is checked for orientation, degeneracy, overlap and coverage.
At least 90% of the interior observations must be reference-backed. Interpolation
fills geometry only; it cannot reconstruct document content hidden from the
source image. The CLI audit independently resamples the saved backward map and
requires exact equality with every saved output uint8 pixel.

## Unchanged qualification gates

Raw CNN float/INT8 drift is measured in the stored 512-pixel sample frame:

| Raw-detector metric | Maximum |
| --- | --- |
| Coordinate p95 | 1 px |
| Coordinate maximum | 8 px |
| Confidence MAE | 0.03 |
| Acceptance change rate | 1% |

This gate fails for the selected standalone detector. Its failure remains in
export and final qualification reports.

The independently defined hybrid gate compares the actual geometric output,
in native source pixels:

| Hybrid metric | Maximum |
| --- | --- |
| Map p95 drift | 1 px |
| Map maximum drift | 8 px |
| Capture-acceptance change rate | 1% |
| Valid-map mask change rate | 1% |

Research-quality targets additionally require accepted fraction ≥95%,
all-reference mapping recall within one stored-sample pixel ≥95%, pooled mapping
p95 ≤0.5 stored-sample pixels, and assigned reference-backed index error ≤0.2%.
These prototype thresholds were frozen before test access. They are not a
physical scan certification or permission to replace the hybrid with the raw CNN.

## OCR and image diagnostics

The frozen text evaluation uses 801 × 541 output, Tesseract 5.5.0 English, page
segmentation mode 3, NFC normalization and collapsed whitespace. Case and
punctuation remain intact. Exact Unicode code-point Levenshtein distance is
pooled by reference code-point count. Rejected/failed method outputs are empty
hypotheses, so their deletions remain in the denominator. Empty reference
captures are counted separately; no metric silently treats them as successful
text recognition.

There are two OCR-generated references:

- original RGB resampled with the dense annotation map;
- the declared interior crop of the digital texture, with fixed half-pixel UV
  conventions.

Neither is a human transcript. These are OCR-reference disagreements, not human
CER or official benchmark CER. Even the dense annotation oracle disagrees
substantially with the digital-texture OCR reference. The high geometric and
MS-SSIM scores therefore do not establish reliable text recognition. OCR settings
were not tuned after observing test results.

The frozen text evaluator initially expected a `predictions/ID.npz` subdirectory
while graph evaluation wrote `ID.npz` directly. It failed before any completed
capture record. Fifty byte-identical hard links supplied the expected path;
`ocr-cache-path-erratum.json` records hashes. Frozen source, predictions, model,
engine and metric settings remained unchanged, and identical-protocol resume
completed all cases. This path-only compatibility step is required for exact
reproduction of the frozen evaluator.

## Official metric and baseline boundaries

The [UVDoc paper](https://arxiv.org/html/2302.02887) distinguishes OCR edit distance
(ED), character error rate (CER), local distortion (LD), aligned distortion (AD)
and H-line/V-line straightness. ED is not a line metric; “Aligned-ED” is not the
paper's AD name. Repository coordinate-line and Wang-style MS-SSIM diagnostics
are not replacements for the official MATLAB/raster-line protocol.

Use the [official UVDoc tools](https://github.com/tanguymagne/UVDoc) for matched
paper comparisons. Their README corrects original MS-SSIM/AD scores computed on
half the benchmark. The [DewarpNet repository](https://github.com/cvlab-stonybrook/DewarpNet)
also records MATLAB-version differences. DewarpNet, UVDoc and
[DocTr++](https://github.com/fh2019ustc/DocTr-Plus) are learned geometric-mapping
baselines; their source sampling does not make them content generators or
inherent quality upper bounds. Their pretrained weights and official evaluators
were not run here. No DocUNet/WarpDoc result is claimed.

## Runtime scope

The model-only TFLite measurement excludes tensor I/O, preprocessing, decoding,
graph construction, fitting and resampling. `scripts/profile_hybrid.py` separately
measures resident native inputs through an 801 × 541 output, with five development
captures, three repeats and one warmup. All-call and accepted-only timings,
rejection counts and whole-process peak RSS are retained. That Python process
includes PyTorch and TensorFlow; its RSS is not native mobile model working RAM.
There are no Android driver, thermal, power, full-page or simultaneous spectral
capture measurements.
