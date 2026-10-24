# Evaluation protocol

## Detector measurements

All recorded smoke tests use 512 × 512 input, a 9 × 7 indexed grid, confidence
threshold 0.5, and a 3 px localization tolerance. Metrics use original image
pixel coordinates after resizing predictions back to the input plane.

`detection_metrics` distinguishes:

- **Accepted localization median/p95:** same-index Euclidean errors among
  accepted visible nodes. These are conditional metrics; report recall too.
- **Raw visible median/p95:** all visible same-index outputs, without confidence
  rejection, pooled by `evaluate_detector`.
- **Visible recall:** accepted, visible, correctly indexed nodes within tolerance
  divided by all visible nodes.
- **Precision:** the same success count divided by all accepted outputs,
  including outputs for invisible nodes.
- **Index error rate:** wrong nominal labels among one-to-one spatial matches
  within 5 px, using a Hungarian assignment with explicit unmatched choices.
  This excludes distant/unmatched outputs and is not an all-output error rate.
- **Brier/ECE:** confidence calibration against visible, correctly localized
  success. ECE is available per image; the aggregate report retains Brier.

An accepted coordinate for an invisible node is a **guess**, not a recovered
observation. The helper records an occluded-coordinate guess rate when ground
truth remains finite. A visibility-conditioned score does not establish that
hidden text has been recovered. No real occlusion-recall measurement is claimed.
Undefined conditional metrics are JSON `null`, not zero-error successes.

Training selects the best checkpoint on validation data. Confidence calibration
uses validation only. Representative INT8 inputs come from training; decoded
quantization drift is checked on validation. Frozen test data supplies the
reported test scores. Geometry identity, rather than texture or photograph
filename, separates splits. The recorded runs use one seed and a small shape
family; no statistical significance is inferred.

## Geometry and image measurements

`geometry-benchmark` currently requires synthetic material-grid samples with
known source geometry. It compares a four-corner homography, confidence-weighted
bilinear and TPS maps, an oracle-crease fit, and a dense ground-truth reference.
The reference is diagnostic privileged information, not a detector result.

There are separate tracks for oracle node coordinates and learned coordinates
with oracle external corner identities. A failed anchor check rejects a sample.
Every method reports successes and rejections. Mean map errors average
per-sample medians or p95 values over successful reconstructions; they are not
pooled-pixel quantiles. Report coverage and rejection counts alongside them.

Image comparisons retain both shaded original RGB and privileged unshaded RGB.
The latter isolates lighting effects using simulator ground truth; it is not
an estimated illumination correction. MAE/RMSE use valid pixels. Full-output
MS-SSIM includes white invalid fill and compares with the resized flat texture.
Even the dense reference can have MS-SSIM below one because rendering,
resampling, occlusion, and discretization remain in that comparison.

`projected-benchmark` reports oracle and learned calibrated reconstruction,
including all rejection reasons. Its raw visible 3D diagnostic is computed
before anchor and flattening gates and must not be described as accepted
reconstruction accuracy. Coverage is the illuminated patch only.

## Metric names and official protocols

The [UVDoc paper](https://arxiv.org/html/2302.02887) separates MS-SSIM,
local distortion (LD), aligned distortion (AD), H-line/V-line straightness,
and OCR edit distance (ED)/character error rate (CER). ED is not a line metric.
“Aligned-ED” is not the canonical name of the paper's AD metric.

This repository implements five-scale Wang-style MS-SSIM and synthetic
coordinate-line straightness via inverse-map point tracking. They are not
bit-identical replacements for the official MATLAB image metrics or UVDoc's
raster-line evaluation. The Unicode code-point Levenshtein/CER helper applies
no implicit normalization; no OCR engine was run for these experiments.
Official LD, AD, benchmark raster-line metrics, and OCR evaluation are not
implemented end to end here.

For paper comparisons, use the
[official UVDoc prediction/evaluation tools](https://github.com/tanguymagne/UVDoc)
and pin the benchmark files, exclusions, alignment, resolution, MATLAB version,
OCR version, languages, and preprocessing. Its repository documents a correction
to original UVDoc benchmark results: some original MS-SSIM/AD results used half
the benchmark, with corrected full-benchmark results supplied there. Do not mix
those tables.

The [DewarpNet repository](https://github.com/cvlab-stonybrook/DewarpNet) also
notes MS-SSIM differences across MATLAB releases. DocUNet's
[official page](https://www3.cs.stonybrook.edu/~cvl/docunet.html) provides its
reference evaluation. Similar metric names do not establish comparable scores.

## Comparison baselines

The implemented comparisons are the four-corner homography, bilinear/TPS
interpolation without a metric 3D isometry term, and privileged geometry/crease
references. Metric refinement and intrinsic flattening have unit tests, but
there is no full real-data isometry-prior ablation.

[DewarpNet](https://github.com/cvlab-stonybrook/DewarpNet),
[UVDoc](https://github.com/tanguymagne/UVDoc), and
[DocTr++](https://github.com/fh2019ustc/DocTr-Plus) are external learned mapping
baselines. UVDoc predicts geometric grids; DocTr++'s
[inference source](https://raw.githubusercontent.com/fh2019ustc/DocTr-Plus/master/inference.py)
uses a predicted backward map to resample original pixels. They should not be
classified collectively as content generators or assumed quality upper bounds.
Their weights and official evaluators were not run here. Compare on matched
inputs and disclose the marker system's additional measurement channel.

[Brown and Seales, ICCV 2001](https://doi.org/10.1109/ICCV.2001.937649) is a
structured-light reference. The 0.25 mm figure in the project proposal was not
verified from the primary paper during this work and is not a measured accuracy
of this implementation. Physical accuracy requires calibrated hardware and a
traceable reference surface.

## Runtime and deployment validation

CPU timings isolate model forward or TFLite `invoke()`, with warmup, bounded
repetitions, and two threads. They exclude image acquisition, resize, tensor I/O,
decoding, geometric solving, and resampling. PyTorch process RSS includes its
runtime and is not model working memory. No mobile peak-memory measurement,
Android delegate compatibility test, thermal test, or end-to-end latency exists.

Export's decoded drift gate requires validation p95 ≤ 1 px, maximum ≤ 8 px,
confidence MAE ≤ 0.03, and threshold-flip rate ≤ 1%. These are explicit prototype
guards, not a scan-quality certification. Both recorded INT8 exports fail the
maximum-error limit. Conversion success and small average drift are insufficient
for deployment when a periodic heatmap can switch to another peak.
