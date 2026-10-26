# Joint-encoder coordinate-query experiments

Stage 3 has an experimental backend that predicts source-image coordinates for
arbitrary material coordinates `(u, v)` in the closed unit square. It uses two
encoders trained jointly with the coordinate decoder: a boundary encoder with a
32-element vector and a masked-RGB encoder with a 512-element vector. The loss
supervises source coordinates, neighboring coordinate increments and relative
surface shape. There is no image-reconstruction loss.

The encoders run once per photograph. The decoder accepts batches of material
coordinates, and its chunked API reuses the encoded page. Inference currently
queries a regular 89 × 61 lattice for the existing classical rectifier. Arbitrary
coordinate queries are implemented and tested; adaptive inference sampling and
a learned importance heatmap have not been implemented.

## Controlled training

Three runs used the same 778 training geometries, 126 validation geometries,
seed 131, batch size eight, 512 initial queries per page and 8,000 optimizer
steps. The final minibatch of each 778-page epoch contains two pages. Across
8,000 steps, the loader supplies 63,514 page compositions. Each initial query has
two neighboring queries for increment supervision, giving 32,519,168 initial
query samples and 97,557,504 coordinate evaluations per run, including neighbors.
Those samples are drawn from the existing annotated geometry; they do not
increase the number of independent surfaces.

Training uses 774 UVDoc geometries and four non-black examples from the public
Doc3D author sample. Validation uses predicted RGB boundaries and separate
geometry and texture families. Checkpoint selection scores every model on the
same 45 × 31 material coordinates in the 320-square input frame. The full
scanner is then scored at another fixed set of 177 × 121 material coordinates.
Repeated use of this development split prevents interpreting it as an
independent test set.

The uniform run samples material coordinates uniformly. The curvature run
keeps half of those queries uniform and samples the other half using a
second-difference curvature proxy computed from training labels. This is a
training-only sampling ablation; inference has no label-derived heatmap.

The spatial-context adaptation keeps a 24-channel, 16 × 16 feature lattice from
the same RGB encoder. The coordinate decoder samples that lattice bilinearly in
addition to using the global vectors. It uses uniform training queries, so its
comparison with the uniform control isolates this architectural change under
the same training budget. The added feature projection introduces no separate
image encoder.

## Results

| Stage-3 model | Parameters | Accepted / 126 | Mapping p95, input px | Mapping recall within 3 px |
| --- | ---: | ---: | ---: | ---: |
| Selected compact global-context model, 16,000 steps | 690,454 | 125 | 5.531 | 82.44% |
| Global vectors, uniform queries, 8,000 steps | 942,577 | 125 | 5.987 | 81.04% |
| Global vectors, curvature-focused queries, 8,000 steps | 942,577 | 124 | 6.676 | 79.69% |
| Global vectors plus local features, 8,000 steps | 948,105 | 125 | 5.963 | 80.57% |

The three query variants have matched training budgets. The selected compact
reference had twice that budget, so this table does not establish an
architecture-only comparison with it. None of these query checkpoints replaces
the selected scanner assets. Their source maps are less accurate overall, and
the highlighted deep-fold case also remains worse.

For `08_00018_1`, mapping p95 is 10.343 input pixels with the selected compact
model, 12.132 with uniform queries and 12.051 with the spatial-context adaptation.
Increasing the number of output coordinates has not resolved the fold's
prediction error.

### Line-distortion diagnostics

The evaluator also traces annotated horizontal and vertical material lines
through the inverse of each predicted source map. It reports deviation from an
axis and residual curvature after fitting a straight line. Coordinates are
scaled to a 1000-pixel output long edge, making these units independent of output
resolution. Coverage and rejected captures are reported separately. These
coordinate-trace diagnostics differ from UVDoc's official raster-line metric.

| Model | Horizontal curvature median / p95 | Vertical curvature median / p95 |
| --- | ---: | ---: |
| Selected compact reference | 1.597 / 3.448 | 1.566 / 4.213 |
| Uniform queries | 1.760 / 3.302 | 1.834 / 4.287 |
| Curvature-focused queries | 1.660 / 3.342 | 1.708 / 4.238 |
| Spatial-context queries | 1.652 / 3.525 | 1.653 / 4.371 |

Values summarize per-capture mean residuals among accepted scans with usable
lines. All models retained more than 99.99% of the traced points on average.
Differences in accepted captures can affect these conditional summaries; mapping
metrics above include a 320-pixel penalty for every rejected capture.

The global-vector runs require about 208.6 million convolutional and linear
multiply-accumulates for both encoders and 5,429 coordinate queries; the spatial
variant requires about 225.8 million. Their float32 parameters occupy 3.77–3.79 MB.
These counts exclude interpolation, activations and classical rectification.
They do not establish latency or peak memory on a phone.

## Illumination checks

The evaluator can retain the known encoded-RGB composition target for scoring
after inference. This option leaves the input photograph, calibration and saved
selected-model scans byte-identical. The target and corrected scan are sampled
through the same predicted map, with incomplete or edge-clamped bilinear
footprints excluded. The resulting errors measure illumination changes
conditional on geometry. They do not measure physical albedo accuracy or OCR.

For the selected compact pipeline, mean absolute RGB error falls from 0.2787
to 0.0900 on supported pixels. Paper-region error falls from 0.2993 to 0.0721;
ink-region error falls from 0.1798 to 0.1481. The larger remaining ink error is
consistent with the visible print leakage in the illumination field. The report
retains colored-ink, shadow-paper and shadow-boundary errors and pixel counts.

## Reproduction and evidence

```bash
PYTHONPATH=src python -m oneshotscan.latent_query_training \
    --manifest data/oneshotscan-rgb-doc3d-v3/manifest.json \
    --boundary-checkpoint artifacts/oneshotscan-rgb-boundary-3000/best.pt \
    --output artifacts/query-uniform-reproduction \
    --steps 8000 --seed 131 --queries 512
```

Use `--importance-fraction 0.5` for the curvature-focused run or `--local-context`
for the spatial-context run, with a fresh output directory for each run. CUDA
training records checkpoint, corpus and source hashes and saves source snapshots.

```bash
PYTHONPATH=src python scripts/evaluate_photo_scanner.py \
    --manifest data/oneshotscan-rgb-doc3d-v3/manifest.json \
    --camera-metadata data/uvdoc-raw-development/samples/sample_metadata \
    --grid-backend query \
    --grid-checkpoint artifacts/query-uniform-reproduction/best.pt \
    --output artifacts/query-uniform-evaluation
```

Machine-readable checkpoints, report hashes and quality measurements are linked
in [`rgb-query-experiments.json`](rgb-query-experiments.json). The query backend
passes deterministic CPU/CUDA gradient checks, encode-once chunk parity,
material-domain checks, checkpoint loading and fixed-shape ONNX parity. Mobile
GPU delegates, INT8 accuracy and phone latency remain unqualified.
