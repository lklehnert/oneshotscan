# oneshotscan

> Current geometry evidence is marker-assisted. The measured path below consumes
> a separately rendered marker exposure, which ordinary photographs do not have.
> Its overlays show detections from that exposure. These results do not establish
> RGB-only scanning. The photo-plus-intrinsics front end is being replaced; its
> results must be reported separately from the historical marker-assisted track.

Indexed document-marker detection followed by explicit geometric resampling of
registered original RGB pixels. The current research system combines a compact
CNN with native-resolution marker centroids, coded references and a geometric
lattice solver. A separate, optional U-Net estimates an illumination field to
normalize the full-page scan.

## Visual examples

Each row shows the original photograph with a feature overlay, the complete-page
INT8 rectification, and the same scan after trained U-Net illumination correction.
The magenta points and reference outlines visualize detections from the separate,
rendered marker exposure. They are overlaid for display; these are not photographs
of a physical projector experiment. The pipeline requires registered marker/RGB
channels and known capture orientation.

All four scans include the visible page margins. In `00001`, the title, line
endings and bottom page number `27` remain present after both processing stages.

### Good results

**Folded page — `00001`.** The geometry stage straightens text while preserving
the illustration. Illumination correction removes most of the paper's color cast.
Its OCR-reference disagreement rises from 0.71% to 3.36%, despite the more uniform
appearance; brightness improvement does not guarantee better OCR.

<table>
  <tr>
    <th>Original + feature overlay</th>
    <th>Full-page rectification</th>
    <th>U-Net illumination correction</th>
  </tr>
  <tr>
    <td><img src="docs/examples/00001-features.png" width="280"
             alt="Original folded page with detected feature points shown in magenta"></td>
    <td><img src="docs/examples/00001-scan.png" width="280"
             alt="Complete rectified page including the title, illustration and page number 27"></td>
    <td><img src="docs/examples/00001-unet.png" width="280"
             alt="The same full page after U-Net lighting correction, with its title and footer intact"></td>
  </tr>
</table>

**Curved page — `00023`.** The curved sheet is rectified into a rectangle.
The U-Net correction reduces the remaining illumination gradient while retaining
the title and footer.

<table>
  <tr>
    <th>Original + feature overlay</th>
    <th>Full-page rectification</th>
    <th>U-Net illumination correction</th>
  </tr>
  <tr>
    <td><img src="docs/examples/00023-features.png" width="280"
             alt="Curved page headed Ice for Commercial Purposes with a magenta feature overlay"></td>
    <td><img src="docs/examples/00023-scan.png" width="280"
             alt="Complete rectified page with a visible brown illumination gradient"></td>
    <td><img src="docs/examples/00023-unet.png" width="280"
             alt="U-Net corrected page with a more uniform paper background and the footer retained"></td>
  </tr>
</table>

### Remaining failures: creases and shadow edges

These cases pass the full-page geometric checks. Lighting correction improves
large regions, but narrow creases, hard shadow edges and poorly captured text
remain visible. The correction cannot recover hidden or clipped source detail.

**Crumpled page — `00016`.** Most of the broad pink cast and uneven illumination
are removed. Dark crease lines still cross the contents entries, and some small
text remains difficult to read.

<table>
  <tr>
    <th>Original + feature overlay</th>
    <th>Full-page rectification</th>
    <th>U-Net illumination correction</th>
  </tr>
  <tr>
    <td><img src="docs/examples/00016-features.png" width="280"
             alt="Crumpled contents page with feature detections and strong crease shadows"></td>
    <td><img src="docs/examples/00016-scan.png" width="280"
             alt="Full-page rectification retaining pink illumination and crumple shadows"></td>
    <td><img src="docs/examples/00016-unet.png" width="280"
             alt="Lighting-corrected contents page with residual dark creases through the text"></td>
  </tr>
</table>

**Uneven lighting — `00041`.** The dark upper region becomes much brighter, and
colored citations remain visible. A blue-gray cast and sharp fold shadows remain
near the top and right edge.

<table>
  <tr>
    <th>Original + feature overlay</th>
    <th>Full-page rectification</th>
    <th>U-Net illumination correction</th>
  </tr>
  <tr>
    <td><img src="docs/examples/00041-features.png" width="280"
             alt="Folded document with feature detections, a dark upper half and bright lower region"></td>
    <td><img src="docs/examples/00041-scan.png" width="280"
             alt="Rectified complete page with strong upper shadow and uneven illumination"></td>
    <td><img src="docs/examples/00041-unet.png" width="280"
             alt="U-Net corrected page with brighter text regions and residual hard fold shadows"></td>
  </tr>
</table>

The examples were selected for illustration after evaluation. Middle-column PNGs
are unchanged 881 × 601 full-page outputs. Right-column PNGs are byte-for-byte
copies of the selected U-Net's saved corrections. The U-Net predicts a lighting
field; bounded gains are applied to the existing scan pixels. It does not move
text or synthesize RGB content. See the
[example sources and measurements](docs/examples/README.md).

## Measured status

The selected detector was trained on **774 UVDoc geometries**, with **126
session-held-out validation captures**, using the remote RTX 3070. Its marker
channel is a rendered hierarchical pattern on UVDoc geometry, using dot
appearance estimated from training captures. No other training dataset was used.

### Full-page correction

The default restoration maps the complete observed paper boundary. It preserves
the former interior at the same sampling density and adds the missing margins
from the original source pixels. Accepted scans preserve their interior maps,
validity masks and RGB pixels exactly.

A follow-up regression on the already-consumed 50-case benchmark produced:

| Complete-page measurement | INT8 result |
| --- | --- |
| Accepted scans | 49 / 50 |
| Minimum observed and annotated paper-footprint coverage, accepted scans | 100% |
| Full-page mapping p95, native source pixels | 0.5092 px |
| Added-margin mapping p95, native source pixels | 0.7919 px |
| Float/INT8 full-map p95 / maximum drift, native pixels | 0.0025 / 3.1623 px |

These maps use the full 881 × 601 output grid. Capture `00012` is rejected by the
boundary-cell validity check; it receives no cropped substitute. Development
validation accepted 119 / 126 INT8 scans, with complete footprint coverage for
all accepted pages. [The full-page report](docs/full-page.md) explains the
boundary observations, failure handling and exact interior preservation.
[Full-page evidence](docs/full-page-results.json) records hashes and measurements.

### Historical frozen interior evaluation

Model, renderer, decoder, framing and evaluation settings were frozen before
accessing the independent 50-geometry UVDoc benchmark. On this **derived-marker
research track**, the INT8 hybrid system produced:

| Measurement | Frozen test result |
| --- | --- |
| Accepted document restorations | 50 / 50 |
| Dense markers assigned | 217,697 / 222,750 |
| Wrong dense indices among assignments | 0 |
| Dense marker recall within 1 px, including missing markers | 97.7275% |
| Mapping p95 error in native source pixels | 0.3104 px |
| True-corner homography mapping p95, same source frame | 39.1973 px |
| Float/INT8 final-map p95 / maximum drift, native pixels | 0.0021 / 1.1865 px |

Marker localization above uses the stored 512 × 512 sample frame; map errors
explicitly labeled native use original source-image pixels. Map-error and drift
statistics sample a 321 × 217 output grid; OCR and CLI output use 801 × 541.
These historical results cover the former interior material rectangle. See the
[results report](docs/results.md) for all denominators, baselines, failures and
OCR diagnostics, and [quality-results.json](docs/quality-results.json) for hashes
and machine-readable evidence.

The **216,628-parameter** CNN takes 512 × 512 RGB and exports to a 1,014,771-byte
ONNX file and a 336,320-byte full-integer TFLite file. Native image detail remains
available to the centroid and graph stages. Controlled 1200 × 1200 experiments
are reported in [the resolution ablation](docs/results.md#resolution-ablation).

### Qualification boundaries

- The standalone heatmap detector still fails its rare-peak INT8 drift gate:
  test maximum displacement is 101.31 px. The passing final-map gate applies to
  the complete hybrid system. Substituting raw CNN coordinates is unsafe.
- The 50 test marker exposures are rendered from held-out geometry. This is not
  a test of newly captured UV/NIR hardware or the unmodified RGB-only benchmark.
- OCR-reference disagreement remains substantial despite accurate maps. Human
  transcript CER and official benchmark metrics were not measured.
- The historical interior profile took about 902 ms median from resident input
  arrays to an 801 × 541 output. Full-page end-to-end latency has not been
  benchmarked separately. Model-only TFLite invocation is about 7 ms. There are
  no Android latency, thermal, delegate or memory measurements.
- The demonstrated material-grid path estimates a 2D backward map. Calibrated
  projected-grid triangulation and intrinsic 3D flattening remain separate APIs;
  this result does not establish unique monocular 3D reconstruction.

## Install and validate

Python 3.11 or later is required. Exact measured package versions are recorded
in `docs/quality-results.json`. Training used PyTorch 2.7.1 with CUDA 12.6;
conversion used TensorFlow 2.20 and its TFLite interpreter.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[train,export,tflite,test,mat]'
PYTHONPATH=src .venv/bin/python -m pytest -q
python3 -m black --check src tests scripts
```

Install a CUDA-compatible PyTorch build for GPU training. The historical full
suite had 336 passes and four CUDA-only skips in the CPU environment; three
selected deterministic-backward regressions also passed on the real GPU.
The full-page follow-up suite passed 348 tests with four CUDA-only skips. Its
regressions cover all four margins, curved boundaries, folds, camera-frame
truncation and protection of previously usable pixels.
The current suite, including illumination processing, passed 375 tests with six
CUDA-only skips. Both lighting architectures also passed deterministic backward
checks on the remote GPU.
The TensorFlow interpreter emits a deprecation warning; LiteRT migration needs
separate qualification.

## Restore a registered marker/RGB pair

The demonstrated profile expects the same hierarchical pattern, coded reference
layout, camera pixel scale and externally known orientation as the UVDoc-derived
captures. `uvdoc-canvas` pads a native-scale crop to the training camera canvas;
it is camera-specific, not a general arbitrary-camera normalization.

```bash
PYTHONPATH=src .venv/bin/python -m oneshotscan infer-uvdoc \
    --checkpoint artifacts/uvdoc-research-freeze-v2/detector.pt \
    --tflite artifacts/uvdoc-research-freeze-v2/detector.int8.tflite \
    --image capture/markers.png --source capture/original-rgb.png \
    --canonical-orientation --reference-mode coded --constrain-references \
    --centroid-mode components --direction-mode macro-tps \
    --input-frame uvdoc-canvas --extent page --width 601 --height 881 \
    --filter bilinear \
    --output artifacts/capture-restoration
```

Both inputs must have registered dimensions and unchanged page pose. UVDoc uses
separate marker and regular-light exposures. Simultaneous one-shot acquisition
requires suitable spectral hardware; an ordinary phone RGB photo does not
provide these channels automatically.

The page extent and 881 × 601 dimensions are defaults. To reproduce the old
interior crop explicitly, use `--extent interior --width 541 --height 801`.
A full-page scan requires all four visible boundaries; unsafe or camera-truncated
outlines fail explicitly.

The CLI saves `restored.png`, `valid.png`, `observation-support.png`,
`backward-map.npz`, `diagnostics.json` and `marker-graph.json`. The full-page CLI
audit for `00001` confirmed every output uint8 pixel equals independent
resampling of the original source through the saved map. Occluded text remains unavailable.
No content generator, marker inpainting or paper-grain synthesis is used.

## Illumination post-processing

The 391,443-parameter residual U-Net refines a paper-envelope lighting estimate.
It predicts three illumination channels at 320 × 224; only that field is resized
back to the scan dimensions. Correction applies bounded gains in linear RGB,
leaving the saved geometric scan, map and validity mask unchanged.

Add these options to `infer-uvdoc` to use the trained U-Net:

```bash
    --normalize-illumination \
    --illumination-checkpoint artifacts/illumination-unet-residual-4000/best.pt
```

The result is saved separately as `photometric/corrected.png`, along with the
estimated illumination, confidence, gain-limit masks and a reproducible gain
array. The original `restored.png` remains available. An existing scan can also
be processed independently:

```bash
PYTHONPATH=src .venv/bin/python -m oneshotscan normalize-illumination \
    --image artifacts/capture-restoration/restored.png \
    --valid artifacts/capture-restoration/valid.png \
    --checkpoint artifacts/illumination-unet-residual-4000/best.pt \
    --output artifacts/capture-restoration/photometric
```

Without a lighting checkpoint, normalization uses the classical paper-envelope
baseline. Both methods assume predominantly white paper and preserve unsupported
regions. Large graphics, narrow creases, saturated highlights and deep shadows
remain limitations.

Training used only UVDoc assets: 774 lighting geometries and 132 document
textures. Selection used 126 separate geometries and 27 textures from disjoint
source families. On these validation compositions, mean RGB error fell from
0.2554 without correction to 0.0296 with the residual U-Net; the classical
baseline scored 0.0305.

A post-hoc regression on the already-consumed benchmark retained 49 complete-page
scans and the existing rejection of `00012`. Against its compositing-derived
reference, pooled RGB error was 0.2682 before correction, 0.0505 with the U-Net,
and 0.0498 with the classical baseline. OCR-reference disagreement was 49.73%,
28.91% and 29.21%, respectively. These OCR outputs are diagnostic references;
human transcript CER was not measured. The small U-Net advantage on development
image error did not carry over to benchmark image error, so both methods remain
available. [The illumination report](docs/illumination.md) includes ink-region
errors, shadow-heavy examples, data provenance and reproduction commands.

## Reproduce and inspect

- [Complete-page correction and regression results](docs/full-page.md)
- [Illumination model, measurements and limitations](docs/illumination.md)
- [Reproduction steps and frozen artifacts](docs/reproduction.md)
- [Data, split isolation and capture contracts](docs/data.md)
- [CNN, marker graph and geometric assumptions](docs/architecture.md)
- [Evaluation protocol and qualification gates](docs/evaluation.md)
- [Measured results and negative ablations](docs/results.md)
- [Bilinear-grid shader sketch](docs/shader.md)
- [Primary-source evidence](docs/research-evidence.md)

Training and validation accept only Doc3D/UVDoc source declarations. Doc3D was
not obtained or used in this run. The initial synthetic-strip smoke artifacts
are historical; their training recipe is disabled under the current data
restriction. Historical results remain in [results-smoke.md](docs/results-smoke.md).
Full datasets, original benchmark textures and experiment binaries are excluded
from version control. Selected input previews and saved scans are included under
`docs/examples/` for the comparisons above, with source attribution and hashes.
