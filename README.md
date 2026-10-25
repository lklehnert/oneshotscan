# flatscan-1shot

Indexed document-marker detection followed by explicit geometric resampling of
registered original RGB pixels. The current research system combines a compact
CNN with native-resolution marker centroids, coded references and a geometric
lattice solver.

## Visual examples

Each pair shows the original UVDoc RGB input on the left and our saved INT8
scan on the right. Inference also uses a separately rendered marker exposure;
the RGB image alone is insufficient. Outputs cover the predefined interior
region, so page margins and some edge content are cropped.

### Good results

**Folded page — `00001`.** Text lines are straightened while the lettering and
illustration are resampled from the original RGB image.

<table>
  <tr><th>Original RGB input</th><th>Our INT8 scan</th></tr>
  <tr>
    <td>
      <img src="docs/examples/00001-original.png" width="360"
           alt="Original folded page with tilted text lines and an illustration">
    </td>
    <td>
      <img src="docs/examples/00001-scan.png" width="360"
           alt="Our scan of the folded page with straightened text and illustration">
    </td>
  </tr>
</table>

**Curved page — `00023`.** The curved sheet is rectified into a rectangular
interior crop. Some illumination gradient remains.

<table>
  <tr><th>Original RGB input</th><th>Our INT8 scan</th></tr>
  <tr>
    <td>
      <img src="docs/examples/00023-original.png" width="360"
           alt="Original curved page headed Ice for Commercial Purposes">
    </td>
    <td>
      <img src="docs/examples/00023-scan.png" width="360"
           alt="Our rectified scan of the curved page with aligned text lines">
    </td>
  </tr>
</table>

### Bad results: shadows and readability

These cases pass the geometric checks, but their appearance remains poor.
The current pipeline retains captured shadows, uneven lighting and limited
source detail; it performs no lighting normalization or content reconstruction.

**Crumpled page — `00016`.** Crumple shadows remain across the table of contents,
and small text is difficult to read after rectification.

<table>
  <tr><th>Original RGB input</th><th>Our INT8 scan</th></tr>
  <tr>
    <td>
      <img src="docs/examples/00016-original.png" width="360"
           alt="Original crumpled contents page with strong crease shadows">
    </td>
    <td>
      <img src="docs/examples/00016-scan.png" width="360"
           alt="Our scan still showing crumple shadows and hard-to-read small text">
    </td>
  </tr>
</table>

**Uneven lighting — `00041`.** Straightening preserves the strong shadow and
bright lower-right region, leaving a visibly uneven scan.

<table>
  <tr><th>Original RGB input</th><th>Our INT8 scan</th></tr>
  <tr>
    <td>
      <img src="docs/examples/00041-original.png" width="360"
           alt="Original folded document with a dark upper area and bright lower corner">
    </td>
    <td>
      <img src="docs/examples/00041-scan.png" width="360"
           alt="Our scan with corrected geometry but the same uneven lighting">
    </td>
  </tr>
</table>

These four cases were selected for illustration after the frozen evaluation;
they do not replace the full-test measurements below. Original-image previews
are resized for display. Scan PNGs are byte-for-byte copies of the saved
801 × 541 outputs, without enhancement. See the
[example sources and per-case measurements](docs/examples/README.md).

## Measured status

The selected detector was trained on **774 UVDoc geometries**, with **126
session-held-out validation captures**, using the remote RTX 3070. Its marker
channel is a rendered hierarchical pattern on UVDoc geometry, using dot
appearance estimated from training captures. No other training dataset was used.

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
The result covers an interior material rectangle, not the whole page. See the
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
- Desktop processing takes about 902 ms median from resident input arrays to
  an 801 × 541 output. Model-only TFLite invocation is about 7 ms. There are no
  Android latency, thermal, delegate or memory measurements.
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

Install a CUDA-compatible PyTorch build for GPU training. The recorded full
suite has 336 passes and four CUDA-only skips in the CPU environment; three
selected deterministic-backward regressions also passed on the real GPU.
The TensorFlow interpreter emits a deprecation warning; LiteRT migration needs
separate qualification.

## Restore a registered marker/RGB pair

The demonstrated profile expects the same hierarchical pattern, coded reference
layout, camera pixel scale and externally known orientation as the UVDoc-derived
captures. `uvdoc-canvas` pads a native-scale crop to the training camera canvas;
it is camera-specific, not a general arbitrary-camera normalization.

```bash
PYTHONPATH=src .venv/bin/python -m flatscan infer-uvdoc \
    --checkpoint artifacts/uvdoc-research-freeze-v2/detector.pt \
    --tflite artifacts/uvdoc-research-freeze-v2/detector.int8.tflite \
    --image capture/markers.png --source capture/original-rgb.png \
    --canonical-orientation --reference-mode coded --constrain-references \
    --centroid-mode components --direction-mode macro-tps \
    --input-frame uvdoc-canvas --width 541 --height 801 --filter bilinear \
    --output artifacts/capture-restoration
```

Both inputs must have registered dimensions and unchanged page pose. UVDoc uses
separate marker and regular-light exposures. Simultaneous one-shot acquisition
requires suitable spectral hardware; an ordinary phone RGB photo does not
provide these channels automatically.

The CLI saves `restored.png`, `valid.png`, `observation-support.png`,
`backward-map.npz`, `diagnostics.json` and `marker-graph.json`. A frozen benchmark
CLI audit confirmed every output uint8 pixel equals independent resampling of
the original source through the saved map. Occluded text remains unavailable.
No content generator, marker inpainting or paper-grain synthesis is used.

## Reproduce and inspect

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
