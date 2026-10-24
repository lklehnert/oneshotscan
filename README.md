# flatscan-1shot

Research prototype for indexed document-marker detection and explicit geometric
resampling. A compact detector predicts marker locations; the restoration stage
samples the registered original RGB image through a geometric backward map.

The repository includes a synthetic renderer, training and evaluation commands,
ONNX and full-integer TFLite export, two acquisition models, and a fragment-shader
sketch. The measured experiments use small synthetic datasets. There has been no
Doc3D/UVDoc training, official real-document benchmark, or Android hardware test.

## Current status

The default 9 × 7 detector has **47,344 parameters** and processes 512 × 512 RGB
inputs. The material-grid smoke run produced a 238,908-byte ONNX file and a
102,784-byte INT8 TFLite file. Both material and projected INT8 exports fail the
held-out quantization quality gate because of rare, large coordinate changes.
These artifacts are experimental, not deployment-qualified.

The material-grid test has a 2.60 px accepted-node median error and a 20.61 px
95th percentile, with 42.8% visible-node recall at a 3 px tolerance. The learned
projected-grid path rejects all 16 test reconstructions. See the
[results report](docs/results.md) for denominators, ablations, rejection rates,
and the distinction between oracle and learned geometry.

## Acquisition models

- **Material grid:** printed or otherwise attached markers have known page
  coordinates. Their indexed image locations define a 2D page-to-image map.
  This path does not claim metric 3D recovery from a single view.
- **Projected grid:** indices identify calibrated projector rays. Camera and
  projector calibration permit triangulation, followed by intrinsic mesh
  flattening. Projector indices are not page coordinates. This prototype
  requires a complete, validated 3D grid and rejects missing depth.

Both paths require externally identified reference anchors. Synthetic corner
codes are rendered, but a real code decoder and a general grid-index solver are
not implemented. The CLI checks supplied anchors against predictions.

An invisible marker channel and clean RGB must be spatially registered. Separate
UV and visible exposures require a static scene; a simultaneous one-shot device
needs suitable acquisition hardware. A conventional phone RGB photo does not
supply those channels automatically.

## Install and validate

Python 3.11 or later is required. The recorded environment used Python 3.13.5 on
Linux x86-64; exact measured package versions are in
[`docs/smoke-results.json`](docs/smoke-results.json).

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[train,export,tflite,test,mat]'
.venv/bin/python -m pytest -q
.venv/bin/python -m black --check src tests scripts/summarize_results.py
bash -n scripts/reproduce_smoke.sh
glslangValidator -S frag shaders/bilinear_grid.frag
```

The base package installs geometric processing dependencies. The `train`,
`export`, `tflite`, `mat`, and `test` extras enable their respective workflows.
TensorFlow's tested TFLite interpreter emits a deprecation warning; production
LiteRT migration still needs validation.

## Reproduce the smoke experiments

Run from the repository root, using new output directories:

```bash
PYTHON=.venv/bin/python RUN_ABLATIONS=1 \
    bash scripts/reproduce_smoke.sh \
    data/reproduction-01 artifacts/reproduction-01
```

The script runs foreground jobs with bounded training steps and two CPU threads.
It generates geometry-disjoint datasets, trains and calibrates the detector,
exports both formats, measures held-out detection, and runs geometric comparisons.
`RUN_ABLATIONS=1` adds offset and topology ablations. Export reports retain a
`quality_gate: fail` result; a successful conversion is not a quality pass.

Existing dataset manifests and export artifacts are protected against accidental
replacement. Do not rerun this script into an existing experiment directory.
Training is deterministic within the tested setup; timings and numeric results
can change with hardware and library versions.

The recorded run directories are `artifacts/smoke-1000/`,
`artifacts/ablation-no-offsets/`, `artifacts/ablation-no-topology/`,
`artifacts/projected-500/`, and the geometry directories listed in the results
report. Datasets and binary artifacts are ignored by Git. The JSON snapshot
contains their hashes and summary evidence.

## Restore a registered capture

Supply anchors identified independently of the model, using the schema in
[Data and capture contracts](docs/data.md). A material-grid checkpoint expects
material indices; projected-grid weights cannot be substituted.

```bash
.venv/bin/flatscan infer \
    --checkpoint artifacts/smoke-1000/calibrated.pt \
    --mode material \
    --image capture/markers.png --source capture/original-rgb.png \
    --anchors capture/anchors.json \
    --width 1024 --paper-width 210 --paper-height 297 \
    --method bilinear --filter anisotropic \
    --output artifacts/capture-restoration
```

This command uses PyTorch inference. The INT8 evaluation command is separate;
there is no Android application or native TFLite restoration frontend yet.

Restoration writes `restored.png`, `valid.png`, `observation-support.png`,
`detected-nodes.png`, `backward-map.npz`, and `diagnostics.json`. Interpolated
geometry does not restore text hidden by a finger or recover characters covered
by visible ink. The optional marker-inpainting helper exposes its changed mask;
it is not used by the default restoration command.

## Technical documentation

- [Architecture and geometric assumptions](docs/architecture.md)
- [Data, calibration, anchors, and dataset access](docs/data.md)
- [Evaluation protocol and comparison boundaries](docs/evaluation.md)
- [Measured smoke results](docs/results.md)
- [Shader interface and integration requirements](docs/shader.md)
- [Primary-source passages and instruction audit](docs/research-evidence.md)

Primary dataset and method references are linked in the data and evaluation
documents. No third-party datasets or pretrained baseline weights are bundled.
