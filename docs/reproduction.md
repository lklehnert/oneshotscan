# Reproduction and local artifacts

This document describes the archived interior-grid evaluation and its artifacts.
The current CLI defaults to complete-page restoration. See the
[full-page correction](full-page.md) for the separate follow-up results and
current extent options. The original freeze, wheel and research archive retain
the cropped implementation.

## Artifact layout

The measured research freeze is local at:

```text
artifacts/uvdoc-research-freeze-v2/
    freeze.json
    source-snapshot.zip
    detector.pt
    detector.onnx
    detector.int8.tflite
    appearance.npz
    appearance.json
    benchmark-lock.json
    benchmark-index.json
    validation-*.json
    heldout-detection-{float,int8}/
    heldout-restoration-{float,int8}/
    heldout-pair.json
    heldout-qualification.json
    heldout-text/text-report.json
    cli-benchmark-00000/source-pixel-audit.json
    desktop-hybrid-profile.json
    ocr-cache-path-erratum.json
```

The freeze records SHA-256 values for its pinned assets and every maintained
Python inference/evaluation module. Verify it before consuming a model:

```bash
export PYTHONPATH=src
python - <<'PY'
from pathlib import Path
from oneshotscan.benchmark_assets import verify_benchmark_freeze

root = Path('artifacts/uvdoc-research-freeze-v2')
verify_benchmark_freeze(
    root / 'freeze.json',
    root / 'benchmark-lock.json',
    root / 'benchmark-index.json',
)
print('Frozen source and assets match')
PY
```

Do not edit or overwrite the freeze to make a changed implementation pass.
The original pre-test source snapshot is retained even when later helper scripts
or documentation are added. Standalone raw-detector qualification is explicitly
`fail`; the measured `pass` applies to the complete hybrid system.

## Environments and thread settings

See `quality-results.json` for exact evaluation package versions. The run used
separate environments: CUDA PyTorch 2.7.1 for training/float inference, and CPU
PyTorch plus TensorFlow 2.20/ONNX Runtime/h5py for conversion and evaluation.
Tesseract 5.5.0 with the pinned English traineddata is required only for OCR
measurement. The detector does not use OCR supervision.

```bash
export PYTHONPATH=src
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TF_NUM_INTRAOP_THREADS=2
export TF_NUM_INTEROP_THREADS=2
```

The following examples use `python` from the appropriate environment. Install
dependencies through normal reviewed environment setup; no credentials or access
condition bypass is part of these recipes. On the selected remote account,
execution was native and foreground, without containers.

## Recreate development marker exposures and training

Required existing inputs are the imported UVDoc development dataset,
`data/uvdoc-interior-512/manifest.json`, the selectively downloaded raw captures
at `data/uvdoc-raw-development`, and the training-only appearance artifact.
The immutable session protocol and import/download receipts remain with the
local data. Original datasets are not included in the research archive.

This example creates a fresh corpus using the same frozen appearance and pattern:

```bash
python - <<'PY'
from oneshotscan.virtual_uv import prepare_virtual_development

prepare_virtual_development(
    'data/uvdoc-interior-512/manifest.json',
    'data/uvdoc-raw-development',
    'artifacts/uvdoc-research-freeze-v2/appearance.npz',
    'data/uvdoc-hierarchical-reproduction',
    split='development',
    hierarchical_anchors=True,
)
PY
```

The selected training configuration, executed in the CUDA environment, is:

```bash
python -m oneshotscan train \
    --manifest data/uvdoc-hierarchical-reproduction/manifest.json \
    --output artifacts/hierarchical-reproduction-12000 \
    --architecture pyramid --feature-channels 128 --image-size 512 \
    --rows 9 --cols 7 --steps 12000 --batch-size 8 \
    --learning-rate 0.002 --seed 71 --threads 2 \
    --device cuda --gpu-memory-fraction 0.6 --evaluation-interval 1000 \
    --selection-metric worst_photometric_p95_px \
    --native-input --photometric-augment
```

The frozen run's `training-run.json` records the complete configuration, geometry
sets, manifest hash, selected step, device and library version. A fresh run is a
reproduction experiment; do not select its checkpoint on the consumed test set.
The selected `detector.pt` already contains the validated probability encoding,
heatmap floor and validation-only calibration. Re-exporting a newly trained model
requires its own encoding parity, calibration, train-only representatives and
validation drift checks. Integer graph auditing alone is insufficient.

A new evaluation freeze is made by `python -m oneshotscan.benchmark_cli freeze` after
all required validation reports exist. It verifies the 774/126/50 ancestry,
appearance provenance, hybrid gates, negative reference checks and ONNX parity.
The recorded v2 freeze was created before the 50 benchmark images/coordinates
were accessed. That temporal independence cannot be recreated by declaring the
now-consumed cases unseen again.

## Frozen benchmark phases

These commands describe the original fixed evaluation. Use fresh output/data
paths for an independent repeat, preserve all existing evidence, and disclose
that the benchmark is already known. Downloads require explicit per-action
network approval. The bounded downloader selects 400 files, approximately
154 MB transferred, from the public benchmark archive; it excludes UV maps.

```bash
root=artifacts/uvdoc-research-freeze-v2
raw=data/uvdoc-benchmark-raw-v2
dataset=data/uvdoc-benchmark-derived-v2

python -m oneshotscan.benchmark_cli download \
    --freeze "$root/freeze.json" --raw "$raw" \
    --budget-bytes 335544320 --allow-test
python -m oneshotscan.benchmark_cli import \
    --freeze "$root/freeze.json" --raw "$raw" \
    --dataset "$dataset" --allow-test
```

Run float detection in the CUDA environment and integer detection in the
conversion/evaluation environment:

```bash
python -m oneshotscan.benchmark_cli detect --freeze "$root/freeze.json" \
    --dataset "$dataset" --runtime float --allow-test
python -m oneshotscan.benchmark_cli detect --freeze "$root/freeze.json" \
    --dataset "$dataset" --runtime int8 --allow-test

for runtime in float int8; do
    python -m oneshotscan.benchmark_cli restore --freeze "$root/freeze.json" \
        --dataset "$dataset" --runtime "$runtime" --allow-test
done
python -m oneshotscan.benchmark_cli pair --freeze "$root/freeze.json" \
    --dataset "$dataset" --allow-test
python -m oneshotscan.benchmark_cli qualify --freeze "$root/freeze.json" \
    --dataset "$dataset" --allow-test
```

Detection and restoration destinations refuse nonempty outputs. The downloader
can resume only CRC-consistent selected members with matching archive/freeze
provenance. The importer requires a completed verified download.

The frozen OCR evaluator has a documented cache-directory mismatch. Supply only
byte-identical aliases with the maintained compatibility helper, then run OCR:

```bash
python scripts/prepare_frozen_ocr_cache.py --freeze "$root/freeze.json"
python -m oneshotscan.benchmark_cli text --freeze "$root/freeze.json" \
    --dataset "$dataset" --raw "$raw" --allow-test
```

If the OCR stage has already created `protocol.json`, use `--resume`; it requires
the same engine/settings and skips completed per-capture records. The historical
path failure and alias hashes remain recorded. No metric source, model, prediction
or threshold changed to complete that evaluation.

## Profiling and result collection

Profiling uses the first five development crop captures, not test-based choices:

```bash
python scripts/profile_hybrid.py --freeze "$root/freeze.json" \
    --manifest data/uvdoc-hierarchical-crop-validation-512/manifest.json \
    --output artifacts/new-desktop-profile.json
python scripts/collect_quality_results.py --root "$root" \
    --output docs/new-quality-snapshot.json
```

The collector reads the completed reports and original ablation receipts; it
performs no inference or training. Running it requires the original local
experiment tree, including the ablation run reports. The compact research
archive carries the resulting snapshot rather than every experiment directory.
The crop-validation preparation recipe and
its pixel-only bounds receipt are retained under
`artifacts/uvdoc-hierarchical-pyramid-native-12000/prepare_crop_validation.py`.

## Packaging and restrictions

The local research archive includes model assets, the frozen source snapshot,
report JSON, a verified Python wheel, reproduction helpers and documentation.
Create it from the completed local experiment tree:

```bash
python scripts/package_research.py \
    --root artifacts/uvdoc-research-freeze-v2 \
    --wheel artifacts/uvdoc-research-v2-wheels/flatscan_1shot-0.1.0-py3-none-any.whl \
    --output artifacts/flatscan-research-v2.zip
```

The adjacent `flatscan-research-v2.json` receipt records the archive SHA-256 and
size. Every archived member is checked against `manifest.json`, including CRC
validation. Packaging refuses existing output paths and unsafe source paths.
Original benchmark PNGs, textures, raw captures, OCR image exports and OCR
transcripts are excluded. The packaged text report removes only per-method
hypotheses; all numerical measurements remain. Its manifest records the original
report hash and the derived-copy transformation. The original local report is
unchanged. Hashes in `quality-results.json` identify original evidence; use the
package manifest for the sanitized copy's hash.

Extract into a fresh directory and restore the source/freeze layout:

```bash
unzip artifacts/flatscan-research-v2.zip -d flatscan-research-v2
cd flatscan-research-v2
unzip freeze/source-snapshot.zip
mkdir artifacts
mv freeze artifacts/uvdoc-research-freeze-v2
export PYTHONPATH=src
```

With compatible dependencies already installed in the active environment, the
wheel can be installed without fetching additional packages:

```bash
python -m pip install --no-deps \
    wheels/flatscan_1shot-0.1.0-py3-none-any.whl
```

The wheel was installed into an isolated environment and checked independently:
all 45 Python modules matched the freeze, and its CLI output PNG bytes matched
the checkout run. `wheel-validation.json` records that check. The source snapshot
contains the pre-test modules, tests and `pyproject.toml`; later packaging-helper
regressions are included separately. Appearance/model artifacts are research
derivatives; review upstream rights before redistribution. No upload or
publication of the archive was performed.

Installing the Python wheel does not provide TensorFlow/PyTorch native runtimes,
Android delegates or trained assets automatically. The shader is a sampling sketch;
there is no validated native mobile decoder in this package. Keep the reference
checks, graph solver and reject policy with the model. An implementation that
uses raw peak coordinates has the failed standalone qualification, not the
hybrid result.

`scripts/reproduce_smoke.sh` deliberately exits before its historical
synthetic-strip recipe. It must not be used for current training. Historical
smoke scores are preserved in `results-smoke.md` and `smoke-results.json`.
