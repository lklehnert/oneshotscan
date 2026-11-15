# Native-resolution residual research branch

This is an isolated experiment, not a production feature or a claimed fix for
WarpDoc `fold-0001`. See the pre-training specification in
[`docs/raw-v3-residual-protocol.md`](../../docs/raw-v3-residual-protocol.md).
The published UVDoc anchor is frozen; the small zero-head network learns only
bounded source-coordinate corrections with actual native 89×61 supervision.
No RGB is predicted. Local Jacobian/support guards do not prove correct page
coverage or global injectivity. Training/development assets overlap published
pretraining and cannot establish independent generalization.

The fixed 2,000-update experiment has completed. Its single globally selected
checkpoint is update 1,000, not the final update. Full interval results,
regressions, content hashes and audit evidence are described below. The local
handoff additionally remains at `artifacts/raw-v3-residual/README.md`; published
interval/selection records are under
[`residual/training/run-2000`](../../docs/data/raw-scanner-v3/residual/training/run-2000/).
The parent subsequently completed CUDA replay and external regression
comparisons. The small consumed-development gain did **not** transfer; this
candidate is not integrated into production.

## Reproduction

Use the validated CUDA environment on the parent-assigned free host. Never
run on a host with an active parent reservation. The acquired corpus and
published checkpoint must already exist and pass their pinned hashes.

```sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:.
export TMPDIR=/home/zentrale/scan-tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHON=/home/zentrale/scan-gpu/bin/python

$PYTHON scripts/train_raw_v3_residual.py prepare
$PYTHON scripts/train_raw_v3_residual.py train --smoke \
  --output artifacts/raw-v3-residual/smoke-4

# Start afresh, never from whichever four-update smoke happened to look better.
$PYTHON scripts/train_raw_v3_residual.py train \
  --output artifacts/raw-v3-residual/run-2000

# Only for the identical interrupted run/config/source/data identity:
$PYTHON scripts/train_raw_v3_residual.py train --resume \
  --output artifacts/raw-v3-residual/run-2000
```

`prepare` consumes RGB only and persists every frozen anchor before labels.
Each evaluation persists and hashes all raw, accepted and fallback maps before
opening development labels. There is no C4 search or reference-driven map
choice. An unsafe raw proposal incurs a full capture penalty for checkpoint
selection even when its exact anchor fallback remains usable. All cases and
intervals remain recorded; step zero competes in global selection, with earlier
steps winning ties. Failed runs and interrupted evidence must be preserved.

Outputs include `config.json`, a frozen `protocol.md`, immutable interval
checkpoints with content-hash sidecars, atomic recovery checkpoint `last.pt`,
CPU/CUDA RNG and optimizer state, training JSONL, and per-interval prediction
receipts/error arrays/reports. `completed.json` identifies one globally selected
checkpoint. Every load uses `weights_only=True`; changed hashes/configuration
fail instead of silently restarting or changing an executed experiment.

## Parent inference API

```python
from research.raw_v3_residual.predictor import ResidualPredictor

# Read the single selected path from run-2000/completed.json, not per-image scores.
predictor = ResidualPredictor(selected_checkpoint, device="cuda")
result = predictor.predict_frame(original_uint8_rgb)
xy = result["xy"]  # 89×61×2 original-image source pixels
assert result["grid_alignment"] == "endpoints"
```

The result also carries checkpoint/anchor hashes, training step, fallback
diagnostics and the anchor's auxiliary `shape_normalized` (not camera depth).
The adapter resizes only UVDoc geometry analysis. Residual analysis directly
samples original RGB. To render, use `model.render_original(photo, xy, output_hw)`
or the endpoint-aware production renderer; never render the analysis texture.

Parent owns the separately frozen comparisons against balanced/framed v2,
regression captures, integration and Git. Coordinate this before any new
regression scoring. This branch does not select parameters on `fold-0001`, use
WarpDoc references for training, or rewrite historical Physical/C4 outcomes.

## Validation and current status

CPU tests cover zero-head identity, gradients, original-RGB endpoint sampling,
native odd-node supervision, safety fallbacks, fixed-chart penalties,
all-predictions-before-labels, evidence replay/mutation, weights-only RNG resume,
raw texture replay and refusal of CPU training fallback. Experiment outcomes
and exact executed checkpoint selection are recorded under
`artifacts/raw-v3-residual/`; they must be reviewed before any improvement claim.

## Completed parent comparison: negative result

The CUDA audit reproduced all nine training intervals and the selected
inference API, with maximum coordinate disagreement 0.000021190 source px
and exact original-RGB/support rendering. The selected update-1,000 checkpoint
SHA256 is `f97d3f25e227c9953e862c55601192f6f519e33f4b799f434fac3ad9d31f93fc`.
Its development64 selection score fell only from 16.279934 to 15.243951.

The separately frozen all65 comparison includes all three fixed inference arms
and both v2 controls. UVDoc50 uses all 69,750 45×31 fixed-chart queries:

| Arm | Median source px | p95 source px |
|---|---:|---:|
| v2 balanced | 4.687623 | 13.153307 |
| v2 framed | 4.770169 | 15.214752 |
| residual fast | 6.661975 | 16.544312 |
| residual balanced | 6.486911 | 15.196412 |
| residual framed | 6.580296 | 16.994689 |

Only 4/50 capture medians improve for residual-balanced versus v2 balanced.
Native3 is reported in its unchanged fixed native chart, not relabeled to
historical target-selected orientations. WarpDoc fast/balanced retain the
`rotate-0001` rejection; framed retains none. All12 cases/565 held-out sparse
queries remain present, with no errors invented for the three empty cases.

The named `fold-0001` has the same 368 common matches/184 evaluation queries,
all supported. Sparse held-out errors / reference diagonal are:

| Arm | Median | p95 | Maximum |
|---|---:|---:|---:|
| v2 balanced | 0.003724098 | 0.012793681 | 0.024071591 |
| v2 framed | 0.002294620 | 0.007778689 | 0.043058289 |
| residual fast | 0.004563994 | 0.011326317 | 0.024931043 |
| residual balanced | 0.004196950 | 0.012447940 | 0.023979771 |
| residual framed | 0.002385959 | 0.007871713 | 0.043164969 |

There is no demonstrated fold fix: framed worsens all three aggregates and
balanced worsens the median. These sparse reference-assisted measurements do
not certify the unobserved upper-left region or visual quality.

The independent all65 audit reproduced dense errors, all per-capture/pooled/
fixed-fold-tile statistics, artifact hashes and **92 exact original-RGB/mask
replays**. Evidence: `artifacts/raw-v3-residual/audit-cuda.json`,
`regression-v1/{freeze.json,scores/report.json}` and
`parent-regression-audit.json`. The first score process was interrupted by VM
recovery at 64/65 captures; its partial `scores-interrupted-151756` directory
is retained. A fresh complete score used unchanged functions with bounded
native thread counts/malloc arenas. No completed evidence was overwritten.
