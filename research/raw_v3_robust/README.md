# Perspective augmentation with a fixed geometry teacher

Research-only follow-up to the negative head/full fine-tuning controls. It is
**not integrated into the scanner and is not a claimed fold-0001 fix**.
The exact, pre-training experiment is in
[`raw-v3-robust-protocol.md`](../../docs/raw-v3-robust-protocol.md).

## What changes

The network still predicts a 45×31 backward coordinate map, not RGB. Training
adds analytic source homographies, consistent measured/teacher coordinate
transforms, random canvas backgrounds, and stronger appearance variation. A
frozen copy of the published UVDoc model supplies a deliberately imperfect
preservation loss. It is not additional ground truth. No benchmark photo or
reference enters training, and no target-dependent material-chart alignment
is used in selection or regression scoring.

The acquisition remains the pinned public 512-training/64-development
UVDoc-final subset described in the main v3 protocol. This split overlaps the
published model's original pretraining. It cannot establish generalization to
unseen real phone photographs. Doc3D is unavailable; no access restriction was
bypassed. Third-party source assets and model files are not redistributed here.

## Reproduction

Run from the repository root with Python 3.12, the project's `scan`, `docres`,
`train`, and `test` extras, and a genuinely functional CUDA installation.
The recorded environment uses torch 2.7.1+cu118, NumPy 1.26.4, SciPy 1.14.1,
OpenCV-contrib-headless 4.10.0.84, Pillow 11.3.0, and h5py 3.12.1. The upstream
UVDoc and MBD checkpoints must already be obtained and match the production
hash pins; inference never downloads a checkpoint.

Acquire the bounded public corpus with `scripts/fetch_raw_v3_training.py` as
documented in the main v3 protocol. Set `DATA` to its completed, verified root.
Use a **new** output directory for each invocation below; never overwrite a
completed run or regression freeze.

```sh
export PYTHONPATH=src:.
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

# Executability check only; not a candidate or warm start.
python -m research.raw_v3_robust.train \
  --data "$DATA" --output artifacts/raw-v3-robust/smoke --steps 4

# Fresh published initialization, fixed 2000 updates/evaluation schedule.
python -m research.raw_v3_robust.train \
  --data "$DATA" \
  --output artifacts/raw-v3-robust/perspective-teacher-v1 --steps 2000

# Only after all five development intervals and the global selection exist.
python scripts/compare_raw_v3_followup.py freeze --kind robust \
  --training artifacts/raw-v3-robust/perspective-teacher-v1 \
  --output artifacts/raw-v3-robust/regression-v1

# Separate action: verify the freeze before opening regression references.
python scripts/compare_raw_v3_followup.py score --kind robust \
  --training artifacts/raw-v3-robust/perspective-teacher-v1 \
  --output artifacts/raw-v3-robust/regression-v1

python scripts/audit_raw_v3_followup.py \
  artifacts/raw-v3-robust/regression-v1 \
  --report artifacts/raw-v3-robust/regression-audit.json
```

For an interrupted training process, use the identical command plus `--resume`
only after inspecting the original job and checkpoint. Exact source/config,
device/data identities and optimizer/RNG state are checked. Sources are frozen
for the run; do not reformat them midway. This research control's evaluation
pass is not an arbitrary interrupted-directory repair tool: preserve any
partial evidence instead of deleting or silently overwriting it.

The manifest and source hashes are recorded in `config.json`; interval
predictions are written before opening development labels. `RobustGridPredictor`
recomputes the single global winner, including step zero and earliest ties,
checks all intervals and tensor-safe checkpoint contents, then follows the
unchanged source-coordinate inference path. It does not choose an arm or
checkpoint separately for each capture.

## Verification status

* The separate four-update CUDA smoke and exact tensor-safe resume passed.
* The initial augmentation/learning contract batch passed 13 tests; the
  follow-up interface/selection/regression batch passed 23 tests.
* A combined parent run passed 89 downloader/v3 tests in 36.58 s. CPU oneDNN
  was disabled only in that test process because this managed CPU environment
  can fail primitive creation; CUDA training is not replaced by CPU training.
* The previous head/full archive was independently checked on all65 captures:
  149 rendered RGB/support pairs reproduced exactly from their originals,
  dense errors and all saved aggregate/fold-tile statistics were reproduced.
* The fresh 2,000-update CUDA run completed. An independent development audit
  reproduced all five intervals/320 capture records, checked tensor-safe strict
  checkpoint loading and exact published initialization, and confirmed the
  global winner at update 2,000. Its SHA256 is
  `7b4bdcf84e9ec583fad554671fce8d021041a41d17cd367b228ccda5d1d19c55`.
* Both follow-up all65 freezes and score reports are complete. This branch's
  independent audit reproduced all saved statistics and **88 exact original-RGB
  and support-mask pairs**, including retained failures. It is a negative result.

## Completed result: do not promote

The development64 pooled median/p95 improved from 5.875795/72.370082 to
3.005007/10.868517 source pixels; the globally selected mean capture median
fell from 16.272845 to 3.717394. This did **not** transfer to the consumed
regression set. All UVDoc50 45×31 nodes remain in these fixed-chart scores:

| Arm | Median source px | p95 source px |
|---|---:|---:|
| v2 balanced | 4.687623 | 13.153307 |
| v2 framed | 4.770169 | 15.214752 |
| robust fast | 16.222952 | 145.040639 |
| robust balanced | 16.216857 | 138.432431 |
| robust framed | 16.706686 | 158.565280 |

All three learned arms also reject both WarpDoc rotation captures; v2 balanced
rejects only `rotate-0001`, and v2 framed rejects neither. A valid Jacobian would
not by itself certify localization; rejection avoidance is not a quality metric.

For the named `fold-0001`, all arms support the same 368 common matches, split
184 calibration/184 evaluation. Held-out residuals / reference diagonal are:

| Arm | Median | p95 | Maximum |
|---|---:|---:|---:|
| v2 balanced | 0.003724098 | 0.012793681 | 0.024071591 |
| v2 framed | 0.002294620 | 0.007778689 | 0.043058289 |
| robust fast | 0.003371672 | 0.013827983 | 0.029843001 |
| robust balanced | 0.004139226 | 0.015300040 | 0.029872281 |
| robust framed | 0.003422772 | 0.010611933 | 0.037135508 |

These are noisy sparse proxies after a calibration-only affine fit, not dense
truth or visual approval. The framed arm worsens the typical/tail residuals;
a smaller maximum does not repair the case or justify promotion. All12 WarpDoc
captures remain recorded, including three with no held-out queries/undefined
errors. Native3 fixed-chart results remain separate from historical C4 tables.

Evidence is under `artifacts/raw-v3-robust/`: `development-audit.json`,
`regression-v1/{freeze.json,scores/report.json}`, and
`parent-regression-audit.json`. A CPU supervisor interruption occurred after
the residual audit; robust scoring had completed, and its unchanged audit was
rerun successfully in the already provisioned second VM. No checkpoint,
prediction, threshold, correspondence policy or scoring chart was changed.

All previews are sampled once from the untouched EXIF-oriented original RGB.
Photo-bounds support is not segmentation, confidence, visibility, or proof that
the geometry is correct. Numerical audits are not visual certification.
