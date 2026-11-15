# Projective normalization: completed negative control

This research-only branch infers a quadrilateral from pinned MBD foreground,
normalizes global perspective in disposable analysis RGB, predicts local UVDoc
geometry, and composes coordinates back into the original photograph. It does
not recover metric aspect or use reference images. The fixed design is in
[`raw-v3-projective-protocol.md`](../../docs/raw-v3-projective-protocol.md).

Both fixed arms used the projective path on58/65 captures; seven used unchanged
v2-framed fallback. Both used it on `fold-0001`. The all65 freeze preceded the
separate fixed-chart/common-SIFT scorer. Independent audit reproduced **75 exact
original-RGB/support pairs** and all saved dense/pooled/fold-tile statistics.

| UVDoc50, all69,750 fixed-chart queries | Median source px | p95 source px |
|---|---:|---:|
| v2 balanced | 4.687623 | 13.153307 |
| v2 framed | 4.770169 | 15.214752 |
| projective fast | 7.670001 | 33.749907 |
| projective balanced | 8.023121 | 32.134743 |

For `fold-0001`, held-out sparse errors / reference diagonal:

| Arm | Median | p95 | Maximum |
|---|---:|---:|---:|
| v2 balanced | 0.003724098 | 0.012793681 | 0.024071591 |
| v2 framed | 0.002294620 | 0.007778689 | 0.043058289 |
| projective fast | 0.003842042 | 0.009089003 | 0.039462279 |
| projective balanced | 0.004589020 | 0.010428293 | 0.038455210 |

Neither improves framed v2's typical/tail proxy errors. Both return positive-cell
maps on all65 inputs, but `rotate-0001` has zero feature matches: avoiding v2
balanced's rejection is not evidence of correct geometry. Broad regression and
mixed fold metrics do not justify production use. No visual approval is claimed.

## Reproduce

Use Python3.12 and the pinned dependencies/checkpoints from the other controls.
Supply genuinely working CUDA for freeze; run from the repository root with
a new output directory, never overwriting completed runs.

```sh
export PYTHONPATH=src:.
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MALLOC_ARENA_MAX=2
python scripts/compare_raw_v3_projective.py freeze \
  --output artifacts/raw-v3-projective/regression-v1
python scripts/compare_raw_v3_projective.py score \
  --output artifacts/raw-v3-projective/regression-v1
python scripts/audit_raw_v3_followup.py \
  artifacts/raw-v3-projective/regression-v1 \
  --report artifacts/raw-v3-projective/parent-regression-audit.json
```

Production code, upstream hash pins and previous archives are unchanged.
Corner ordering is not reading orientation. Support and local Jacobians are
not page-coverage/global-injectivity certificates. These are consumed cases,
not independent validation; no parameter was retuned after scoring.
