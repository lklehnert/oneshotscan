# DocTr++ geometry-only feasibility protocol

## Scope frozen before source/weight inspection or execution

Investigate the official `fh2019ustc/DocTr-Plus` repository at commit
`2b12e48d5ba24580eaa7e17e12db4057c8ac6058`, its linked official project page
and publicly offered checkpoint provenance. Parent-provided README/commit
metadata in `artifacts/raw-v3-doctr-probe/` are read-only inputs. Physical and
Residual experiments remain complete, immutable and outside this scope.

Exclusive new outputs are `research/doctr_plus/**`, `tests/test_doctr_plus.py`,
this protocol and `artifacts/raw-v3-doctr-plus/**`. Do not modify production,
CLI, existing/frozen sources, v1/v2 archives, parent outputs or Git state.

## Eligibility and acquisition rules

1. Inspect official source, license terms and weight availability before
   executing downloaded code, loading a checkpoint or building an adapter.
2. Preserve exact URLs, upstream commit/blob identities, response status,
   transferred byte counts and SHA256 for acquired metadata/source/checkpoints.
   Total newly transferred response bodies must not exceed 700 MiB. Check the
   configured block/inode quota before any large checkpoint transfer.
3. No photo uploads, authentication/gate/token bypass, access-control workarounds
   or unattributed mirror substitution. Public repository visibility does not
   itself establish a license to redistribute its code or weights. Follow only
   officially linked public resources and respect explicit availability limits.
4. If usable rights or publicly offered weights cannot be established, report
   the exact limitation honestly. Do not invent an adapter outcome, substitute
   original DocTr/DocScanner weights, or infer a weight license from unrelated
   code, dependencies, paper or hosting-platform metadata.

## Conditional geometry-only adapter

If both rights and suitable checkpoints can be established, review all needed
source/import code before any execution. Check checkpoint unsafe globals and
use `torch.load(..., weights_only=True)` exclusively; never allowlist unreviewed
objects or fall back to `weights_only=False`. A blocked load is evidence, not
permission to execute serialized objects.

The isolated adapter must expose geometry only, explicitly document RGB/BGR,
resize/normalization, coordinate order/scale, material chart, map composition,
and endpoint versus half-pixel alignment. Do not relabel a foreign model's map
as endpoint-aligned without deriving and testing the conversion. CPU synthetic
contracts must cover identity, translations, odd dimensions and original-source
render replay. Sample original EXIF-oriented RGB only once for the final image;
never use a model's predicted RGB, illumination correction or resized analysis
texture as final pixels.

No GPU is assigned to this workstream. Do not reserve one until parent
coordinates a new preflight. No training, development labels, regression
results, per-image model/orientation choice or `fold-0001` tuning is permitted.
Parent owns all 65 regression comparisons, production integration and Git.

## Deliverable

Return a bounded provenance/feasibility report with source/URL/hash/license and
transfer-budget evidence, either a tested eligible isolated adapter or concrete
availability reasons. Availability failure is not a measured quality failure,
and CPU coordinate tests without learned weights are not model-quality evidence.
