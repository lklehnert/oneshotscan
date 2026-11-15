# DocGeoNet v4: bounded availability and conditional geometry-only experiment

## Scope and decision gate

This is a new, isolated follow-up to the completed negative GeoTr experiments.
All prior GeoTr/coarse/v3/v4 sources, protocols, maps and reports remain unchanged.
The parent handles localization/OCR/application work independently. No production
or Git changes, overlapping writes, further delegation or automatic promotion.

First verify the authors' official DocGeoNet repository/project, immutable source
revision, license and public geometry-checkpoint offer. A GitHub/API or model-card
license label does not replace the actual upstream terms. Retain attribution and
any restrictions; no gates, authentication, access bypass or unofficial mirrors.
If relevant official weights, compatible permission or safe complete loading
cannot be established, deliver concrete bounded availability evidence without
pretending to have run a quality experiment.

## Predeclared acquisition bounds

Start at `https://api.github.com/repos/fh2019ustc/DocGeoNet`, a candidate official
author repository, and establish its actual identity from primary evidence rather
than assuming the spelling/owner proves provenance. Follow only relevant links
published by verified authors. Preserve requested/effective URL, HTTP headers,
status, byte count, stderr and SHA-256 of every response body, including failures.

Initial ceiling: 40 metadata/source requests, 16 MiB cumulative response bodies,
and one essential geometry checkpoint of at most 400 MiB. Do not acquire training
datasets or RGB-restoration weights. Check storage quota before material writes;
the initial check on 2026-11-15 18:22 UTC reports home 13677/32768 MiB and shared
temporary storage 7042/65536 MiB. This is a bounded research acquisition, not an
unbounded search. Any necessary budget/protocol change must be disclosed before
additional transfers or predictions; no silent retries or endpoint changes.

No downloaded Python is imported or executed before static source review.
Inspect checkpoint format/globals without unpickling, then use only
`torch.load(..., weights_only=True, map_location="cpu")`, finite tensor checks,
exact documented key normalization and complete `strict=True` model loading.
Never fall back to unsafe pickle, merge partial states or run upstream download/
demo loaders. A failure of these requirements is an honest availability/runtime
limitation, not a reason to bypass them.

## Conditional experiment contract

Only if the gate passes, finalize exact native coordinate/channel/domain and
preprocessing conventions from the pinned official inference code, and test them
on CPU before inference. Freeze the completed protocol and all inference-bound
sources before prediction. Discard any restoration/RGB decoder: output only
geometry and sample the original EXIF-oriented RGB photograph once for the scan.
No reference/annotation/filename-dependent transforms, per-photo model choice,
whitening, texture generation or reference-minimized C4. An optional separate
predicted-anchor registration arm must be declared globally and disclose its
source-only rule; it cannot blend or hide the raw model arm.

Use the unchanged shared `scripts.compare_raw_v3_learning.store_map` four-corner
per-bilinear-cell Jacobian guard at 1e-8 and unchanged shared fixed-native-chart
`score`. Predeclare outputs and failures/fallback policy before execution. Retain
all rejected coordinate proposals, undefined/zero-match queries and both exact
balanced/framed v2 controls. Freeze all 50 UVDoc + 3 native compositions + 12
WarpDoc photos before any new reference scoring. Earlier comparator scores and
user feedback have already been consumed, so this is not an independent new
benchmark. No illumination/RGB-restoration network or reference-dependent gauge.

GPU4b1 may be used only after the parent explicitly releases it following job
`rXc8cz-vUQzaqvr8h`; a pool/free label is not that release. Check current host
occupancy, then prove actual CUDA matrix multiplication before batch-one model
inference. Two CPU threads; no CPU model-inference fallback. Use the persistent
scratch directory `/home/zentrale/scan-tmp`, not standard `/tmp`.

Replay/audit source and checkpoint identities, all coordinate conversions,
controls/failures, original-RGB output and support masks. Report every case and
the requested fold-0001, random-0000, random-0001, rotate-0000 and rotate-0001
specifically. Sparse SIFT improvements or photo-bounds support alone do not prove
paper isolation, correct boundaries, crease removal or rotation success. Require
parent review before any promotion; preserve negative outcomes.

## Assigned new paths only

* `research/docgeonet_v4/**`
* `scripts/compare_raw_v4_docgeonet.py`
* `tests/test_raw_v4_docgeonet.py`
* this protocol
* `artifacts/raw-v4-docgeonet/**`

At initial protocol creation, no DocGeoNet source/weights have been fetched,
imported or executed, and no DocGeoNet predictions or scores exist.

## Finalized global experiment, before any DocGeoNet predictions

Official commit `ead1d371b3c6eefdc054b4d6e633e561c83ef80e` and nine relevant
Git blobs are verified. Author-linked ungated Space revision:
`2718a794285c56d122abb1b72eb42480e5336ae0`. Upstream terms are non-commercial,
attribution and same-license share-alike; the Space MIT card is not controlling.
17 metadata/source requests transferred97566 body bytes. One geometry checkpoint
transferred95196536 bytes, SHA256
`27d7a379a92b4fe5bb347d26ef37da7c9cffbfefb09fcd8705bc9beae26e6146`.
Successful curl/rename preceded guest recovery; independent revalidation confirmed
complete bytes, so no retry occurred. Reuse existing segmentation SHA256
`cb79fdec55a5ed435dc74d8112aa9285d8213bae475022f711c709744fb19dd4`.
Both legacy metadata streams passed a bounded non-unpickling opcode scan; finite
weights-only/strict loading remains a separate required gate.

Use the entire EXIF-oriented photo: uint8 RGB /255 in float64, OpenCV bilinear
resize to256x256, then float32 CHW. U2NETP probability>0.5 masks network input
only, never final scan RGB. Save probabilities and binary masks, not GT. The last
DocGeoNet output is source x/y in the256 analysis chart. Apply exactly
`(2*(bm/255)-1)*.99`, OpenCV bilinear resize x/y to native photo width/height,
then the published default3x3 blur. No extra smoothing, crop, rotation or
post-hoc localization correction.

Store a fixed **45rows x31columns endpoint-bilinear mesh** by sampling the native
coordinate raster at `u*(W-1),v*(H-1)` and converting source coordinates to pixels
`(g+1)/2*(W-1,H-1)`. The shared OpenCV-sampler conversion
`(u*(W-1)+.5)/W` evaluates the same endpoint nodes. This is an explicit coordinate
representation approximation, not a full-native-resolution reproduction. It
follows completed GeoTr coarse-control experience; prior results/feedback were
consumed, not an independent benchmark. Save every full256x256 analysis field.

Arms: `docgeonet` and separate `docgeonet-uvdoc-chart`. The latter chooses the
earliest of four quarter-turns minimizing mean source-pixel distance to a
full-frame predicted UVDoc anchor at common normalized45x31 UV queries. OneCCW
domain turn represents `G(1-v,u)`; odd turns exchange45x31 endpoint knots to31x45
without interpolation or source-channel rotation. Never compare unequal arrays
indexwise. Save all candidate shapes/distances and the raw arm. Analytic tests
cover four directions, asymmetric fields, inverse mapping and positive Jacobians.
No GT, model choice, fallback blending or hidden raw arm.

Inherit the same65 photo identities and both exact balanced/framed controls from
the immutable dense GeoTr archive, not its scores. Preserve missing/rejected
balanced rotate-0001. No fallback for rejected DocGeoNet proposals; retain their
coordinates under the unchanged guard. Unexpected runtime exceptions stop an
incomplete run before new references; do not silently replace predictions.

Render all native/WarpDoc and UVDoc00000–00003 with unchanged long-edge1200
policy, original RGB once, separate photo-bounds support mask. Retain every
available map's four-corner Jacobians and labeled diagnostic overlay. Localization
uses the256 predicted mask,121x81 interior and101samples/edge,3x3 erosion and
Euclidean distance transform; source-to-mask is `(xy+.5)*(256/W,256/H)-.5`.
Enclosed background/edge agreement are predictions, never GT or acceptance gates.

Parent explicitly released4b1 at18:41UTC. All downloads are complete before
offline tests/freeze. No concurrent network or VM-configuration actions on4b1
during GPU work; fresh occupancy and actual CUDA matmul are still required.
