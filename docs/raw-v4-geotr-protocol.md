# Frozen original DocTr / GeoTr v4 geometry protocol

This is an isolated **non-commercial research** comparison, not production
integration, training, an independent test set, or a claim that the fold is fixed.
All 50 UVDoc, 3 native compositions and 12 WarpDoc captures are consumed
development/regression examples. Locked UVDoc sessions 12/13 remain unopened.

## Provenance and licensing

Original source: <https://github.com/fh2019ustc/DocTr>, commit
`044648919b6b28f2cb1b288db6d8fd97749db537`, tree
`251cef245b93ed368a7915ed46cd0e12f17f708d`. Fetched source bodies are verified
against their Git blob SHA1, with SHA256 recorded separately. This is the original
1296-query, six-layer encoder/decoder GeoTr, **not DocTr++ or UVDoc fine-tuning**.

The official README links <https://huggingface.co/spaces/HaoFeng2019/DocTr>.
Use its public, ungated revision `4cbf82a717193f1debca75c6cd6bb66e50c1fbe4`:

* `model_pretrained/geotr.pth`, 103,072,108 bytes, SHA256
  `83379101c03bb76195a9b8e2e03d906ceec102fea8738aa4190477c58032bccb`.
* `model_pretrained/seg.pth`, 4,715,923 bytes, SHA256
  `cb79fdec55a5ed435dc74d8112aa9285d8213bae475022f711c709744fb19dd4`.
  Reuse the unchanged local checkpoint only after this exact hash check.
* Do not acquire or execute `illtr.pth` or any illumination/RGB decoder.

Author Hao Feng's upstream LICENSE.md is restrictive non-commercial,
attribution and same-license share-alike; commercial use requires prior written
permission. The Space's conflicting MIT metadata **does not override it**.
Retain the upstream license and Facebook positional-encoding copyright notice.
Nothing from this workstream is added to the production package, CLI or wheel.

Transfer budget: the single 103,072,108-byte geometry checkpoint plus at most 10 MiB
of bounded primary-source metadata/source. No additional checkpoint/mirror sweep,
Doc3D gate, account/token bypass, demo uploads, or unsafe pickle fallback.

Both checkpoints are legacy torch saves. Parse all five metadata pickle streams
with pickletools, allowing only OrderedDict, tensor rebuilding and Float/Long
storage globals; reject dynamic globals. Then `torch.load(weights_only=True)`
on CPU and **complete strict loading**, stripping exactly `module.` geometry or
`model.` segmentation prefixes. Never merge partial states into random weights.

## Fixed inference, defined before regression scores

Input is only decoded, EXIF-oriented uint8 RGB. The predictor takes no path,
identifier, annotation, digital reference or benchmark metadata. Batch 1,
float32 network inference, eval/inference mode, two CPU threads. Preserve upstream
float64 `/255` OpenCV bilinear resize to 288x288 then float32 CHW, U2NETP foreground
threshold strictly greater than .5, and masked-RGB GeoTr input.
The shared photo reader transports bytes as float32/255; round-to-nearest after
multiply-by-255 restores the exact original bytes for upstream preprocessing
(tested exhaustively for all 256 byte values). Rendering keeps the unchanged
reader output, not the analysis resize or segmentation-masked RGB.

Preserve original analysis backward coordinates and published normalization
`g = (2*(bm/286.8)-1)*.99`. Resize each normalized coordinate channel by OpenCV's
half-pixel bilinear rule to the photograph's native dimensions and apply the
published 3x3 box blur (default reflect101 border). Convert source coordinates as
`(g+1)/2 * (W-1,H-1)`; original RGB grid sampling is endpoint-aligned.

**Representation adaptation:** endpoint-bilinearly resample this native coordinate
field to a fixed 289x289 lattice for persistence, validation and rendering. This
is an explicit coordinate-field approximation, not exact reproduction of every
native-resolution upstream sample. Preserve 288x288 analysis coordinates too.
No RGB is sampled during this conversion. The shared renderer later samples the
original full-resolution RGB once; no whitening, texture generation, sharpening,
illumination correction, reference copying or rendered-RGB feedback.

The only architecture edits are relative imports, device-local tensors replacing
three hardcoded CUDA allocations, explicit meshgrid ij indexing, removal of an
unused torchvision import and unused main demonstration, and readable formatting.
Layer shapes, parameter keys and mathematical network operations remain unchanged.

Two predeclared arms run for **every** photograph, never per-photo model choice:

1. `geotr`: the original model's material chart without domain registration.
2. `geotr-uvdoc-chart`: the identical GeoTr field, with only its domain quarter-turn
   registered to the full-frame **predicted** published UVDoc anchor. On the fixed
   45x31 endpoint lattice choose the earliest of four turns minimizing mean source
   pixel Euclidean distance to that prediction. No reference/annotation is used,
   no coordinates are blended, and there is no UVDoc fallback. Report all four
   distances and the selected turn. This is source-only prediction registration,
   **not reference-dependent C4 scoring**; the unregistered arm is retained.

The anchor uses unchanged `RGBGridPredictor` and published checkpoint SHA256
`7e90861b8a516eb4bc51f84bd889cb77275743d2d1d3ca8091951ec9f2b7da23`.
Do not interpret its auxiliary normalized shape as camera depth.

## Freeze, failures, rendering and score

Before image inference freeze hashes of protocol, predictor, vendor, loader,
comparison/scoring/rendering code, licenses and checkpoints in the new run root.
Require actual CUDA matmul preflight and CUDA model inference, never CPU fallback.
`cip4b2` failed managed-VM NVIDIA preparation (driver 615.71.10, HTTP404) before
command execution. Parent subsequently released `cip4b1` after its GPU freeze.
Use only that coordinated host, two threads/batch 1; do not modify host drivers.

Copy both frozen v2 `balanced` and `framed` controls for all 65 cases, preserving
declared failures, including missing balanced rotate-0001. Freeze every arm for
every capture before opening any reference. Source photograph hashes must match
the old reports. Retain rejected maps, diagnostics, analysis maps and all failures;
do not substitute another arm or silently omit a case. Nonfinite/inference
ValueErrors are explicit failures; other runtime problems leave an incomplete run.

Use unchanged `scripts.compare_raw_v3_learning.store_map`, grid checks and
`score`. Render all native/WarpDoc and UVDoc00000–00003 for every valid arm,
1200 px long edge, using only original RGB. Any supplementary unrendered maps
still count in all-case metrics. Copy the protocol and hash every frozen file.
Only after complete 65-case `freeze.json` may `score` open references.

Score UVDoc 45x31 and native 89x61 in the **fixed native chart**; no target-minimized
C4, reflection, per-arm gauge choice or historical gauge-dependent comparison.
Rejected/outside nodes receive source-diagonal penalties. WarpDoc uses unchanged
common SIFT matches, calibration-only per-arm affine, held-out errors/support
penalties and fixed framed-baseline fold tiles. This is a sparse interior proxy,
not dense truth or evidence that a visible crease is correct. Preserve zero-match
cases and report all five specifically requested cases separately.

After scoring replay every saved scan/mask exactly from the unchanged original
RGB and frozen coordinates, verify all frozen hashes and control maps/failures,
and reproduce coordinate postprocessing from each saved analysis map. No source,
protocol, prediction, threshold or chart-rule edits after regression scores.
