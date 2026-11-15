# DocTr++: official provenance and geometry-only feasibility

## Bounded outcome

**No eligible, publicly downloadable trained checkpoint was established from
the checked official resources. No runnable adapter or learned inference was
produced.** This is an availability result, not a quality failure and not a
comparison with v2, Residual, Robust or WarpDoc `fold-0001`.

The official source is
[`fh2019ustc/DocTr-Plus`](https://github.com/fh2019ustc/DocTr-Plus), pinned to
commit `2b12e48d5ba24580eaa7e17e12db4057c8ac6058`, tree
`d1954e9e0881c975e0d0e2a61486db649d3b85b7` (23 recursive entries).
The protocol was recorded in
[`docs/raw-v3-doctr-plus-protocol.md`](../../docs/raw-v3-doctr-plus-protocol.md).
Machine-readable acquisition/static-review evidence is
[`artifacts/raw-v3-doctr-plus/availability.json`](../../artifacts/raw-v3-doctr-plus/availability.json).

### Concrete checkpoint availability evidence

- The official CLI expects `model_pretrained/DocTrP.pth`. The pinned tree has
  **no** `.pth`, `.pt`, `.ckpt`, `.safetensors` or `.onnx` file. Its only entry
  under `model_pretrained/` is a 43-byte `readme.txt`: “Put the pretrained model
  in this directory”. The official README supplies no checkpoint URL.
- The official GitHub releases endpoint returned an empty list.
- In [issue 26, owner reply of 2025-10-11](https://github.com/fh2019ustc/DocTr-Plus/issues/26#issuecomment-3393045504),
  repository owner `fh2019ustc` responds to a request for pretrained weights:
  “无边界矫正商业价值比较大，不会直接开源的。你可以复现一个出来，方法都写的很清楚在论文里，模型py文件也有，写个dataloader和loss不就好了~”.
  In context: boundary-free rectification has considerable commercial value
  and will not be directly open-sourced; readers can reproduce the described
  method using the architecture and their own data loader/loss. The owner
  repeats this in [issue 25 on 2025-11-19](https://github.com/fh2019ustc/DocTr-Plus/issues/25#issuecomment-3550580101).
  These authenticated GitHub `OWNER` associations were distinguished from
  third-party comments, auto-reply text and mirror suggestions.
- The README-linked official project page, `https://project.doctrp.top/`, and
  newer demo, `https://doctrp.docscanner.top/`, both failed DNS resolution in
  this environment. The older `https://demo.doctrp.top/` returned HTTP 200,
  but its Gradio configuration is titled **TextFlow**, not sufficient evidence
  of a DocTr++ checkpoint offer. Its HTML contained no established weight
  download. No inference endpoint was invoked and no image was uploaded.

This does not prove that no checkpoint exists anywhere or can never become
available. It does establish why this pinned official-baseline attempt cannot
currently yield a reproducible local learned adapter. No unofficial mirror,
original-DocTr/DocScanner checkpoint substitution, protected download, server
file probing, token or authentication workaround was attempted.

## License is restrictive, not MIT/permissive

The pinned official
[`LICENSE.md`](https://github.com/fh2019ustc/DocTr-Plus/blob/2b12e48d5ba24580eaa7e17e12db4057c8ac6058/LICENSE.md)
is a custom license, copyright Hao Feng 2024:

- §2.1 permits non-commercial use, copying, modification and distribution.
- §2.2 and §3.2 prohibit commercial use without prior written permission and a
  separate agreement with the author.
- §3.1 requires attribution/link/change disclosure and distribution of modified
  or built-upon contributions under the **same license**; additional restrictions
  are disallowed.
- Its definition of “Algorithm” includes associated code, documentation and
  data. GitHub correctly reports `NOASSERTION`/“Other”, not an MIT license.

The README additionally directs commercial users to `haof@mail.ustc.edu.cn`.
Public source visibility is not commercial clearance, and no checkpoint-specific
license can be inferred for a checkpoint not actually offered. Do not silently
vendor this code into permissively licensed production. Acquired source is
retained as unexecuted provenance evidence with its license, not redistributed
here as a production dependency. The positional-encoding source also carries a
Facebook copyright notice; any future vendoring needs the underlying dependency
attribution review, not simply a blanket new license label.

## Practical static architecture and convention review

The reviewed files are `GeoTr.py`, `extractor.py`, `position_encoding.py` and
`inference.py`. All four passed Python AST parsing, **not execution or runtime
architecture/convention tests**. No package installation or checkpoint load
was needed. The architecture is genuinely different from the residual branch:
256-channel image features, multi-resolution transformer encoder/decoder stages,
81 learned coarse queries and a learned convex flow upsampler yielding a dense
288×288 backward source-coordinate grid.

The pinned inference code specifies:

1. PIL image channels `[:, :, :3]` divided by 255, OpenCV resize to 288×288,
   float32 CHW. Analysis is RGB, not BGR; no ImageNet normalization is applied.
2. `GeoTr` returns absolute x/y analysis coordinates from `coords_grid` plus
   learned upsampled flow. The wrapper normalizes them as
   `g = (2 * bm / 286.8 - 1) * 0.99`.
3. Each normalized coordinate channel is resized to the original photograph's
   W×H using OpenCV's default bilinear, half-pixel resize convention, then
   smoothed with a 3×3 OpenCV box blur.
4. Original RGB is sampled once with `F.grid_sample(..., align_corners=True)`.
   Thus source endpoint coordinates are `xy = (g + 1) / 2 * [W - 1, H - 1]`.
   The final channel reversal is for `cv2.imwrite`, not analysis or geometry.

The constants 286.8 and 0.99 are part of the upstream prescription, **not a
standard identity normalization**. For example, raw `bm=0` maps to normalized
`g=-0.99`, not `-1`; changing these constants or pretending the map-resize stage
uses endpoint interpolation would alter the baseline. A future adapter must
derive/test the full resize/blur/composition chain and original-RGB replay,
including odd output sizes, before assigning endpoint-alignment metadata. No
such tested adapter is claimed here in the absence of eligible weights.

### Upstream execution and load risks found without executing it

- The official loader calls `torch.load(path, map_location='cuda:0')` with no
  explicit `weights_only=True`; requirements pin Torch 1.5.1, whose loading
  behavior is not a safe tensor-only policy. It must not be run unchanged.
- It strips the first seven characters of every checkpoint key, filters by
  existing model keys, and merges into an initially constructed state dict.
  Unmatched/missing pretrained keys can therefore leave random initialization
  silently, despite the eventual `load_state_dict` call. An eligible adapter
  would need reviewed exact-prefix handling and strict complete state matching.
- In `rec`, `GeoTrP = GeoTrP().cuda()` shadows the module-level class with a
  local assignment. Python treats the right-hand `GeoTrP` as an uninitialized
  local variable, so the CLI as written has an `UnboundLocalError` risk before
  learned inference. This was identified statically, not by running it.
- Requirements request old Torch/CUDA and other pinned packages. They were
  **not** installed merely to inspect the architecture.

There was no checkpoint to scan for unsafe globals or load safely. No
`weights_only=False`, unknown-global allowlisting, downloaded-code execution,
GPU access, label/regression scoring, photo upload, source substitution or
production/Git edit occurred.

## Reproduction and evidence

Acquired response headers, requested/effective URLs, status/exit codes, transfer
counts, bodies and SHA256s are retained under
`artifacts/raw-v3-doctr-plus/provenance/`. Seven source/license blobs were also
verified against official Git blob SHA1 identities; parent-provided pinned
README/commit inputs were verified without modification.

The commit-addressed GitHub tree endpoint echoed the commit SHA as its `sha`
field. Instead of weakening the tree-identity assertion, the explicit tree
object was acquired and verified; its entries match the commit-addressed
response. The initial failed assertion is an audit-tool issue, not a model run.

```sh
PYTHONDONTWRITEBYTECODE=1 /home/zentrale/scan-venv/bin/python \
  artifacts/raw-v3-doctr-plus/audit_provenance.py
```

This self-authored standard-library audit treats upstream source/HTML as data;
it does not import it. It rechecks all 23 transfer records, 7 Git blobs, source
AST, owner associations, parent pins and the 700 MiB budget. Total acquired
response bodies were **245,573 bytes**, about **0.234 MiB**. No large weight
download was attempted, so no checkpoint quota allocation was required. Parent
retains all regression/integration decisions; this bounded branch is complete
with an honest availability result, not an empty adapter pretending to work.
