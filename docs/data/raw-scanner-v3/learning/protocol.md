# Raw scanner v3: frozen baseline and learning protocol

This protocol is written before training or new model scores. It is an
experimental plan, not a claim of improved accuracy.

## Baseline and invariant

The published baseline is master commit
`39c8b4bb06902ba5427d4d38645a974f35a882b0`. Compare against both balanced and
framed v2, not just the weak full-frame failures on the three native examples.
Compose geometry first and render the original, EXIF-oriented RGB only once.
No RGB restoration, text generation, whitening or recovery of invisible pixels.

## Data acquisition and leakage

The existing Doc3D fetcher was attempted with a 512-sample/3.5 GB bound.
The official Hugging Face repository returned an authentication/access gate;
no data were acquired and this gate will not be circumvented.

Use the authors' openly linked **UVDoc_final.zip** instead. This is the
published training dataset: real captured sheet geometry with composited
document/background appearance, not untouched phone photographs. The
repository's MIT software license does not relicense all third-party document
and background assets. Do not redistribute this acquired corpus or claim that
all training assets have a single permissive license.

Acquire metadata first, then a bounded deterministic subset of at most 512
training images and 64 development images, plus their 2D grid labels. Hard
network budget: 2 GiB including central-directory and metadata reads. Record
ETag, archive size, per-member CRC/SHA256, selection seed 20261115, and the
selected IDs before training.

* Training geometry: raw sessions 00–07 only. Remove camera and flip suffixes
  when identifying the underlying captured shape.
* Development geometry: sessions 08/10 only; no train/development capture
  overlap, including other camera views or flip variants.
* Sessions 12/13 remain locked and are neither trained on nor scored.
* Exclude DeepFloyd textures from this experiment. Group the numbered document
  pages by source-document prefix, not by individual page filename. Assign
  source families deterministically by SHA256 modulo five: residue zero to
  development, the remainder to training. Exclude families with the same
  numbered prefix as the already-used benchmark textures conservatively.
* One rendering per captured geometry in each selected subset, seeded shuffle,
  no selection by baseline error or the appearance of a result.

This is a split for **our additional training**. The published starting model
already used UVDoc_final, including its sessions/textures. Consequently this
development set is not independent of pretraining. UVDoc50, native3 and
WarpDoc12 were already consumed: all remain regression/development checks, not
fresh confirmation or evidence of generalization to arbitrary phone photos.

## Diagnostic, not deployable, oracles

Decompose the frozen v2 errors using best chart quarter-turn alignment, then
label-fitted affine/homography corrections and a 45×31 representation floor.
These fits only identify whether frame bias or interior deformation dominates;
they are never inference inputs, candidate selectors or production algorithms.

## Neural experiments

1. Fine-tune the pinned UVDoc geometry model on native 2D labels. Compare a
   frozen-encoder/2D-head-only control with conservative full-network tuning.
   Keep auxiliary 3D-head parameters frozen when no 3D supervision is used.
   BatchNorm statistics remain frozen for small-batch stability. Initial
   learning rates: head 1e-4; full network 1e-5. AdamW, batch four (reduce for
   actual VRAM limits, record it), 2,000 updates, seed 20261115. RGB photometric
   and axis-reflection augmentation must transform coordinates consistently.
2. A separately learned, zero-initialized rectified residual corrector using
   original-RGB analysis and a frozen geometric anchor. It predicts coordinates,
   never RGB. Unlike the historical residual model, it must consume the current
   published UVDoc anchor, preserve higher-resolution native supervision, and
   not require absent legacy corpus/checkpoint files. Freeze its exact config
   in a dated addition before starting that experiment.

Save initial/fixed-interval/final checkpoints and optimizer/RNG state. Evaluate
development only at fixed intervals, select by development coordinate error
with fold/out-of-bounds penalties, and retain the untrained control. Do not
choose separately by each regression capture's labels. Run head/full controls
independently on real validated CUDA hardware when useful; no CPU fallback.
If a learning-rate or architecture change follows failure, document that new
development decision before running it rather than hiding the previous run.

## Physical alternative and deployment gate

A separate isolated physical/line-evidence experiment is specified in
`raw-v3-physical-protocol.md` before its scores. It must not assume every printed
curve was intended to be straight and must retain an exact ambiguous-case
fallback.

For all candidates, persist all inference maps before opening reference labels
for scoring. Keep C4 scoring gauge and coordinate conventions identical across
methods. Report median and tail errors, rejection/support rates, per-capture
regressions and costs. Sparse WarpDoc matching retains its known blind spots.
Never integrate merely because training loss falls. Deployment requires a
useful measured improvement against frozen v2, acceptable tail/rejection
behavior, texture replay tests, and reproducible assets/instructions. Negative
experiments remain documented; they do not justify weakening the comparison.

## Pre-training clarification, 2026-11-15

Before any neural training starts, the additional-training development scorer
is made stricter: it evaluates the **fixed native material chart as-is**, with
no label-dependent C4 orientation matching. Initial, head-only and full-network
checkpoints use exactly this same convention. These development errors must
not be mixed with the historical v2 C4-aligned numbers. Saved predictions are
still persisted before development labels are opened. No per-image
label-dependent inference or output selection is allowed.

The exact first fine-tuning loss is source-pixel SmoothL1 (beta 1) plus 0.1 times
the mean horizontal/vertical first-derivative L1 error. AdamW weight decay is
1e-4 and gradient norm is clipped to 10. Photometric augmentation changes only
training RGB; axis reflections transform both source coordinates and material
chart. Four-update head/full smoke runs check executable correctness and VRAM
before the already-declared 2,000-update controls. No training outcomes have yet
been observed at this clarification.

The user's explicit `fold-0001` WarpDoc criticism makes that capture a named
development failure case. Inspect both balanced and framed outputs and report
local deformation, not merely a pooled matching score. Its digital reference
must not enter inference or training; it cannot be called fresh confirmation.

## Frozen fine-tuning regression comparison, 2026-11-15

Before opening regression labels for either learned control, compare each
globally development-selected head/full checkpoint in three fixed inference
arms: direct full-frame (`fast`), four-reflection `balanced`, and learned-crop
four-reflection `framed`. This is six named methods, not a per-photo selector.
Compare to the already frozen v2 balanced/framed maps; retain every capture,
failure and unsupported node. Checkpoint selection uses only the declared
64-capture additional-training development score, including step zero, never
UVDoc50, native3 or WarpDoc outputs/reference matches.

UVDoc50 uses its same 45×31 native nodes. Native3 uses the recorded source-photo
composition and all 89×61 native nodes. Score the declared material chart
**as-is for every arm**, without any search, rotation or reflection based on
labels. This stricter metric can penalize a material quarter-turn even if the
rendered geometry otherwise looks plausible. Do not call it the historical
C4 metric, compare its values directly to historical C4 tables, or omit its
orientation failures. Report per-capture errors as well as pooled median/p95,
fold rejections and support. All new inference maps and their content hashes
must be frozen before these reference files are opened for scoring.

WarpDoc retains the existing fixed common-mutual-SIFT/calibration-affine proxy
on original photo/digital reference, separately from inference. Report all 12
captures individually; `0000`/`0001` identify historical grouping only, not a
new independent confirmation claim. For named `fold-0001`, retain p95, maximum,
support and fixed 3×3 spatial tiles assigned using only the **frozen v2 framed
map**. Never choose an output, chart orientation, crop or checkpoint from these
reference matches. Sparse matching cannot certify regions without matches or
fully characterize the crease, so it is not a visual/dense-quality verdict.

## Acquisition and diagnostic receipts

The public acquisition completed with **576 distinct shapes / 1,152 image and
grid members**, charging **394,549,490 bytes** against its 2 GiB bound.
The immutable selection SHA256 is
`995584cfea8a98c6bdc50c54a7edaaa42acb87a2c17618b6a4206dffca16cf57`;
manifest SHA256 is
`35bfb05f9380d9c796aeb6ab61713ccf3a218e848e3d276b3729f93937b2e927`.
The acquired corpus stays outside Git in project temporary storage. Its
software license must not be generalized to all composited document assets.

Frozen balanced-v2 UVDoc50 diagnosis (`scripts/diagnose_raw_v3_errors.py`):

| Diagnostic | Median source px | p95 source px |
|---|---:|---:|
| Actual balanced v2 | 4.68762 | 13.15331 |
| NON-DEPLOYABLE label-fit affine oracle | 2.58790 | 7.46550 |
| NON-DEPLOYABLE label-fit homography oracle | 2.30956 | 6.41031 |
| Measured 45-to-89 lattice interpolation discrepancy | 0.20331 | 0.93731 |

Both global frame bias and interior residual remain. These are explanations
and potential headroom, **not achieved improvements**; the last row neither
measures annotation noise nor promises recoverable accuracy. Increasing grid
resolution alone cannot account for the current several-pixel errors.

Nineteen targeted offline selection/transport/learning tests passed. The
four-update CUDA smokes executed both modes successfully on an RTX2080:
104,067 trainable head parameters / 191.9 MiB peak allocation, and 7,898,595
trainable full-network parameters / 788.5 MiB peak allocation. Their brief
development-loss changes are executable-correctness checks, not a new model
result or basis for deployment. The predeclared long controls start afresh
from the pinned published model, not from whichever smoke looked better.
