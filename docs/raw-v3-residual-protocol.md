# Learned native-resolution residual experiment — 2026-11-15

This design is declared before any residual training or residual development
scores. It is a new hypothesis, not an improvement claim. The completed
Physical negative experiment and its historical metrics remain unchanged.

## Data, anchor and chart

Reuse only the validated `TrainingCorpus` selection at
`/mnt/zentrale-storage/ciptmp/raw-v3-uvdoc-576`: 512 train / 64 development,
manifest SHA256 `35bfb05f9380d9c796aeb6ab61713ccf3a218e848e3d276b3729f93937b2e927`,
selection SHA256 `995584cfea8a98c6bdc50c54a7edaaa42acb87a2c17618b6a4206dffca16cf57`.
Do not open locked sessions 12/13, change this split, train on consumed
regression captures, or use WarpDoc/digital references. UVDoc_final overlaps
the published model's pretraining; development is not independent confirmation.
The corpus is not redistributed or relicensed by this experiment.

The immutable anchor is the published UVDoc checkpoint SHA256
`7e90861b8a516eb4bc51f84bd889cb77275743d2d1d3ca8091951ec9f2b7da23`.
Run its evaluation-mode, frozen full-frame model on each original 712×488 RGB;
no crop, ensemble, fine-tuned weights or label-dependent choice. Cache all 576
45×31 maps and a hash receipt using RGB only, before labels are opened. This
anchor is an explicit control, not a claim of equivalence to balanced/framed v2.

All source coordinates use endpoints: normalized [-1,1] corresponds to
[0,W−1]×[0,H−1], `align_corners=True`. Material rows/columns are the native
chart **as stored**, no reference-dependent C4 search, rotation or gauge fit.
Load the actual 89×61×2 `grid2d` MAT array, without subtracting one; do not
manufacture high-resolution supervision by upsampling 45×31 labels. Upsample
only the predicted anchor, bilinearly with endpoint alignment, to 89×61.

## Network and original-texture invariant

Render a 356×244 analysis directly from original RGB through the frozen anchor.
Network input is eight channels: rectified RGB, normalized source xy, explicit
source-in-bounds support, and the two fixed material-chart coordinates.
Use 3×3 stride-two convolution/GroupNorm(4)/SiLU stages 8→24→48, producing
89×61 features; then 48-channel 3×3 blocks with dilations 1,2,4. A parallel
average-pooled context branch 48→48→48 is bilinearly resized and concatenated
with the local features; fuse 96→48 and a zero-initialized 3×3 48→2 head.
No BatchNorm, dropout, RGB decoder, imported residual checkpoint or legacy data.
The predicted source correction is `0.08*tanh(head)` in normalized coordinates,
at most 4% of the source extent on each axis. Add this to the 89×61 anchor;
zero head is exactly the high-resolution anchor. This is a source-coordinate
correction at material nodes, not a second resampling of analysis RGB.

At inference reject nonfinite/folded anchors. For a finite proposal require
positive Jacobians at all four corners of every bilinear cell, determinant
ratio ≥0.25 relative to the anchor, the stated per-axis trust region, and no
loss of any previously source-supported node. Otherwise return the exact
89×61 anchor. These local tests do not prove global injectivity, correct page
coverage or visibility. Final output is rendered from the original RGB only,
using the composed source map; never from the rectified analysis texture.

## Training, augmentation and loss

Seed 20261115, float32, batch four, AdamW lr 1e-4 / weight decay 1e-4,
gradient norm clip 10, 2,000 optimizer updates, no scheduler. Published UVDoc
parameters never receive gradients. Training RGB brightness [0.8,1.2], contrast
[0.85,1.15], saturation [0.8,1.2]; horizontal/vertical reflections independently
with probability 0.5, consistently transforming RGB, anchor and native labels.
With probability 0.5 add a bounded smooth synthetic anchor error: independent
3×3 uniform source displacements in ±6 px, bilinearly expanded to 89×61.
Use it only if it passes the same Jacobian/support guard against the original
anchor; otherwise retain that anchor. The target does not change. Development
receives no augmentation and no per-capture threshold tuning.

Loss: source-pixel SmoothL1(beta=1) + 0.1 times mean horizontal/vertical
first-derivative L1 error + 0.02 times mean absolute second derivatives of the
pixel correction + 2 times mean `relu(0.25−det(proposal)/det(anchor))` + 2 times
mean source-outside distance (in pixels), only on previously supported nodes.
All native nodes remain supervised; invalid targets or nonfinite loss/gradient
fail loudly. No confidence mask may drop difficult reference nodes.

## Controls, selection, receipts and resume

First run a separate four-update CUDA smoke, evaluating step 0 and step 4;
its outcome never initializes or selects the real run. Real training starts
afresh, saves step 0, every 250 updates and final, and evaluates exactly those
steps. Atomic `last.pt` recovery checkpoints every 25 updates preserve model,
optimizer, CPU/CUDA RNG states and best-global selection. Use `weights_only=True`
for every load, strict state dictionaries, SHA256 sidecar receipts, pinned
corpus/anchor/config/protocol/source hashes and a persisted frozen run config.
Resume must reject changed identities and restore the RNG. Keep interval
checkpoints, the untrained control, all reports, and interrupted evidence.

At each development interval persist **all 64 raw proposals, accepted/fallback
maps, anchors and rejection statuses before opening any development labels**.
Hash and verify the saved prediction receipt before scoring. Fixed native
chart coordinate errors are source-pixel Euclidean distance. Nonfinite/folded
maps receive one source diagonal for all native nodes; source-outside nodes
receive that penalty individually. Report median, p95, maximum, support and
rejection counts and per-capture values, for anchor and candidate separately.
For global checkpoint selection use mean per-capture median with one full
capture-diagonal penalty for every unsafe raw proposal (even if fallback
renders well); initial step zero participates and exact ties retain earlier
steps. Never choose a checkpoint, method, orientation or map separately using
a regression capture's labels. This protocol is not numerically interchangeable
with historical C4-aligned reports.

Before training, the driver records this protocol and all participating source
hashes. After that freeze, a correction requires a new, explicitly named run
and protocol amendment; never silently rewrite an executed experiment. GPU
execution must be coordinated with parent on validated free hardware; no CPU
training fallback or concurrent work on the parent's reserved hosts. Parent
owns fair v2/regression comparisons, production integration and Git. Preserve
negative results; falling training loss is not evidence of useful deployment.
