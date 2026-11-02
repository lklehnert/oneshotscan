# Image-local meta-adaptation diagnostic

The paired 2,500-step experiment failed its predefined training-capacity gate.
The meta-trained model improved after an unlabeled, image-local update, but its
remaining mapping error exceeded the gate. The jointly trained model used
without adaptation had lower error. A follow-up with new transformed views of
the same training photographs also failed its diagnostic comparison.

All mapping errors below use the prepared 640-pixel analysis frame. They do not
qualify as native scanner accuracy. Neither experiment evaluates a complete
scanner on the 126 development captures.

## Hypothesis and implementation

The hypothesis was that training through an unlabeled update could make that
update improve document geometry. During inference, this learner recomputes
group-normalization affine parameters for each photograph. Meta-training
differentiates through that update, including its second-order derivatives.
Each query starts from the same learned base parameters; updates cannot carry
over between photographs.

Both arms use the existing conventional C1 learner from the
[C4 experiment](content-and-cyclic-experiments.md), initialized to the same fresh
state. This experiment changes the learning and inference procedure while
retaining that architecture and its dense backward-map representation. It adds
no architecture row to the native scanner comparison.

The implementation follows the single-image adaptation principle studied in
[MT3, PMLR 151, 2022](https://proceedings.mlr.press/v151/bartler22a.html).
The [paper's method and experiments](https://arxiv.org/html/2103.16201) combine
meta-learning with BYOL-like self-supervision for corrupted-image classification.
Here, the inner loss measures geometric consistency between an RGB photograph
and a known projective transformation of it. MT3 supplies no document-scanning
accuracy evidence for this loss or learner.

The inner update accepts one RGB image, a known transformation generated from
it and an update configuration. It receives no geometry annotations. The
transformation keeps the whole source frame inside the analysis canvas. The
loss compares the two predicted maps after undoing that transformation and
allows equivalent rotations of the material-coordinate grid. One clipped
gradient step changes only the disposable normalization parameters.

A coherent wrong map can have zero consistency loss. A regression test verifies
this with a map whose median geometry error exceeds 100 analysis pixels. Thus,
consistency loss cannot identify the correct page geometry by itself.

## Paired training test

The fixed fixture contains four Doc3D and four UVDoc training captures. These
are distinct capture IDs; the selection does not establish eight distinct paper
shapes. Provenance hashes and training-split membership are checked before
loading.

A subsequent [input audit](native-information-audit.md) found that
`doc3d-9_8-vc_Page_039-jJr0001` in this fixture has a recorded black-background
fraction of 0.626786100. The fixture fails the current requirement for a fraction
below 0.5. These results remain historical diagnostics. The maintained trainer
now rejects that selection before learner construction or output creation;
the original models, reports and measurements are unchanged.

Both arms have 1,838,899 parameters and share the complete initial state,
prepared RGB, capture draws, quarter-turn augmentations and probe seeds.

Training uses 257-pixel RGB, a 33-by-33 mapping grid, batch size four and 2,500
AdamW updates. The meta arm minimizes supervised geometry error after the inner
update plus 0.1 times consistency loss. The joint arm minimizes the corresponding
loss before any inner update. Geometry annotations enter these training
objectives. During evaluation, annotations only score the predictions and
select an equivalent material-corner gauge.

Dense errors pool the 177-by-121 scoring lattice across all eight captures.
Nonfinite query predictions and dense sites that interpolate those predictions
receive a diagonal penalty. This raw-map test does not check native source-pixel
resampling support. Coordinates use pixel extents, with `(x + 0.5) / size`
encoding source pixel centers.

| Training procedure | Query update | Median, analysis px | p95, analysis px |
| --- | --- | ---: | ---: |
| Meta | Before | 4.491 | 17.412 |
| Meta | After | 1.065 | 3.377 |
| Joint | Before | 0.452 | 1.876 |
| Joint | After | 8.571 | 17.214 |

The predefined gate required meta-after median below 1 pixel and p95 below 3
pixels, with both quantiles lower than meta-before and joint-after. It failed
both absolute thresholds. The unadapted joint model also outperformed the
adapted meta model. Applying the same update to the joint model worsened both
geometry quantiles.

The [paired comparison](data/meta-adaptation-v1/capacity-comparison.json) retains
the original gate. The bit-exact training summaries for
[meta training](data/meta-adaptation-v1/meta-training.json) and
[joint training](data/meta-adaptation-v1/joint-training.json) include per-capture
scores, aspect errors, consistency losses and source hashes.

## New-view follow-up

A separate diagnostic tested four generated views per training photograph,
using seeds 11003, 11009, 11027 and 11047. The evaluator checked that none matched
a training or original evaluation probe seed. Both models received identical
query pixels. It undid each query transformation before scoring, keeping errors
in the original analysis640 coordinate frame.

| Training procedure | Query update | Median, analysis px | p95, analysis px |
| --- | --- | ---: | ---: |
| Meta | Before | 19.485 | 46.891 |
| Meta | After | 15.460 | 51.414 |
| Joint | Before | 6.175 | 17.526 |
| Joint | After | 15.109 | 33.895 |

The update lowered the meta model's median while increasing its p95. Both
adapted models had higher median and p95 errors than the unadapted joint model.
The follow-up required meta-after to improve both quantiles relative to
meta-before and both joint arms; it failed. These generated image-plane views
contain the same training page shapes and content. They cannot establish
performance on unseen captures. The
[known-view report](data/meta-adaptation-v1/known-view-probe.json) preserves all
32 queries per arm and leaves the original capacity-gate failure unchanged.

## Resources and validation

Both training runs used the same RTX 3070. The recorded training segments took
515.846 seconds for meta training and 89.768 seconds for joint training. Peak
CUDA allocations were 176,277,504 and 135,226,368 bytes, respectively. The
[two-step resource preflight](data/meta-adaptation-v1/resource-preflight.json)
was a separate run.

Tests cover known-transform coordinate restoration, pixel-center resampling,
manual clipped updates, disposable state, finite-site penalties and checkpoint
identity. A finite-difference check verifies the inner-update contribution to
the meta-gradient. CPU and CUDA tests also exercise the actual C1 learner.

The maintained implementation is in
[`geometry/meta_adaptation.py`](../src/oneshotscan/geometry/meta_adaptation.py),
[`evaluation/meta_adaptation_control.py`](../src/oneshotscan/evaluation/meta_adaptation_control.py)
and
[`evaluation/meta_adaptation_probe.py`](../src/oneshotscan/evaluation/meta_adaptation_probe.py).
The [results index](meta-adaptation-results.json) records portable evidence paths
and checksums. At commit `381d253`, validation passed 2,830 CPU tests, with 95
skips and 94 warnings, and 55 CUDA family tests. The formatter left all six new
Python files unchanged. The
[historical validation receipt](data/meta-adaptation-v1/implementation-validation.json)
and its adjacent logs record those checks and source hashes. The
[historical evidence-integrity check](data/meta-adaptation-v1/final-evidence-integrity.json)
records report, source and documentation hashes from that version. The
[background-policy audit](native-information-audit.md) documents the later data
limitation and training guard.

This trial stopped before full-corpus training or scanner integration because
both diagnostic gates failed. It supplies no source-resampling or illumination
qualification and no new native gallery. The previous
[three-case native comparison](examples/content-cyclic-native-v1/gallery.md)
and its recorded failures remain unchanged.
