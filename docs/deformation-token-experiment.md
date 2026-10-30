# Learned deformation patches

This experiment predicts a page map through discrete choices among learned
patch shapes. An RGB encoder predicts six affine pose coefficients, the page
proportion, and eight categorical indices for each of 96 overlapping patches.
Each dictionary entry describes both source-coordinate channels over a 9 × 9
material patch. The decoder adds the selected entries, averages their overlaps,
and adds the predicted affine pose to obtain an 89 × 61 map.

The encoder uses convolutions and attention. Its non-affine output is restricted
to the dictionary entries; it has no free coordinate correction head. All RGB
weights start from scratch. No previous coarse mapper is embedded in the model.
The RGB model has 2,725,863 parameters, with 663,552 additional fixed codebook
values.

Inference accepts an ordinary RGB photograph. The map perimeter supplies the
predicted page boundary, and the proportion head supplies the output aspect
ratio. The renderer samples the original photograph across the complete
predicted material domain. It retains unsupported cells for evaluation and
applies the existing classical illumination correction. Geometry annotations
are used only for training and post-inference measurements.

## Measurements available

| Measurement | Median | p95 | Scope |
| --- | ---: | ---: | --- |
| Codec reconstruction | 0.229 px | 0.724 px | All 126 native captures, with annotation-derived pose and codes |
| RGB training control | 1.098 px | 4.360 px | Last minibatch of the fixed-eight training run, in the prepared 640-pixel frame |

The codec reconstruction tests whether the learned dictionaries can represent
the annotated maps. Its maximum error is 11.764 native pixels. It uses ground
truth to fit the affine pose and select codes, and it omits rendering-support
penalties. It is an empirical reconstruction diagnostic, not an RGB scanner
result or a proven lower bound.

The fixed-eight control uses four Doc3D and four UVDoc training captures. After
2,500 steps, its last minibatch retains mapping errors above a pixel in the
prepared frame. Accuracy on the native development split requires a separate
evaluation.

The full-corpus RGB trial is configured for 25,000 steps at 640 × 640 pixels and
batch size four. Its native scanner report is not yet available. Qualification
still requires median error below 1 pixel and p95 below 2 pixels in the original
source photographs, across all 126 development captures, including failures and
unsupported points. This repeatedly used development split cannot establish
unseen-data generalization.

## Training provenance

The RGB training corpus contains 1,337 Doc3D and 774 UVDoc captures. The dictionary
fit samples 40,000 patches from the same training split. Its sequential truncation
uses patches from 2,106 captures: 1,332 Doc3D and 774 UVDoc. The original receipt
listed all 2,111 candidates; a separate contributor-correction receipt records the
actual subset without changing the dictionary or original reports.

The full RGB trial retains all 2,111 training candidates. Training and development
geometry IDs remain disjoint. The dictionary, source snapshot, manifests and
completed reports have recorded hashes in
[deformation-token-results.json](deformation-token-results.json). Running trials
use their frozen source snapshots. The live implementation subsequently gained
more precise affine-fit accumulation and corrected contributor metadata; those
changes do not alter the frozen trials.

The discrete-shape representation draws on the idea explored by
[ShapeFormer](https://openaccess.thecvf.com/content/CVPR2022/html/Yan_ShapeFormer_Transformer-Based_Shape_Completion_via_Sparse_Representation_CVPR_2022_paper.html),
which conditions shape completion on incomplete 3D point clouds. This document
experiment fits its own two-dimensional map dictionaries and RGB weights using
only Doc3D and UVDoc.

## Implementation

- `src/oneshotscan/geometry/deformation_tokens.py`: patch codec and RGB model.
- `src/oneshotscan/evaluation/deformation_token_training.py`: dictionary fitting,
  annotation-assisted reconstruction checks, RGB training and verified resumes.
- `src/oneshotscan/pipeline/deformation_token_scanner.py`: photo-only inference,
  complete-map decoding and original-pixel restoration.
