# Geometry architecture comparison

The accuracy target is a median mapping error below 1 pixel and p95 below 2
pixels in the original source photograph. Every comparison uses all 126 fixed
native-resolution development captures, including failures and unsupported
points. The development split has been used repeatedly for model selection;
these measurements cannot establish unseen-data generalization.

Quality takes priority over mobile optimization during these experiments. Each
model receives ordinary RGB and a boundary predicted from RGB. Source-pixel
resampling produces the scan. Geometry annotations supply training targets and
post-inference scores; the scanner cannot use them as capture inputs.

## Completed native comparisons

| Model | Accepted / 126 | Source median (px) | Source p95 (px) |
| --- | --- | --- | --- |
| Spatial image-to-paper query model, longer native-detail training | 124 | 6.369 | 22.372 |
| Recurrent paper-to-photo map | 111 | 6.708 | 2202.907 |
| Recurrent map with spatial initialization and neighborhood features | 119 | 5.966 | 2202.907 |
| Direct spatial paper-to-photo U-Net | 125 | 5.685 | 22.770 |

The recurrent context model has 1,057,065 parameters. It adds local neighborhood
features around the current coordinate estimate and initializes the map from
spatial image features. Its 8,000-step training run saw 31,975 page compositions:
20,100 UVDoc and 11,875 Doc3D. All 1,231 available training sample IDs appeared.
The run took 5,058.6 seconds on the RTX 3070 and allocated a peak of 1,579,169,280
CUDA bytes.

Seven rejected captures exceed 5% of the development set. Their source-image
diagonal penalties therefore determine this model's all-capture p95. Horizontal
and vertical material-line curvature p95 values are 3.603 and 3.708 pixels in a
separate 1000-pixel-long-edge frame, conditional on the 119 accepted scans.
Source-pixel resampling replays exactly for each accepted scan. The run fails
the native accuracy target and does not replace the selected scanner.

The [comparison receipt](architecture-comparison-results.json) records exact
values, source report hashes, protocols and rejection counts. Each report
identifies its implementation snapshot. The recurrent context run used the
then-current boundary handling and two-triangle orientation loss. Later code
changes do not alter that completed experiment's results.

## Direct spatial U-Net experiment

`DenseBackwardUNet` predicts a paper-to-photo sampling field and relative shape
from the isolated RGB foreground and predicted mask. It preserves spatial
features through U-Net skip connections. The initial pixel-unshuffle operation
retains the values in each 2 × 2 input block as channels before learned
convolutions. Residual blocks use group normalization, and dilated bottleneck
blocks provide broader spatial context.

This experiment removes the learned coordinate-query decoder, Fourier
positional encoding and globally pooled image vector. It therefore tests a
substantially different representation from the query baseline. A fixed paper
lattice samples the predicted field by interpolation. The model predicts
coordinates and relative shape; the existing geometric resampler supplies RGB.

The 512-pixel configuration has 6,357,285 parameters. Its 12,000-step run on the
verified mixed Doc3D/UVDoc corpus selected step 12,000. It saw 47,962 page
compositions: 30,161 UVDoc and 17,801 Doc3D. All 1,231 available training IDs
appeared. Training took 6,208.3 seconds on the RTX 3070 and allocated a peak of
1,229,294,592 CUDA bytes.

Complete native evaluation accepted 125 of 126 captures, with a source-pixel
median of 5.685 and p95 of 22.770, including the rejection penalty. This improves
the query model's median, while its p95 is slightly higher. The model fails both
accuracy thresholds. The selected scanner checkpoints remain unchanged.
Evaluation examples for `08_00010_1` and `08_00018_1` are saved under
`artifacts/oneshotscan-native-direct-unet512-eval-v1/examples`.

The training entry point is shared:

```bash
python -m oneshotscan.geometry.map_training \
  --architecture unet --dense-channels 32 \
  --manifest /path/to/verified-native-detail/manifest.json \
  --boundary /path/to/boundary.pt \
  --native-rgb-root /path/to/uvdoc/rgb \
  --output /path/to/new-experiment \
  --input-size 512 --batch-size 4 --steps 12000 \
  --learning-rate 0.0005 --topology-weight 0.5
```

`--architecture recurrent` selects the recurrent alternative. Its encoder width,
image-vector dimension, spatial features, neighborhood features and update count
are configurable. The shared trainer records configuration, sources, checkpoint
recovery state and native-unit validation results. Evaluator scripts accept
`--grid-backend unet` with an explicit checkpoint to assess the direct model
through the complete geometric resampling path.

The current topology loss checks the Jacobian at all four corners of each
bilinear cell. Two triangle-area checks alone can miss a cell with a locally
reversed corner. Native raw-grid selection uses the four-corner check as well.
This training safeguard supplements the scanner's existing overlap, page
coverage and source-mask checks.

## Image-aligned paper-coordinate U-Net

`DenseForwardUNet` predicts normalized paper coordinates and relative shape at
each image location. Its spatial features stay aligned with the foreground
through the encoder and decoder. A learned upsampling head returns the field at
the 512 × 512 input resolution. This formulation has 6,361,620 parameters and
shares the direct backward model's spatial backbone.

A classical least-squares fit inverts the predicted image-to-paper observations
into a paper-to-photo sampling map. It uses up to 8,192 deterministic foreground
samples and up to 1,024 foreground-edge samples. Predictions outside the paper
coordinate domain are excluded and counted in diagnostics. The fit retains the
scanner's page-coverage, overlap and source-mask checks. Saved examples include
the actual image locations and their predicted paper coordinates.

Training combines dense image-aligned UV labels with supervision at known
material locations. The local Jacobian of the reference map converts UV
residuals into approximate source displacements for the training loss.
Annotations are used only for supervision and scoring. Qualification still
requires measuring the inverted map in native source pixels across all 126
captures, including failures.

The backward U-Net completed its 12,000-step training and full native evaluation.
The forward U-Net trains from initialization with the same 512-pixel inputs,
batch size four, training corpus and step count. It uses
`--architecture unet-forward`; its complete pipeline evaluation uses
`--grid-backend unet-forward`. Its numerical preflight and regression results do
not establish held-out mapping accuracy. The selected scanner remains unchanged.

## Training-fit diagnostic

A separate audit evaluates a fixed, source-balanced subset of 128 training
captures and all 126 validation captures in the prepared 640 × 640 image frame.
It freezes augmentation per capture and retains the original training and
validation texture families. Predicted RGB boundaries are the only boundary
inputs. Annotations supply post-inference scores.

For the 64 UVDoc training captures, raw-map median and p95 errors are 2.513 and
8.064 cache pixels. Validation median and p95 errors are 2.568 and 9.301 cache
pixels. None of these UVDoc maps is rejected. Twenty of the 64 sampled Doc3D
training maps fold or overlap and receive full-image diagonal penalties. These
measurements show substantial errors on training examples as well as validation
examples. They motivate examining representation, optimization, supervision and
generalization. Cached-frame diagnostic scores cannot qualify the native-photo
accuracy target.

## Global spatial context experiment

The direct-map backbone now supports spatial self-attention, optional
two-dimensional position embeddings and optional image-coordinate input
channels. Attention retains an output token for every bottleneck location. It
can connect distant page regions without pooling the image into one vector. At
512-pixel input resolution, the attention stage operates on a 16 × 16 spatial
field. The switches allow matched experiments with and without explicit
positions and global context.

The [DocTr paper](https://arxiv.org/abs/2110.12942) and
[official repository](https://github.com/fh2019ustc/DocTr) describe global
attention for predicting geometric displacement fields. This supplies an
architectural motivation for the experiment; our implementation and training
remain separate. No external pretrained weights are used. The contextual
variants currently have implementation-test evidence only.

## Broader Doc3D training corpus

An additional 1,280 matched Doc3D records were downloaded from the same pinned
release, with zero overlap with the first 640 downloaded records. Preparation
accepted 880 and rejected 400. The resulting mixed manifest contains 1,337
Doc3D and 774 UVDoc training samples. The 126 UVDoc validation captures, their
IDs, geometry groups, content hashes and resolved cache files are unchanged.

For every accepted new sample, cached RGB equals a direct 640-pixel resize of
its verified native RGB file. The preparation retains the existing predominantly
black-background filter and verifies UV, backward-map and world-coordinate
conventions. The integrity receipt records acquisition hashes and preparation
checks. This broader manifest is ready for subsequent training; the completed
backward U-Net used the earlier 1,231-sample training corpus.

## Implementation validation

The current CPU/export regression suite passes 642 tests and skips 23 CUDA-only
cases. Tests for both direct formulations exercise nonzero predictions,
background masking, foreground sensitivity, gradients through the spatial
encoder and decoder, checkpoint loading, actual trainer recovery,
native-coordinate restoration and scanner integration. Nonzero ONNX outputs
match PyTorch within the test's
3e-6 absolute and relative tolerances.

Both direct formulations pass separate CUDA tests for finite, deterministic
backpropagation. Each also completes a 25-step numerical preflight on one Doc3D
and one UVDoc training sample at 512 pixels. Peak allocated CUDA memory was
686,062,592 bytes for the backward model and 736,001,024 bytes for the forward
model. These preflights measure implementation behavior and resource use; they
supply no held-out quality evidence. Logs, source hashes and the preflight paths
are recorded in the comparison receipt.
