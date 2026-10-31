# RGB kernel geometry operator

The RGB kernel operator failed the native mapping target. On the fixed 126 development captures it scored 32.392 pixels median and 84.890 pixels p95 in original source-photo coordinates, including unsupported-point penalties. All 126 captures returned scans, and all source-pixel replay checks were exact. The target is below 1 pixel median and 2 pixels p95.

## Model

The model uses fixed image features and kernel ridge regression. It has no neural feature encoder. Features combine a 24 × 24 RGB image, a 48 × 48 grayscale high-pass image and two 24 × 24 grayscale derivative fields. Each photograph produces 5,184 feature values.

Training provides the feature mean and standard deviation. The standard deviation has a lower bound of 0.03. For standardized feature vectors a and b with d components, the Gaussian kernel is `exp(-sum((a-b)^2) / (2*d*bandwidth_squared))`.

The output contains an 89 × 61 grid of source addresses and the logarithm of the page width-to-height ratio. Addresses use pixel-center resize coordinates: an address q becomes `q * [source_width, source_height] - 0.5` in the original photograph. The aspect ratio is inferred from RGB. No page dimensions, geometry annotations or camera intrinsics are supplied during scanning.

Kernel coefficients solve the ridge system with regularization 0.001. Output means are fitted from the training rows. The numerical checkpoint stores the training feature centers, regression coefficients and normalization statistics. Its JSON metadata stores the configuration, bandwidth, provenance and array hash. The scanner records hashes of both files.

## Training and selection

The experiment uses the approved expanded Doc3D/UVDoc training manifest: 1,337 Doc3D captures and 774 UVDoc captures. Each composed training image contributes its four quarter-turn orientations, giving 8,444 rows. The development captures remain outside training.

Bandwidth selection holds out 20% of the training capture IDs. All rotations of a capture stay in the same partition. Three bandwidth factors, 0.5, 1 and 2, are compared using mean mapping error plus half the p95 error in the prepared 640-pixel frame. The selected factor is then used to fit all training rows. This internal partition separates capture IDs; it does not establish separation between physical geometry groups.

The selected factor was 0.5. Its internal holdout error was 21.740 pixels median and 74.105 pixels p95 in the prepared 640-pixel frame. A separate eight-training-capture fit scored 0.086 pixels median and 0.491 pixels p95 in that frame. These training measurements use different captures, compositions and coordinate units from the native development result.

The GPU fitting stage took 1.61 seconds on an RTX 3070 and allocated a peak of 3,498,828,288 CUDA bytes. This timing excludes data preparation and native evaluation.

## Reproduction

Use the prepared training root and an empty experiment directory. Preparation and fitting reject existing output directories. The cache records the source and array hashes, and fitting rejects changed caches or source files.

```bash
python -m oneshotscan.evaluation.kernel_training prepare \
  --manifest "$TRAINING_ROOT/manifest-expanded640-v4.json" \
  --output "$EXPERIMENT_ROOT/kernel-cache"

python -m oneshotscan.evaluation.kernel_training train \
  --cache "$EXPERIMENT_ROOT/kernel-cache" \
  --output "$EXPERIMENT_ROOT/kernel-model" \
  --device cuda
```

GPU use is confined to fitting the kernel system. Scanning uses NumPy and OpenCV with the learned checkpoint.

## Output and limitations

`RGBKernelScanner` passes the predicted native-coordinate grid to the shared source-pixel renderer. Bilinear resampling retains the original photographed content. The renderer also returns its estimated illumination field, corrected scan and validity mask. Illumination correction uses a bright-pixel envelope in encoded RGB; it does not identify physical paper albedo or environmental lighting.

Kernel regression can extrapolate outside the photograph or produce overlapping cells. The scanner applies no boundary refit or crop. Invalid geometry remains in the native evaluation through rejection or unsupported-point penalties. A returned scan therefore still requires checking its validity mask and full-page coverage.

The fixed feature sizes can miss narrow folds, and changes in page texture or background can affect feature similarity. The large errors on both the internal holdout and the native development set show that this configuration did not generalize accurately. Mobile memory and latency have not been qualified.
