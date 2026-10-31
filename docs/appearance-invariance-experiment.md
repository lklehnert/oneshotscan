# Matched appearance-intervention experiment

This experiment tests whether variation in printed content and illumination helps an RGB-only scanner recover page geometry. It holds the training geometry fixed while changing page appearance. All three arms use the same freshly initialized model, capture schedule and supervised geometry objective.

## Training arms

Each update contains two page geometries and two RGB views per geometry. The views share a quarter-turn, scale and translation. Their brightness and smooth illumination gradients vary independently.

| Arm | Printed content within each paired example | Additional objective |
| --- | --- | --- |
| Natural control | Shared original Doc3D print or shared UVDoc training texture | Geometry and aspect supervision |
| Texture intervention | Two independently selected training textures | Geometry and aspect supervision |
| Paired invariance | Two independently selected training textures | Geometry and aspect supervision, plus agreement between the two predictions |

These are controlled training conditions for one architecture. They do not count as three independent architectures. The texture-intervention arm separates the effect of changing printed content from the effect of the agreement objective.

Training uses 1,337 Doc3D and 774 UVDoc captures. Texture choices come from the training split. The fixed development captures and their textures are excluded from training. Training and development capture IDs, geometry groups and texture families retain the existing split checks.

For UVDoc, the captured blank-page RGB supplies the illumination envelope for texture composition. For Doc3D, dilation and Gaussian smoothing estimate a bright envelope from the original RGB. This estimate is in encoded RGB and does not identify physical illumination or albedo. Appearance replacement changes only visible page pixels. Geometry annotations supply training targets and locate replacement content; scanner inference receives an ordinary unmarked RGB photograph.

## Source-frame handling

The model receives a 640 × 640 analysis image. Training restores the recorded native photograph proportions from the square prepared cache, then letterboxes the image. Inference letterboxes the supplied photograph using its RGB array dimensions. Both transformations use pixel-center coordinates and an exact affine inverse.

The expanded manifest omitted native image dimensions for 880 Doc3D captures. A separate manifest recovers those dimensions from local source PNGs after verifying each image against both the acquisition index and the prepared capture's source hash. All 880 images are 448 × 448 pixels. The original manifest, prepared arrays, capture IDs, split assignments and textures remain unchanged.

The source manifest has SHA-256 `358b232406a60e994ae7599886152eb9a54a2e46d822d716e25223d3bdace294`. The enriched manifest has SHA-256 `24d17eb7f91e2f7fc3500551670b21705062931f742eb02315fef44278107286`. The first two capacity launches stopped before any training update because the dimensions were missing. Their output directories are preserved separately from the corrected trials.

## Model and objective

The model has 2,382,099 parameters. It rearranges RGB pixels into local feature channels, applies residual convolutional blocks, and mixes spatial positions with a multilayer perceptron. A material-space decoder predicts an 89 × 61 grid of source-image coordinates. A second head predicts the logarithm of page width divided by height.

The supervised objective combines mean coordinate error, the worst 10% of coordinate errors, perimeter error and absolute log-aspect error. Coordinate terms use analysis-image pixels. The paired-invariance arm adds a weight of 0.5 on disagreement between the two coordinate predictions and their log-aspect predictions. The model has no topology penalty, pretrained weights or frozen coarse mapper.

Full-corpus trials start from the same seed, 10403, and prescribe 50,000 AdamW updates. Each arm presents the same capture IDs and geometric transformations in the same order. The final prescribed checkpoint is used for evaluation; development scores do not select a checkpoint. Source hashes, the manifest hash, initialization, configuration and training schedule form the resume identity. Checkpoints save the optimizer, random-number states and seen capture IDs every 500 updates through an atomic file replacement.

The natural and texture-intervention trials completed on an RTX 2080. The paired-invariance trial completed on an RTX 3070. Deterministic operations and FP32 settings are fixed within each run. Numerical equivalence across GPU models has not been established.

## Validation and evaluation

The tests cover geometry-preserving appearance replacement, coordinate-frame inversion, shared initialization, deterministic CUDA gradients, checkpoint replay and exact interrupted-training recovery. Portrait and landscape scanner tests verify that resampling the original RGB with the saved backward map reproduces the scan pixels exactly.

The 640-pixel GPU preflight ran three updates with four RGB views on an RTX 3070. Peak CUDA allocation was 324,462,080 bytes. This test checks gradients and resource use.

Two capacity controls completed 2,500 updates on four Doc3D and four UVDoc capture IDs. Both used the same initial weights and capture schedule. The table measures fitting on their frozen training compositions in 640-pixel analysis-image coordinates. The selected capture IDs are not required to represent eight distinct physical geometries.

| Training condition | Median mapping error | p95 mapping error | Maximum mapping error |
| --- | ---: | ---: | ---: |
| Natural control | 0.625 px | 1.497 px | 9.313 px |
| Paired invariance | 0.599 px | 1.475 px | 7.376 px |

The two conditions use different printed inputs, so these values describe fitting capacity for each task. They do not measure native development accuracy or unseen-data generalization. [Machine-readable results](appearance-invariance-results.json) retain the exact values and report hashes. The [validation receipt](appearance-invariance-validation.json) links the frozen source to the completed regression run.

Native evaluation uses every capture in the fixed 126-capture development protocol. Rejections and unsupported points retain the source-diagonal penalty. Inference predicts the complete page grid and aspect directly from RGB, without a boundary refit. Classical resampling reads the original source pixels, followed by classical illumination correction. The target remains below 1 pixel median and 2 pixels p95 in native source-photo coordinates. Repeated use of this development set for method selection limits claims about unseen photographs.

## Completed native results

All three conditions completed 50,000 updates and used all 2,111 training capture IDs. Evaluation includes all 126 native development photographs. Every capture produced a scan; unsupported mapping points retain the source-diagonal penalty. The saved backward maps reproduce every scan exactly from its source pixels.

| Training condition | Median source-photo error | p95 source-photo error | Median 320-equivalent error | p95 320-equivalent error |
| --- | ---: | ---: | ---: | ---: |
| Natural control | 8.203 px | 26.663 px | 1.882 px | 5.914 px |
| Independent texture changes | 8.223 px | 25.394 px | 1.883 px | 5.497 px |
| Texture changes with paired agreement | 8.187 px | 25.623 px | 1.872 px | 5.640 px |

None meets the native-source target. Independent texture changes reduced p95 relative to the natural control. Adding paired agreement produced a slightly lower median and a slightly higher p95 than texture changes alone. A single run per condition and different GPU models limit conclusions about these small differences.

The common curled-portrait case, `08_00010_1`, has median errors of 32.152, 27.915 and 23.571 native pixels for the natural, texture and paired conditions. The deep-fold case, `08_00018_1`, has medians of 15.863, 15.928 and 15.525 pixels. These failures remain in the [shared visual comparison](architecture-comparison.md#visual-comparison-on-the-same-three-captures), alongside the landscape case `10_00041_1`.

Invalid sampling interrupts text in both portrait outputs. The paired curled-portrait scan contains 19,636 invalid output pixels (2.24%); the deep-fold scan contains 8,125 (0.76%). Their predicted grids contain 118 and 39 invalid bilinear cells. These outputs fail the requirement to preserve complete page content. The gallery retains the invalid regions without cropping or padding them away.

The natural and texture evaluations saved every capture's errors before report aggregation failed on a missing total-timing field. Report recovery verified the original checkpoint, frozen source, input identities and saved errors, then pooled the original arrays without rerunning inference. Hash checks confirmed that the capture artifacts were unchanged. Their total inference timings remain unavailable. The paired evaluation records total timings after source-pixel resampling.

The [native validation receipt](appearance-invariance-native-validation.json) records 2,244 passing CPU/export tests, 80 CUDA-only skips and 53 passing focused CUDA tests. These checks validate implementation behavior; the mapping errors above determine whether the accuracy target is met.

Implementation: `data/counterfactual_rgb.py`, `data/native_frame_manifest.py`, `geometry/appearance_invariant_map.py`, `geometry/appearance_training.py` and `pipeline/appearance_scanner.py` under `src/oneshotscan`.
