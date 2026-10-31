# Flat-patch density experiment

The positive-only patch-density model failed its geometry-objective test. At the 2-pixel native perturbation setting, it assigned higher likelihood to the correct sampling in 49.2% of comparisons. It preferred blurred patches in all 126 captures. This score was therefore not used for scanner optimization.

## Training

The model learned a continuous grayscale density from 67,552 rectified training patches. They came from two RGB compositions of each of the 1,337 Doc3D and 774 UVDoc training captures, with 16 patches per composition. All patches had complete source-image support. The development captures were excluded from training.

The model uses a bounded logit transform and eight affine-coupling layers with alternating checkerboard masks. The likelihood includes the preprocessing and coupling Jacobians. Each patch has 24 × 24 pixels. Sampling uses a fixed 3 × 3 subpixel quadrature rule through the training geometry and the original composed RGB pixels. The density model has no image-generation output or geometry-prediction head. Its formulation follows the affine-coupling density method described in [Real NVP](https://arxiv.org/abs/1605.08803).

The internal holdout contains 13,472 patches from 20% of the training capture IDs within each source dataset. This split does not separate physical geometry groups. Checkpoint selection measured the first 2,048 holdout patches, in cache order. That selection subset is narrower than the complete internal holdout and should not be read as a balanced evaluation of both sources.

Training ran for 8,000 updates on an RTX 3070. The best selection-subset negative log-likelihood was −2.3483 nats per grayscale pixel. Because a continuous density can exceed one, the negative log-likelihood can be negative. This value measures appearance density; it is not a mapping error. Training took 2,016.75 seconds. Peak CUDA memory allocation was 732,974,592 bytes.

## Geometry-objective test

The test used all 126 fixed development captures at native resolution and in a prepared 640 × 640 frame. Geometry annotations supplied a reference map, patch locations and material aspect ratio. Six smooth displacement fields produced candidates at each of four amplitude settings. The fields vanish at the page edges. Each stated amplitude is an upper bound on displacement in native source-photo pixels, not the candidate's measured median or p95 error.

Each setting contains 756 comparisons. All comparisons had complete sampling support. Candidates and references used the same material locations, interpolation count and quadrature rule.

| Native displacement amplitude upper bound | Correct sampling preferred, native RGB | Correct sampling preferred, prepared 640 RGB |
| --- | ---: | ---: |
| 0.5 px | 52.8% | 47.0% |
| 2 px | 49.2% | 46.2% |
| 8 px | 49.2% | 47.8% |
| 32 px | 56.0% | 54.8% |

Restricting scores to patches with grayscale standard deviation above 0.04 did not resolve the failure: the native 2-pixel setting still preferred correct sampling in 49.2% of comparisons.

Blur and content-removal controls exposed stronger preferences. Blurring the source before sampling improved likelihood in every capture at both resolutions. A constant image set to the source mean was preferred in 124 of 126 captures. Reducing the patch's material footprint to 80% was preferred in 65.9% of native captures and 97.6% of prepared-frame captures. These controls change image evidence or sampling scale; they are not valid geometric corrections.

## Artifacts and interpretation

[Machine-readable results](flat-density-results.json) record the report hashes, training identity and control counts. The [validation receipt](flat-density-validation.json) records the source hashes and regression results.

`src/oneshotscan/geometry/flat_patch_density.py` implements the density model. `material_patches.py` provides source-pixel sampling, and `evaluation/flat_density.py` prepares training patches, trains the model and runs the objective test. Checkpoints record source and manifest identities; resume rejects changed identities and completed runs. The experiment source snapshot also records hashes of all copied Python files.

The tests verify numerical Jacobians and inverses, likelihood gradients, deterministic CUDA behavior, checkpoint replay, scalar/batched sampler agreement, full-support rejection and training split protection. The focused GPU suite passed 26 tests. The full CPU/export suite passed 2,203 tests with 79 skips.

This experiment does not provide scanner mapping scores or show that a different density formulation must fail. It identifies an unreliable objective in this tested configuration. The scanner target remains below 1 pixel median and 2 pixels p95 in native source-photo coordinates across all 126 captures, including failures and unsupported points.
