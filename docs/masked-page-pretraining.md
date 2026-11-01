# Masked-page pretraining experiment

The 10,000-update RGB geometry control measured 0.344908 pixels median mapping error and 0.821341 pixels p95 on eight fixed training captures in the 512-pixel analysis frame. This experiment tests whether masked-image pretraining improves geometry inferred from ordinary photographs. Native scanner accuracy has not been measured.

## Training task and scanner

The pretraining model hides 75% of the image patches and reconstructs their normalized RGB values. A patch is a 16 × 16-pixel square. The encoder receives the visible patches and their positions. The reconstruction decoder predicts the missing patches; only those predictions contribute to the loss.

This task follows the masked-reconstruction idea in [DocMAE](https://arxiv.org/html/2304.10341v1). That paper pretrains on its LDIR dataset and fine-tunes on Doc3D, using foreground extraction. Our experiment uses only the existing Doc3D and UVDoc training corpus and retains the photographic background. It also normalizes each reconstruction target patch by its mean and variance. These differences limit comparisons with the paper's results.

The geometry model uses the photographic encoder and a separate decoder that attends to the encoded image from positions on the paper. It predicts an 89 × 61 grid of source locations and the page aspect ratio. The model has 5,052,547 parameters. The masked-reconstruction model has 3,337,920 parameters.

At inference, the scanner receives an ordinary unmarked RGB photograph. It letterboxes the image to 512 × 512 pixels, predicts the mapping, and transforms the coordinates back to the original photograph. Classical bilinear resampling produces the scan; the existing bright-pixel envelope method corrects illumination. The reconstruction decoder is absent from this scanner. No predicted-boundary refit, frozen coarse mapper, camera intrinsics or manually supplied page dimensions are used. The chart targets use geometric top-left ordering; semantic text-upright orientation remains unqualified.

## Data and prescribed comparison

Both stages use the expanded training split of 2,111 captures: 1,337 Doc3D and 774 UVDoc. The 126 development captures are excluded from optimization. Training compositions preserve the recorded native frame proportions. The manifest SHA-256 is `24d17eb7f91e2f7fc3500551670b21705062931f742eb02315fef44278107286`.

The prescribed comparison has two training arms with the same geometry architecture, material decoder initialization, capture schedule and supervised objective:

- The fresh-weight control trains geometry for 50,000 updates.
- The pretraining arm learns masked reconstruction for 25,000 updates, transfers the photographic encoder, and then trains geometry for 50,000 updates.

Each update presents two capture groups with two RGB views per group. Both geometry arms use seed 12017, AdamW and the same learning-rate schedule. Supervision combines mean coordinate error, the worst 10% of coordinate errors, page-perimeter error and log aspect error. Pretraining adds 25,000 optimizer updates; this comparison therefore includes its additional training cost.

The final prescribed checkpoint from each geometry arm must be evaluated on all 126 native captures. Rejections and unsupported points retain their penalties. Required mapping errors remain below 1 pixel median and 2 pixels p95 in native source-photo coordinates. The comparison must retain the shared curled portrait, deep fold and landscape examples. Repeated use of this development set prevents an unseen-data generalization claim.

## Completed checks

The initial GPU check ran three optimizer steps for each phase with four 512 × 512 RGB views per update. Losses and gradients were finite with deterministic algorithms enabled. Recorded peak allocated CUDA memory was 361,790,976 bytes for the pretraining check and 671,547,392 bytes for the geometry check. Seventeen focused CUDA tests passed. These checks establish software and resource behavior on synthetic inputs.

The fixed-eight control completed 2,500 geometry updates on four Doc3D and four UVDoc training captures. Its final measurement pools both frozen RGB views of every capture. It measured 0.997835 pixels median, 10.979560 pixels p95 and 31.889658 pixels maximum in the 512-pixel analysis frame. It took 222.009 seconds after data preparation on an RTX 2080, with 634,043,392 peak allocated CUDA bytes and 17,224,900,608 peak process-RAM bytes. These training-fit measurements do not qualify the scanner accuracy target.

The training-error tail is concentrated in two UVDoc captures, `00_00099_1` and `00_00082_1`. Their per-capture p95 errors are 13.766330 and 13.921490 analysis pixels. The other six captures have p95 errors between 1.520466 and 2.359434 pixels.

A separate annotation-assisted diagnostic supplied an adjustable 23 × 16 grid of internal features for each training capture. It optimized those features against annotation coordinates while leaving the trained grid-upsampling weights unchanged. This bypassed the photographic encoder and the material decoder's attention layers. After 1,000 updates, the frozen grid decoder fit the eight training targets with 0.108055 pixels median error and 0.266933 pixels p95 in the 512-pixel analysis frame. This measures decoder capacity under relaxed inputs. It does not establish that the RGB model can infer those features or meet the native accuracy target.

The longer control completed 10,000 geometry updates from random weights using the same eight captures and seed. It measured 0.344908 pixels median error, 0.821341 pixels p95 and 8.542980 pixels maximum in the 512-pixel analysis frame. Training took 890.906 seconds on an RTX 2080, with 634,043,392 peak allocated CUDA bytes. The earlier 2,500-update trial remains unchanged. Both measurements describe fits to training captures; the full native comparison remains pending.

Masked-image pretraining completed 25,000 updates and presented all 2,111 training captures. The final minibatch had a normalized patch MSE of 0.337072. This reconstruction loss has no mapping-pixel units. Pretraining took 1,988.793 seconds on an RTX 3070, with 361,878,528 peak allocated CUDA bytes and 21,141,573,632 peak process-RAM bytes.

The full working-tree CPU suite passed 2,382 tests and skipped 84. A separate snapshot containing the committed project and this new family passed 2,339 tests and skipped 88; optional dataset availability accounts for different skip counts. Twenty-one focused CUDA tests passed. The checks cover encoder transfer, checkpoint recovery, exported geometry and replay from the original source pixels. Implementation hashes were unchanged across validation. Exact experiment references and hashes are recorded in [masked-page-pretraining-results.json](masked-page-pretraining-results.json).
