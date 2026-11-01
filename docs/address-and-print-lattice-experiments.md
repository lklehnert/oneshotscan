# Categorical source addresses and print-lattice phase

The categorical source-address model measured 10.5653 pixels median mapping error and 27.8581 pixels p95 after 2,500 updates on eight fixed training captures. Its matched continuous-coordinate control measured 0.3979 pixels median and 0.9641 pixels p95. These errors use the prepared 640-pixel training frame. Neither model has a full native development evaluation in this experiment.

## Categorical source addresses

Each point on a 45 × 31 paper grid predicts twelve decisions that encode its source x and y coordinates. Each decision selects one of four quadrants within the preceding coordinate interval. Training supplies the correct preceding decisions and minimizes categorical negative log likelihood. Inference keeps four candidate prefixes per point and returns the most likely complete address. The coordinate-control head predicts x and y directly.

The arms share the feature-extractor architecture and its initial weights. Their output heads and geometry objectives differ. Both use the same eight fixed compositions, with four Doc3D and four UVDoc training captures, 384 × 384 RGB inputs, seed 5219, a batch of eight and 2,500 updates. Neither arm loads a frozen coarse mapper. Both also predict the page aspect ratio.

The final training minibatch measured the categorical model through its free-running decoder, without supplying annotation prefixes. Its maximum error was 390.8246 prepared-frame pixels; the coordinate control's maximum was 6.5262 pixels. The categorical formulation failed this training-fit control. Its likelihood loss and the coordinate control's distance loss have different units, so the mapping errors provide the comparison.

## Print-lattice phase without learned weights

The classical scanner looks for periodic texture in printed content. Two nonparallel periodic patterns could provide image-space displacement measurements through their phase, which records where each repetition falls within a cycle. This implementation first detects the page through contrast, forms a complete-page boundary mesh and samples an initial raster from the original photograph. It then searches the raster's Fourier spectrum for two strong, nonparallel peaks. Candidate phase fields must pass its support and consistency checks before they can change the mesh.

Inference uses an ordinary unmarked RGB photograph. It uses no learned weights, camera intrinsics, supplied page dimensions or added patterns. The detected opposite-side arclengths determine the initial aspect ratio. The scan is resampled from the original source pixels, with a classical bright-pixel envelope for illumination correction. These choices do not establish correct geometry or aspect ratio.

The scanner and its matched phase-disabled boundary control were evaluated on all 126 fixed native development captures. Both accepted all captures and measured 10.1446 pixels median error and 52.0774 pixels p95 in original source-photo coordinates. Unsupported points retained their penalties, including the 2,202.9072-pixel maximum error. Source-pixel replay was exact for every capture.

No phase correction activated. Every capture failed the same gate: the scanner found no reliable pair of nonparallel periodic print carriers. Its per-capture mapping-error summaries therefore match the boundary control exactly. This evaluation measures the boundary path and the failed cue detector; it supplies no native evidence that the phase reconstruction improves rectification.

The saved deep-fold scan, `08_00018_1`, contains large white gaps and warped content. Invalid pixels occupy 30.76% of its output. The scoring lattice marks 7,144 of 21,417 points unsupported. This capture has a native median error of 81.9734 pixels and p95 equal to the 2,202.9072-pixel failure penalty. The [support audit](print-lattice-visible-support-audit.json) records these measurements from the saved validity mask.

The accuracy target remains below 1 pixel median and 2 pixels p95 across all 126 captures, including rejected and unsupported points. Repeated use of this development set prevents an unseen-data generalization claim. Exact reports, checkpoint hashes and resources are recorded in [address-and-print-lattice-results.json](address-and-print-lattice-results.json). The [architecture comparison](architecture-comparison.md) shows the same curled portrait, deep fold and landscape photographs for both classical configurations.

## Implementation checks

The full CPU suite passed 2,382 tests and skipped 84. Thirty-nine focused CUDA tests passed. Formatting and Git whitespace checks passed, and the nine authored Python files retained the same hashes throughout validation. The gallery check verified 51 image entries and preservation of all 144 previously linked comparison images.
