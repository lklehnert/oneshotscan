# Native C4 and C1 diagnostics

The [comparison](gallery.md) keeps the raw photographs first and shows explicit
rejections for the training-content retrieval scanner. Every image below is
copied from a completed native126 evaluation without resizing.

The geometry-only scan resamples the original RGB. The corrected scan also
applies the estimated illumination gains. Illumination PNGs are clipped displays;
the raw archives preserve the original float32 fields. The red sampling points
show actual source addresses at the recorded output stride. Sampling density
counts rounded valid addresses in the original photograph.

These networks predict a complete map without selecting discrete source-cue
observations or using a learned heatmap. Their constraint-cue arrays are empty,
and all six cue-density PNGs are black. Those images supply no confidence or
RGB-contrast evidence. The rejected retrieval attempts produced no geometry or
illumination fields.

| Saved output | Curled portrait: `08_00010_1` | Deep fold: `08_00018_1` | Landscape: `10_00041_1` |
| --- | --- | --- | --- |
| Raw RGB | [PNG](08_00010_1-input.png) | [PNG](08_00018_1-input.png) | [PNG](10_00041_1-input.png) |
| C4 geometry-only scan | [PNG](cyclic-08_00010_1-scan.png) | [PNG](cyclic-08_00018_1-scan.png) | [PNG](cyclic-10_00041_1-scan.png) |
| C4 corrected scan | [PNG](cyclic-08_00010_1-corrected.png) | [PNG](cyclic-08_00018_1-corrected.png) | [PNG](cyclic-10_00041_1-corrected.png) |
| C4 illumination display | [PNG](cyclic-08_00010_1-illumination.png) | [PNG](cyclic-08_00018_1-illumination.png) | [PNG](cyclic-10_00041_1-illumination.png) |
| C4 sampled source points | [PNG](cyclic-08_00010_1-sampled-points.png) | [PNG](cyclic-08_00018_1-sampled-points.png) | [PNG](cyclic-10_00041_1-sampled-points.png) |
| C4 source-sampling density | [PNG](cyclic-08_00010_1-source-sampling-density.png) | [PNG](cyclic-08_00018_1-source-sampling-density.png) | [PNG](cyclic-10_00041_1-source-sampling-density.png) |
| C4 inferred page mask | [PNG](cyclic-08_00010_1-predicted-page-mask.png) | [PNG](cyclic-08_00018_1-predicted-page-mask.png) | [PNG](cyclic-10_00041_1-predicted-page-mask.png) |
| C4 empty cue display | [PNG](cyclic-08_00010_1-constraint-cue-density.png) | [PNG](cyclic-08_00018_1-constraint-cue-density.png) | [PNG](cyclic-10_00041_1-constraint-cue-density.png) |
| C4 raw fields | [NPZ](cyclic-08_00010_1-raw.npz) | [NPZ](cyclic-08_00018_1-raw.npz) | [NPZ](cyclic-10_00041_1-raw.npz) |
| C1 geometry-only scan | [PNG](conventional-08_00010_1-scan.png) | [PNG](conventional-08_00018_1-scan.png) | [PNG](conventional-10_00041_1-scan.png) |
| C1 corrected scan | [PNG](conventional-08_00010_1-corrected.png) | [PNG](conventional-08_00018_1-corrected.png) | [PNG](conventional-10_00041_1-corrected.png) |
| C1 illumination display | [PNG](conventional-08_00010_1-illumination.png) | [PNG](conventional-08_00018_1-illumination.png) | [PNG](conventional-10_00041_1-illumination.png) |
| C1 sampled source points | [PNG](conventional-08_00010_1-sampled-points.png) | [PNG](conventional-08_00018_1-sampled-points.png) | [PNG](conventional-10_00041_1-sampled-points.png) |
| C1 source-sampling density | [PNG](conventional-08_00010_1-source-sampling-density.png) | [PNG](conventional-08_00018_1-source-sampling-density.png) | [PNG](conventional-10_00041_1-source-sampling-density.png) |
| C1 inferred page mask | [PNG](conventional-08_00010_1-predicted-page-mask.png) | [PNG](conventional-08_00018_1-predicted-page-mask.png) | [PNG](conventional-10_00041_1-predicted-page-mask.png) |
| C1 empty cue display | [PNG](conventional-08_00010_1-constraint-cue-density.png) | [PNG](conventional-08_00018_1-constraint-cue-density.png) | [PNG](conventional-10_00041_1-constraint-cue-density.png) |
| C1 raw fields | [NPZ](conventional-08_00010_1-raw.npz) | [NPZ](conventional-08_00018_1-raw.npz) | [NPZ](conventional-10_00041_1-raw.npz) |

Each raw archive contains the grid, full backward sampling coordinates and
validity mask, displayed sampling points and their validity, the empty cue
array, illumination and predicted pixel-extent field. Retained arrays are
bit-exact to the finished evaluation archives. The [gallery receipt](gallery.json)
records archive hashes and image dimensions.
