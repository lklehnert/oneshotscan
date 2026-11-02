# Source-region graph geometry

The source-region graph model scored 11.273 px median mapping error and 29.623 px p95 across all 126 fixed native development captures. All captures were accepted. The result fails the <1 px median / <2 px p95 target.

Each RGB-selected graph node receives patch samples and exchanges features with nearby nodes. The model predicts page coordinates at those nodes, and a classical triangle-mesh inverse supplies source coordinates for rectification. Training starts from random weights.

## Difference from earlier approaches

The earlier straight-content experiments sought connected curves that become straight on the page. The angle-rigidity experiments constrained relationships between geometric directions. Texture-intervention matching compared appearances after changing page content. This graph model uses none of those objectives. Its regions are selected by RGB similarity and proximity, and its trainable operations are local message passing and pooled context. It has no convolutional encoder or frozen coarse mapper. It retains the same supervised page-coordinate task; the experiment tests a different computational structure.

[SLIC](https://www.epfl.ch/labs/ivrl/research/slic-superpixels/) groups nearby pixels with similar color into regions called superpixels. The implementation selects region centers in a 512×512 RGB overview, adds nodes along the image-frame boundary and connects the nodes geometrically. [MeshGraphNets](https://arxiv.org/abs/2010.03409) demonstrates learned message passing on irregular meshes for physical simulation. It motivates the graph computation here but provides no document-scanner accuracy evidence or pretrained weights.

## Annotation-assisted transfer diagnostic

Before training, a diagnostic selected the graph nodes from RGB and then assigned their page coordinates from annotations. It inverted the resulting mesh and scored all 21,417 lattice sites on each of the fixed 126 native captures. Unsupported sites received the native source-photo diagonal penalty.

With region size 10 in the 512-pixel overview, the pooled error was 0.152479 px median and 0.704806 px p95 in native source-photo coordinates. The maximum was 18.172289 px. These measurements include the full capture set. An interrupted earlier run remains preserved separately; the completed report comes from a fresh run after correcting tiny floating-point overshoots in area resizing.

The diagnostic uses prohibited inference information to assign node coordinates. It does not qualify scanner accuracy, establish a global representation-error lower bound or show that RGB can predict those coordinates. Region extraction and mesh inversion use no learned weights, but this diagnostic is not a fully heuristic geometry scanner.

## Training and inference contracts

Graph supervision replays the exact original compositions of an existing training RGB cache. Every reused RGB row must match bit for bit. Fine coordinate targets come from the original annotation lattice, including its edges. The historical cache's half-pixel OpenCV resizing convention is reproduced only to verify its coarse targets; those coarse targets do not replace the fine graph labels.

A learnability control uses four capture IDs from each source. Capture-ID diversity does not imply eight independently deformed paper shapes.

The scanner accepts only one RGB photograph. The complete unit-square page domain and aspect ratio are predicted from RGB. It rejects a prediction if the inverse mesh does not cover the complete page domain. The foreground head does not trim the geometry. Accepted scans use original source-pixel resampling and the existing illumination correction, with no generated document content.

SLIC requires OpenCV's contrib `ximgproc` module. The package declares the headless contrib distribution as its OpenCV dependency. Training and graph inference also require the `train` extra for PyTorch.

The full CPU/export suite passed 2,640 tests, with 91 skips and 94 warnings. The focused graph and optical-cue GPU suite passed 76 tests with six trace warnings. Formatting and Git whitespace checks passed. The validation receipt also verified eight completed evidence reports, six native-image entries and 397 documentation links. A separate three-step, 512-pixel synthetic resource check used 0.882 GB of peak allocated CUDA memory for batch size two; it measured gradients and resources without testing scanner accuracy.

## Training-capture controls

The 10,000-step control completed on four Doc3D and four UVDoc training captures. Inverting the RGB-predicted coordinates gave 0.710280 px median and 1.620376 px p95 in square-640 training-image coordinates. All eight inverse maps supported every site on the 89×61 scoring lattice. The run took 537.2 seconds on an RTX 3070 and used 1.697 GB of peak allocated CUDA memory.

A second diagnostic assigned annotation coordinates to the same region nodes and inverted the same meshes. Its pooled error was 0.064462 px median and 0.443054 px p95 in the same training-image frame. One Doc3D lattice site was unsupported and received the 905.096680 px image-diagonal penalty. The difference between these measurements leaves a substantial prediction error beyond the measured interpolation error on these eight captures.

An independent 25,000-step run from random weights improved the same eight
training compositions to 0.350 pixels median mapping error and 0.847 pixels p95
on an 89 × 61 scoring lattice. Its maximum error was 291.754 pixels. All eight
maps had full scoring support. These measurements use the square-640 training
image frame; they do not establish native-photo development accuracy.

The full graph cache now covers all 2,111 training captures: 1,337 Doc3D and 774
UVDoc captures, with two views each. Preparation replayed fine geometry from the
original compositions and verified the reused RGB rows exactly. The graph cache
occupies 801,158,766 bytes and references the existing RGB array. Training and
development capture IDs have zero overlap.

An inverse-map audit found multiple source branches in one of the eight training
captures. Ranking overlapping triangles by their predicted foreground
probability reduced that capture's maximum error from 291.754 to 132.783 pixels;
its p95 changed from 1.747 to 1.482 pixels. The remaining large error persists
even when annotations select the nearest candidate. The audit changed no scanner
defaults.

## Complete native scanner result

The 3,066,378-parameter model completed 50,000 updates with batch size four and saw all 2,111 training captures. The run presented 200,000 compositions drawn from the two cached views per capture. It took 3,670.6 seconds on an RTX 2080, with 1,758,874,624 bytes of peak allocated CUDA memory and 4,897,828,864 bytes of peak process RAM.

Evaluation retained all 2,698,542 scoring points from the 177 × 121 lattice across 126 captures. The cached per-point errors reproduced the reported quantiles exactly. Thirty-two points across five captures received the 2,202.907 px unsupported-point penalty.

| Region or coordinate frame | Median mapping error | p95 mapping error |
| --- | ---: | ---: |
| All native source-photo points | 11.273 px | 29.623 px |
| Fold regions: normal turn ≥10° | 14.771 px | 35.593 px |
| Page margins: outer 5% per edge | 10.187 px | 29.228 px |
| All points in the 320-equivalent frame | 2.535 px | 6.521 px |

The predicted page-mask recall was 99.03% at the capture median and 97.83% at its minimum. Precision was 98.19% at the median and 96.25% at its minimum. These mask scores leave both omitted page pixels and retained background; they do not establish complete content preservation. Relative aspect error was 0.946% median and 6.492% p95. Material-line curvature, normalized to a 1,000-pixel output long edge, was 2.202 / 4.992 px median / p95 horizontally and 2.273 / 5.045 px vertically.

All accepted scans exactly replayed the saved source-pixel sampling addresses. Geometry processing took 9.908 seconds median and 10.291 seconds p95. Evaluation allocated 114,773,504 bytes of peak CUDA memory and reached 3,510,751,232 bytes of peak process RAM.

The shared curled-portrait, deep-fold and landscape cases scored 24.562 / 62.627 px, 15.057 / 30.201 px and 8.906 / 14.674 px respectively. Inspection shows wavy page borders, curved text and table rows, residual fold distortion and background along the page edges. The images retain the evaluation chart's orientation. No crop, added border or orientation adjustment was applied to improve their appearance.

This development set has been examined repeatedly during model selection. Its scores do not establish accuracy on unseen photographs.

Report paths and hashes are recorded in [the results metadata](source-region-graph-results.json). The separate [chromatic-defocus screen](chromatic-defocus-experiment.md) tests a non-ML optical cue and reports its image-formation limitation.

## Same native examples

The linked PNGs retain their original dimensions. The first row contains the same input pixels as every preceding comparison. The sampling-density heatmap and point overlay show the source nodes actually used for geometry. The illumination images accompany the source-pixel scan and do not alter its geometry score.

| Evidence | 08_00010_1: curled portrait | 08_00018_1: deep fold | 10_00041_1: landscape |
| --- | --- | --- | --- |
| Raw input | [![08_00010_1: raw input](examples/source-region-graph-native-v1/08_00010_1-input.png)](examples/source-region-graph-native-v1/08_00010_1-input.png) | [![08_00018_1: raw input](examples/source-region-graph-native-v1/08_00018_1-input.png)](examples/source-region-graph-native-v1/08_00018_1-input.png) | [![10_00041_1: raw input](examples/source-region-graph-native-v1/10_00041_1-input.png)](examples/source-region-graph-native-v1/10_00041_1-input.png) |
| Source-node sampling density | [![08_00010_1: Source-node sampling density](examples/source-region-graph-native-v1/source_region_graph-08_00010_1-source-sampling-density.png)](examples/source-region-graph-native-v1/source_region_graph-08_00010_1-source-sampling-density.png) | [![08_00018_1: Source-node sampling density](examples/source-region-graph-native-v1/source_region_graph-08_00018_1-source-sampling-density.png)](examples/source-region-graph-native-v1/source_region_graph-08_00018_1-source-sampling-density.png) | [![10_00041_1: Source-node sampling density](examples/source-region-graph-native-v1/source_region_graph-10_00041_1-source-sampling-density.png)](examples/source-region-graph-native-v1/source_region_graph-10_00041_1-source-sampling-density.png) |
| Actual graph nodes | [![08_00010_1: Actual graph nodes](examples/source-region-graph-native-v1/source_region_graph-08_00010_1-sampled-points.png)](examples/source-region-graph-native-v1/source_region_graph-08_00010_1-sampled-points.png) | [![08_00018_1: Actual graph nodes](examples/source-region-graph-native-v1/source_region_graph-08_00018_1-sampled-points.png)](examples/source-region-graph-native-v1/source_region_graph-08_00018_1-sampled-points.png) | [![10_00041_1: Actual graph nodes](examples/source-region-graph-native-v1/source_region_graph-10_00041_1-sampled-points.png)](examples/source-region-graph-native-v1/source_region_graph-10_00041_1-sampled-points.png) |
| Source-pixel rectification | [![08_00010_1: Source-pixel rectification](examples/source-region-graph-native-v1/source_region_graph-08_00010_1-scan.png)](examples/source-region-graph-native-v1/source_region_graph-08_00010_1-scan.png) | [![08_00018_1: Source-pixel rectification](examples/source-region-graph-native-v1/source_region_graph-08_00018_1-scan.png)](examples/source-region-graph-native-v1/source_region_graph-08_00018_1-scan.png) | [![10_00041_1: Source-pixel rectification](examples/source-region-graph-native-v1/source_region_graph-10_00041_1-scan.png)](examples/source-region-graph-native-v1/source_region_graph-10_00041_1-scan.png) |
| Illumination field preview | [![08_00010_1: Illumination field preview](examples/source-region-graph-native-v1/source_region_graph-08_00010_1-illumination.png)](examples/source-region-graph-native-v1/source_region_graph-08_00010_1-illumination.png) | [![08_00018_1: Illumination field preview](examples/source-region-graph-native-v1/source_region_graph-08_00018_1-illumination.png)](examples/source-region-graph-native-v1/source_region_graph-08_00018_1-illumination.png) | [![10_00041_1: Illumination field preview](examples/source-region-graph-native-v1/source_region_graph-10_00041_1-illumination.png)](examples/source-region-graph-native-v1/source_region_graph-10_00041_1-illumination.png) |
| Illumination-corrected scan | [![08_00010_1: Illumination-corrected scan](examples/source-region-graph-native-v1/source_region_graph-08_00010_1-corrected.png)](examples/source-region-graph-native-v1/source_region_graph-08_00010_1-corrected.png) | [![08_00018_1: Illumination-corrected scan](examples/source-region-graph-native-v1/source_region_graph-08_00018_1-corrected.png)](examples/source-region-graph-native-v1/source_region_graph-08_00018_1-corrected.png) | [![10_00041_1: Illumination-corrected scan](examples/source-region-graph-native-v1/source_region_graph-10_00041_1-corrected.png)](examples/source-region-graph-native-v1/source_region_graph-10_00041_1-corrected.png) |

The illumination PNGs are clipped for display. The gallery metadata retains the raw illumination-array references and their SHA-256 hashes. Resized JPEGs used for visual inspection are excluded from this public gallery.
