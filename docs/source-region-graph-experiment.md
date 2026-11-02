# Source-region graph geometry

This experiment tests geometry prediction on an irregular graph whose nodes are selected from the photograph. Each node receives RGB patch samples and exchanges features with nearby nodes. The model predicts page coordinates at the nodes, and a classical triangle-mesh inverse supplies source coordinates for rectification. The model starts from random weights.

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

A from-scratch 50,000-step graph trial is running on this corpus, followed by
complete native evaluation on all 126 development captures. Its scanner result
remains pending.

Report paths and hashes are recorded in [the results metadata](source-region-graph-results.json). The separate [chromatic-defocus screen](chromatic-defocus-experiment.md) tests a non-ML optical cue and reports its image-formation limitation.
