> Historical record from the initial smoke phase. Implementation-status statements and training recipes are superseded by [the current results](results.md) and [reproduction protocol](reproduction.md). Synthetic-strip training is disabled under the Doc3D/UVDoc-only policy.

# Primary-source and project-instruction evidence

This record connects the checked assumptions to primary-source passages and the
local instruction audit. Search was used for discovery; the linked pages were
then read individually. Quotations preserve the source wording, with line
wrapping for readability. GitHub and dataset landing pages can change; the
versioned UVDoc paper below is arXiv v2.

## Project instructions

[`project-inspection.json`](project-inspection.json) records the live inspection:

- Workspace: `/home/cip/2022/at69yvos/flatscan-1shot`.
- HEAD: `07eaa7c9f142df8c56340e079a306cfadc12a613`, with an empty tracked tree.
- `AGENTS.md` was checked at the filesystem root and every ancestor through the
  repository root. All six paths were absent.
- The repository was searched for `AGENTS.md`, `CLAUDE.md`, and `CONTRIBUTING.md`;
  none was present. Generated, Git, artifact, and dataset directories excluded
  from that search are enumerated in the JSON record.
- The current task-authored `README.md` was read in full and its SHA-256 recorded.
  This usage documentation was authored for the prototype after the initial
  empty commit.

The inspection command printed any instruction file it found and the full
README. The record distinguishes absent instructions from documents that were
actually present and read.

## Two geometric and architectural distinctions

### Material coordinates and projector coordinates

The [UVDoc paper, section 3](https://arxiv.org/html/2302.02887v2), describes a
printed material grid and a separate depth measurement:

> We then capture pairs of RGB-D images of deformed papers using the Intel
> RealSense SR305 depth camera: one image in regular lighting and one in UV
> lighting (Fig. 2).

It recovers 3D points using grid image positions, depth values, and camera
intrinsics. Printed grid identities therefore have a material-coordinate
interpretation; depth is an additional measured input in that capture pipeline.

The [OpenCV GrayCodePattern reference](https://docs.opencv.org/3.4.0/d1/dec/classcv_1_1structured__light_1_1GrayCodePattern.html)
states for `getProjPixel`:

> For a (x,y) pixel of a camera returns the corresponding projector pixel.

The [primary camera-projector calibration study](https://pmc.ncbi.nlm.nih.gov/articles/PMC5751596/),
section 1, states:

> Finally, the 3D surface point is reconstructed based on triangulation,
> providing that the system parameters have been obtained through the system
> calibration.

Its section 3.2 models the projector as an inverse camera. This supports the
calibrated camera-projector reconstruction model; none of its accuracy numbers,
fringe coding, or multi-frame acquisition results is attributed to this project.

The [official decoding tutorial](https://docs.opencv.org/4.x/dc/da9/tutorial_decode_graycode_pattern.html)
loads camera intrinsics, distortion, rotation, and translation, rectifies images,
and reconstructs a point cloud. It uses two cameras and a sequence of projected
patterns. It supports the need for geometric calibration and the meaning of
projector coordinates; it does not validate a single-exposure Gray-code method.

**Consequence for this prototype:** material-grid indices parameterize the page,
whereas projected-grid indices identify projector rays. `restore_material` fits
an explicit page-to-image map. `restore_projected` uses calibrated camera and
projector rays, then intrinsically flattens the reconstructed patch. A projector
index is not silently used as a page coordinate. The calibration, correspondence,
and complete-depth requirements are checked in `camera.py`, `pipeline.py`, and
`tests/test_grid_camera.py` / `tests/test_pipeline_cli.py`.

### Learned geometric mapping and generated document content

The [UVDoc paper, section 4](https://arxiv.org/html/2302.02887v2), says:

> Finally, \(G\) is bilinearly interpolated to the original image size. This
> upsampled backward mapping is used to generate the full-resolution unwarped
> image.

Its introduction defines backward mapping as sampling pixel coordinates from
the input image. The independent primary implementation check is
[DocTr++ `inference.py`](https://raw.githubusercontent.com/fh2019ustc/DocTr-Plus/master/inference.py):
its `rec` function reads `im_ori`, predicts a backward map, and calls
`F.grid_sample` on the tensor made from `im_ori`.

**Consequence for comparisons:** these learned geometric methods also preserve
source-image sampling in their unwarping stage. They are geometric-mapping
baselines, not content generators as a class, and are not guaranteed quality
upper bounds. This prototype's distinction is that its learned outputs are
identified marker observations; the subsequent fit and resampling are explicit.
The [DewarpNet repository](https://github.com/cvlab-stonybrook/DewarpNet) separately
provides shape-network and texture-mapping-network training, consistent with the
UVDoc paper's description of its stacked geometric approach.

## Capture and label assumptions

The [UVDoc capture README](https://raw.githubusercontent.com/tanguymagne/UVDoc-Dataset/main/capture/README.md)
identifies UV lights, RealSense D435/SR305 cameras, UV-ink dots, and regular lights.
Its exported raw layout includes separate `rgb`, `uv`, `depth`, `grid2d`, and
`grid3d` files. This agrees with the paper's paired-exposure description.
A stationary paired capture is not evidence of simultaneous marker and clean
RGB capture on a normal phone. The prototype requires registered input planes
and reports the missing real acquisition work.

The paper also warns about material-grid boundary placement:

> Note that on the paper boundary, we deviate slightly from a perfectly regular
> grid by offsetting the border dots a little, so that they fully fit on the paper
> and can be detected more easily.

Thus an 89 × 61 index layout does not establish perfectly regular physical
boundary spacing. The importer records its regular-grid assumption and requires
explicit coordinate conventions. Captured depth and annotation steps also do
not imply noise-free metric ground truth. Only the simulator's labels are
computed directly from its own geometry.

The capture repository's [license](https://raw.githubusercontent.com/tanguymagne/UVDoc-Dataset/main/LICENSE)
begins with “MIT License” and “Copyright (c) 2023 Tanguy MAGNE”. This verifies the
code-license statement, not blanket rights for every external texture.

## Dataset availability and split evidence

The [Doc3D authors' repository](https://github.com/cvlab-stonybrook/doc3D-dataset)
states:

> It contains 100k images with the following ground-truths:

It lists 3D coordinates, depth, UV, backward mapping, albedo, normals, and
checkerboard fields. It also states:

> Please send an email to request the meshes (.obj)

and directs train/test splitting by mesh IDs. This supports geometry-level split
isolation and makes mesh availability a separate dependency from image access.
The current README contains both a newer Hugging Face link and older credentialed
download-script instructions; this project does not execute those old scripts.

The [linked primary distribution](https://huggingface.co/datasets/StonyBrook-CVLab/doc3D-dataset)
confirms the access boundary:

> This repository is publicly accessible, but you have to accept the conditions
> to access its files and content.

No access conditions were accepted and no gated files were downloaded. These
sources support using Doc3D as a potential geometric source; raw dataset RGB
alone is not an image of this prototype's marker pattern. A full Doc3D marker
rendering adapter and real-data pretraining remain unimplemented.

## Evaluation terminology and comparison protocol

The [UVDoc paper, section 5.2](https://arxiv.org/html/2302.02887v2), states:

> We evaluate OCR performance using the character error rate (CER) and edit
> distance (ED).

It separately names aligned distortion as AD and defines horizontal/vertical
line straightness using warped one-pixel line images. This verifies that ED is
an OCR edit distance, AD is aligned distortion, and the repository's coordinate
line diagnostic is not the official raster-line metric.

The [official UVDoc model repository](https://github.com/tanguymagne/UVDoc) adds
an important correction:

> The MS-SSIM and AD values for the UVDoc benchmark reported in our paper
> mistakenly were calculated based on only half of the UVDoc benchmark (for our
> method as well as related works).

It supplies corrected full-benchmark values and official prediction/evaluation
scripts. The paper's older table is therefore not used as a current comparison
result. The [DewarpNet README](https://github.com/cvlab-stonybrook/DewarpNet)
independently notes different SSIM implementations in MATLAB 2018b and 2020a and
OCR changes caused by preprocessing. Comparison requires a pinned protocol.

The [DocUNet primary page](https://www3.cs.stonybrook.edu/~cvl/docunet.html)
describes original photos, document-centered crops, and flatbed scans, plus
MS-SSIM and LD evaluation. The [WarpDoc primary page](https://sg-vilab.github.io/event/warpdoc/)
states that WarpDoc contains 1,020 camera images and records the June 8, 2022
addition of digital reference images with margins. These consulted descriptions
do not establish a registered marker channel. The paper's UVDoc benchmark uses
50 held-out images and paired shaded/unshaded data; it remains an unexecuted
external evaluation here.

A distinct “WarpDoc-R” release or subset was not verified from the consulted
WarpDoc primary page. The 0.25 mm Brown–Seales accuracy figure was not verified
from the primary PDF and is not claimed for this prototype. These unresolved
items remain listed as unverified.

## Evidence scope

The source checks support acquisition semantics, dataset access, metric naming,
and baseline classification. They do not establish this detector's real-world
accuracy or mobile performance. Executed tests, artifact identities, synthetic
measurements, rejected reconstructions, and missing hardware/data dependencies
are recorded separately in [`validation.json`](validation.json),
[`smoke-results.json`](smoke-results.json), and [`results.md`](results.md).
