# Setup

## Build the scanner

On Linux x86-64, install stable Rust, Python 3.12 with `venv`, GNU Make 4.3 or
newer, CMake, Ninja, pkg-config, libclang, and a C/C++ toolchain with static
glibc and libstdc++. For example, on Ubuntu 24.04 (with Rust installed via rustup):

```sh
sudo apt-get install git curl make binutils cmake ninja-build pkg-config \
  libclang-dev g++ libc6-dev python3.12-venv
git clone https://github.com/lehlud/oneshotscan.git
cd oneshotscan
make
```

The first build downloads the verified native libraries and checkpoint inputs,
creates a training environment, and downloads just the required RGB images and
annotations from the UVDoc training archive. It fine-tunes the two prediction
heads starting from the upstream weights, exports ONNX graphs, and links them
into `./oneshotscan`. Allow several GB of free build space and an internet
connection for the first build. You can copy the executable elsewhere and scan
offline without installing any libraries or model files for CPU use.

## Train and build again

An unchanged second `make` does not retrain or rebuild. `make train` stops
after producing the models and `.build/models/training.json`, which records
the subset, optimization steps, validation scores, and model hashes. Use
`make TRAIN_SAMPLES=128 TRAIN_EPOCHS=2` to change the training budget. The
default is 64 samples and one epoch. Dataset byte ranges and checkpoint
downloads are cached in `.build/training-data/`.

To train with CUDA, use an environment with CUDA-enabled PyTorch and the
packages in `tools/training-requirements.txt`, then run
`make TRAIN_PYTHON=/path/to/python TRAIN_DEVICE=cuda`. The environment built
automatically by Make uses CPU PyTorch. `make test` checks the Rust code without
running training.

## Release packages

A push to `deploy` trains once and passes the same two ONNX files and training
receipt to six native build jobs. Each checks the model hashes, embeds the
models, and runs PNG/PDF smoke tests before uploading its archive. Publishing
requires all six archives and verifies their SHA-256 checksums. Release tags
and filenames contain the first 10 commit SHA characters and the commit date
(`YYYY-MM-DD`).

| Platform | Architectures | Package |
| --- | --- | --- |
| Linux | x86-64, ARM64 | `.tar.gz` with a statically linked executable |
| macOS 14+ | Intel, Apple silicon | `.tar.gz` with an executable linked only to OS libraries and frameworks |
| Windows 11 | x86-64, ARM64 | `.zip` with `oneshotscan.exe` and its app-local Microsoft C/C++ runtime |

OpenCV and ONNX Runtime are statically linked on all six targets. On Windows,
keep the runtime DLLs next to the executable. Outside Linux x86-64, current
release builds use CPU inference. Other targets, including 32-bit builds and
mobile platforms, are not in the release matrix.

All six targets passed the native builds and PNG/PDF smoke tests in the
[validation run](https://github.com/lehlud/oneshotscan/actions/runs/45700558480).
That run used the same previously trained model pair on every runner, without
retraining or publishing a release.

To reproduce a release archive on a native builder with Python 3.12+, stable
Rust, CMake, Ninja, and the OS toolchain, use `tools/release.py --help`. Pass
`--models` pointing to both exported ONNX files and their `training.json`.
This step does not retrain. Linux builders also need pkg-config and libclang;
Linux x86-64 additionally uses Poppler for its PDF smoke test. macOS uses Xcode
and pkg-config. Windows uses Visual Studio with the Windows SDK and native LLVM.
Use a version of LLVM supported by your MSVC headers, and set `LIBCLANG_PATH`
to its `bin` directory if it is installed outside the default location.

## Scan with a GPU

The Linux x86-64 executable needs no GPU drivers for CPU use. In automatic mode it
can use an NVIDIA GPU with an installed CUDA build of ONNX Runtime supporting
API 22. Use ONNX Runtime 1.23.2 (tested on an RTX 2080) or a compatible newer
build, plus its required driver, CUDA and cuDNN libraries. The standalone
executable carries a dynamically linked worker for this optional path. GPU
mode stages the worker and embedded models in a private temporary directory;
use an executable `TMPDIR` with at least 300 MB free. If the worker is
unavailable or CUDA inference fails, `auto` retries with the static CPU runtime.

Use `--device cpu` to skip GPU discovery, or `--device gpu` to require CUDA
instead of falling back. Set `--gpu-library /path/to/libonnxruntime.so` (or
`ONESHOTSCAN_GPU_LIBRARY`) if the trusted runtime is not on the library path.

## Output files

Given a JPEG or PNG photo, the scanner saves `<image stem>.scan.pdf` beside
the input. The PDF embeds a JPEG at quality 88 by default and has no OCR text
layer. Use `--jpeg-quality` to adjust compression and `--dpi` to set the
physical size without resampling. `--long-edge` controls the pixel resolution
(default 2400). `--rotate` applies a counterclockwise reading-orientation
adjustment after EXIF rotation.

Use `--raw-output` to save `<image stem>.scan.png` instead, with the same
geometry and light correction but lossless encoding. Use `--output PATH` for
a custom location. Existing files are protected unless you pass `--overwrite`;
the input is always protected.

After dewarping, the scanner can trim a strip of background or a backing sheet
that the predicted boundary includes. It can also follow a curved side edge
when a sustained color transition supports it along most of the page. That
adjustment can move the boundary slightly inward or outward to avoid cutting
into the paper. If two light sheets meet with nearly no contrast, the scanner
can use two visible ends of a straight edge, provided the middle looks like
paper on both sides and does not already have a supported outer edge.
Uncertain sections of a curved edge fall back toward the predicted boundary.

When a sharp fold protrudes at matching positions on opposite edges against
a dark background, the scanner traces those tips before rendering. Other
continuous edges of the sheet can also be recovered. An exposed corner can
anchor a short section of the front sheet where light paper overlaps it.
The measured paper strip can contribute to relighting even where the
model mask stopped short.

When the backward map compresses part of a photo, the renderer samples an
area scaled to the local stretch in each direction. This reduces moiré and
broken strokes on fine print at smaller output sizes. The renderer keeps the
center sample at native scale and when extra taps would sample outside the
predicted paper or available photo. The number of taps is capped, so very
large reductions can still show some aliasing.

For pipeline diagnostics, add `--artifacts DIR` with a new directory name:

| File | Contents |
| --- | --- |
| `corrected.png` | Final scan with illumination correction and edge cleanup. |
| `scan.png` | Unwarped scan sampled from the original photo, without illumination correction. |
| `valid.png` | White where the backward map samples available photo pixels. |
| `lighting-support.png` | White where valid pixels also project onto predicted paper. |
| `edge-cleanup.png` | White where the final pass removed background or corrected a lighting seam at the page edge. |
| `illumination.npy` | Float32 `H × W × 3` linear-RGB effective transmission before edge cleanup, the reciprocal of the applied gain. `1` is no change; values above `1` represent darkening. This is not a lux measurement. |
| `backward-map.npy` | Float64 `H × W × 2` grid of `(x, y)` pixel centers in the EXIF-oriented original, including page endpoints. Use `grid_hw` in `pipeline.json` for its dimensions. |
| `pipeline.json` | Inference device, dimensions, rotation, geometry refinement decisions (including `boundary_refinement_used` for paper boundary adjustments and `crease_refinement_used` for sharp-fold adjustments), support and edge cleanup counts. |

The full RGB gain map is kept in memory only when these artifacts are
requested. Skipping it saves 12 bytes per output pixel without changing
the final scan.

The classical correction operates on the linearized source samples before
quantization. A broad paper estimate protects print; a finer estimate tracks
narrow crease shadows only where neighboring pixels resemble exposed paper.
It assumes mostly neutral paper. Tinted stock and large dark illustrations can
bias the estimate; the scanner cannot reconstruct content that is clipped or
hidden in the original.

When text provides too little evidence for a refinement, the scanner can use
the paired edges of long printed strips and panels. It looks for edges in
both brightness and relative color. A wide panel can provide independent
measurements of its two sides, so the scanner can correct changing width as
well as bending. It tests the fit against withheld edge samples, and can also
use nearby lines of text that agree on a local bend. These adjustments are
limited to the interior of the page mapping. On sparse forms, at least three
nearby printed rules must agree before the scanner corrects local shear. Their
measurements take precedence where the rules provide support, while the other
structural guides still control the rest of the scan.
After boundary refinement, three overlapping long rules can remove
small residual waves if their measured displacements agree. This
adjustment keeps the page outline fixed.
On ruled forms, consecutive exposed edge samples can recover a narrow
top or bottom margin clipped by the predicted contour. The scanner can
also use the shared side of a printed frame, the parallel ends of a
barcode, and agreement between rows of a small text block to refine
the interior geometry.

A separate local adjustment looks for sharp kinks along printed rules or panel
edges in both orientations. It requires three separated traces that agree on
the fold location and checks that the kink predicts held-out samples better
than a smooth curve. Straight printed edges help limit the correction between
the detected kinks. Across a verified vertical fold, nearby strips of text
provide finer alignment when their row spacing agrees on both sides.
Isolated lines can also guide a small asymmetric correction when the glyph
baselines support the same kink in separate sets of letters. That fit uses
the already refined mesh and does not resample the final image. Repeated
glyph shapes of similar size can also reveal horizontal compression. A
width adjustment requires agreement across several rows and is limited
to the supported section of the crease. A body-text pass compares
glyph baseline profiles on both sides of the fold. It corrects residual
vertical offsets where several successive lines match through the crease
and stops where their alignment breaks at a gutter. For isolated lines
near the lower edge, a vertical contrast filter compares printed strokes
on both sides of the fold. Agreement between the two profiles can support
small shifts and changes in character height. The displacement fades to
zero at the page edge. Where compressed glyphs touch, the scanner also
measures the spacing of vertical ink edges. It uses both flanks as a
reference and checks the estimate on separate sets of rows. The
horizontal correction stays consistent across the paragraph to avoid
tilting its letters. In the supported band, a final comparison of
individual lines can also correct local changes in their height.
For repeated lines on a verified fold, a higher-resolution pass checks
the lean of both edges of an upright stroke. It also compares the upper
and lower edges of the letter bodies with the surrounding text and adjusts
local widening or narrowing when independent rows agree.
A verified fold
also allows a wider color difference between connected areas of exposed and
shaded paper. When the darker paper is supported by printed strokes, the
relighting pass compresses highlights to retain detail under the stronger
gains. Aligned strokes can extend an already confirmed shadow through
densely printed areas when the neighboring paper has a similar color.
Where paper is unusually bright and ink is measurably weaker than in
nearby lines, the scanner restores some stroke contrast and strengthens
the resolved ink cores. The paper anchors
are also checked at preview resolution for larger outputs, while the gain
still uses the full-resolution paper samples.

The final scan is rendered directly from the original photo in one resampling
pass.

The final pass does not crop the page. It compares a narrow band at the scan
edge with the backing in the original photo. It uses confirmed transitions
along an edge to fill gaps where individual rows lack reliable mask or
backing samples. When an uncorrected strip already matches the nearby paper
in the raw scan, it transfers the local illumination gain instead of
replacing the paper texture. A nearby sample behind the page can also
identify a thin colored fringe where a mark on the backing ends close to
the paper edge. Ambiguous edges, such as print that reaches the edge of
the paper, are left alone when the evidence is insufficient.
