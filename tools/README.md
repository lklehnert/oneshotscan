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
| `pipeline.json` | Inference device, dimensions, rotation, geometry refinement decisions (including `boundary_refinement_used` for paper boundary adjustments), support and edge cleanup counts. |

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
nearby printed rules must agree before the scanner corrects local shear.
The final scan is rendered directly from the original photo in one resampling
pass.

The final pass does not crop the page. It compares a narrow band at the scan
edge with the backing in the original photo. It uses confirmed transitions
along an edge to fill gaps where individual rows lack reliable mask or
backing samples. When an uncorrected strip already matches the nearby paper
in the raw scan, it transfers the local illumination gain instead of
replacing the paper texture. Ambiguous edges, such as print that reaches the
edge of the paper, are left alone when the evidence is insufficient.
