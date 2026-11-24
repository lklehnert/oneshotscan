# Setup

## Build the scanner

Install Rust, OpenCV 4 development headers (`core`, `imgproc`, `imgcodecs`),
`pkg-config`, libclang, and a C++ toolchain. For example, on Fedora:

```sh
sudo dnf install rust cargo gcc-c++ clang-devel opencv-devel pkgconf-pkg-config
cargo build --release --locked
```

Use the CPU shared library from an [ONNX Runtime release](https://github.com/microsoft/onnxruntime/releases)
(1.22 or newer in the 1.x series; tested with 1.23.2). Pass its path to the CLI
as `--ort-library`.

## Prepare the models once

The model checkpoints are not bundled. The conversion tool downloads the pinned
upstream model definitions and verifies the SHA-256 of each definition and of
the local checkpoint before loading it. Scanning itself is offline and does not
require Python or PyTorch.

The conversion was tested with Python 3.12, PyTorch 2.7.1, and ONNX 1.18.0.
Run these commands from the repository root:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install onnx==1.18.0

mkdir -p models
curl -fL --max-filesize 32158393 -o models/uvdoc.pkl \
  https://raw.githubusercontent.com/tanguymagne/UVDoc/4c9b82b537057aff2526e6dd118a847cdd072e82/model/best_model.pkl
curl -fL --max-filesize 712981585 -o models/mbd.pkl \
  https://huggingface.co/spaces/qubvel-hf/documents-restoration/resolve/e9d734906ea26ec569a8daeac0bfd14f495990ab/data/MBD/checkpoint/mbd.pkl

python tools/export-models.py uvdoc models/uvdoc.pkl models/uvdoc.onnx
python tools/export-models.py mbd models/mbd.pkl models/mbd.onnx
```

The scanner looks in `models/` by default. Use `--models` to point to another
folder. Use only trusted model and runtime files.

## Output files

The CLI creates a new output directory; it never overwrites an existing one.
The default long edge is 2400 pixels. `--rotate` applies a counterclockwise
reading-orientation adjustment after EXIF rotation.

| File | Contents |
| --- | --- |
| `corrected.png` | Unwarped scan with illumination correction. |
| `scan.png` | Unwarped scan sampled from the original photo, without illumination correction. |
| `valid.png` | White where the backward map samples available photo pixels. |
| `lighting-support.png` | White where valid pixels also project onto predicted paper. |
| `illumination.npy` | Float32 `H × W × 3` linear-RGB effective transmission, the reciprocal of the applied gain. `1` is no change; values above `1` represent darkening. This is not a lux measurement. |
| `backward-map.npy` | Float64 `45 × 31 × 2` grid of `(x, y)` pixel centers in the EXIF-oriented original, including page endpoints. |
| `pipeline.json` | Dimensions, rotation, pose-rescue decision and support counts. |

The correction operates on the linearized source samples before PNG
quantization. It assumes mostly neutral paper. Tinted stock and large dark
illustrations can bias the estimate; the scanner cannot reconstruct content
that is clipped or hidden in the original.
