# oneshotscan

Turn one document photograph into an unwarped, illumination-corrected scan.
The Rust CLI uses **V4 Localized → classical illumination correction**. There
are no quality modes or alternative pipelines.

V4 uses the original RGB photograph for paper detection and geometry, including
its surroundings. It combines four UVDoc views and checks an oriented crop when
the predicted page and mask disagree. The backward map samples the original
photo once, not the resized inference image. Classical correction estimates an
RGB paper-brightness envelope and divides it out in linear light. This is the
`classical` result from the comparison, not the more constrained `bounded-classical`.

## Build and scan

Install Rust, OpenCV 4 development headers (`core`, `imgproc`, `imgcodecs`),
`pkg-config`, libclang, and a C++ toolchain. For example, on Fedora:

```sh
sudo dnf install rust cargo gcc-c++ clang-devel opencv-devel pkgconf-pkg-config
cargo build --release --locked
```

Install the CPU shared library from an [ONNX Runtime release][ort] (1.22 or
newer in the 1.x series; tested with 1.23.2), and prepare `models/uvdoc.onnx`
and `models/mbd.onnx` as described below. Then run:

```sh
target/release/oneshotscan \
  --image photo.jpg --output scan-result \
  --ort-library /absolute/path/to/libonnxruntime.so
```

The output directory must not exist. Use `--rotate 90` for a counterclockwise
reading-orientation adjustment after EXIF orientation, `--long-edge` to change
the output size (default 2400 px), or `--models` to point to a different asset
folder. Scanning is offline and does not require Python or PyTorch.

| File | Contents |
| --- | --- |
| `corrected.png` | Unwarped scan with the classical correction applied. |
| `scan.png` | Same unwarped scan without illumination correction. |
| `valid.png` | White where the backward map samples available photo pixels. This is not a segmentation mask. |
| `lighting-support.png` | White where valid pixels also project onto predicted paper. Correction may fade to identity within this region when no nearby paper sample is available. |
| `illumination.npy` | Float32 `H × W × 3` linear-RGB effective transmission (reciprocal of the applied gain), in RGB order. `1` means no correction. Values above `1` represent darkening. This is a relative estimate, not a lux measurement. |
| `backward-map.npy` | Float64 `45 × 31 × 2` grid of `(x, y)` pixel centers in the EXIF-oriented original. The grid includes page endpoints. |
| `pipeline.json` | Dimensions, rotation, pose-rescue decision, and support counts. |

The corrected image is `sRGB(clamp(linear(raw) / transmission, 0, 1))` before
PNG quantization. Using the already quantized `scan.png` for this calculation
introduces another rounding error. Unsupported pixels retain their raw values
(white for coordinates outside the photograph).

## Prepare the model assets once

The upstream checkpoints are not bundled. Use a full Git clone: the exporter
reads the exact upstream architecture definitions from the pinned historical
revision and verifies each checkpoint's SHA-256 before loading it. The conversion
step was tested with Python 3.12, PyTorch 2.7.1, and ONNX 1.18.0. A CPU build is enough.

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

UVDoc (~32 MB after conversion) predicts only geometry, and the DocRes MBD
model (~202 MB) predicts only the paper mask. Neither model generates scan RGB.
See [third-party notices](THIRD_PARTY.md). Use only trusted model and runtime files.

## Limits and development

The classical method assumes predominantly neutral paper. Tinted paper and
large or dense illustrations can bias the estimate; a single image cannot
uniquely separate stock color from colored lighting. The method does not
recover clipped highlights, occluded text, or physical page dimensions.

Run `cargo test --locked` for the geometry, sampling and correction tests.
See [migration checks](docs/verification.md) and the [pre-migration
snapshot][history] for the original research, benchmarks, and galleries.

[ort]: https://github.com/microsoft/onnxruntime/releases
[history]: https://github.com/lehlud/oneshotscan/tree/63eddb911cfe053a82df55ff5ac8a96c414e62c9
