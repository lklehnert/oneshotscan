# Command-line and browser builds

For a prebuilt executable, see [GitHub Releases](https://github.com/lklehnert/oneshotscan/releases).

[Output files](#output-files) · [GPU](#scan-with-a-gpu) · [Browser](#build-the-browser-scanner) ·
[Training](training.md) · [Diagnostics](diagnostics.md) · [Benchmarks](benchmarks.md) · [Releases](releases.md)

## Build the scanner

The Makefile targets Linux x86-64. Install stable Rust with rustup. On
Ubuntu 24.04, install the remaining dependencies and build the executable.

```sh
sudo apt-get install git curl make binutils cmake ninja-build pkg-config \
  libclang-dev g++ libc6-dev python3.12-venv
git clone https://github.com/lklehnert/oneshotscan.git
cd oneshotscan
make
```

Run the remaining commands from the repository root. This one scans a
sample photo and writes `sample.pdf`.

```sh
./oneshotscan docs/examples/creased-paper-input.jpg -o sample.pdf
```

The first build needs internet access and several GB of disk space. It
downloads and verifies native libraries and pretrained weights, generates
training pages and [fine-tunes two models](training.md). The resulting
`./oneshotscan` includes the models and CPU runtime. You can copy it to
another Linux x86-64 machine and scan offline.

On other Linux distributions, install Python 3.12 with `venv`, GNU Make 4.3+,
CMake, Ninja, pkg-config, libclang and a C/C++ toolchain with static glibc
and libstdc++. For other platforms see [native packages](releases.md#build-a-desktop-archive)
or the [mobile build](../mobile/README.md#run-on-a-phone).

| Command | What it runs |
| --- | --- |
| `make` | Build the CLI, reusing unchanged models and build outputs. |
| `make test` | Run rustfmt, Clippy and Rust tests. Skips training. |
| `make train` | Write the models and `training.json` to `.build/models/`. |
| `make web` | Build the browser scanner with the same models. Requires Emscripten. |

## Output files

`./oneshotscan photo.jpg` writes `photo.scan.pdf` beside the original.
The CLI prints the output path to stdout and shows progress on a terminal
via stderr. Run `./oneshotscan --help` for all options.

| Option | Effect |
| --- | --- |
| `-o PATH` or `--output PATH` | Choose the output path. |
| `--overwrite` | Replace an existing output. The input photo is always protected. |
| `--raw-output` | Save the corrected page as a lossless PNG. The default name is `photo.scan.png`. |
| `--rotate 90` | Rotate counterclockwise after reading the EXIF orientation. Also accepts 0, 180 and 270. |
| `--long-edge` | Set the longer side in pixels (32–8192, default 2400). |
| `--dpi` | Set the physical size on the PDF page (36–2400, default 300). The pixel count stays the same. |
| `--jpeg-quality` | Set JPEG quality in the PDF (1–100, default 88). |
| `--threads` | Set the number of CPU threads (1–256, default 2). |

For masks, intermediate images and fold coordinates, see [Inspect a scan](diagnostics.md).

### Searchable PDFs

Install Tesseract 5 on your `PATH`. Check the installed languages, then
choose the ones you need.

```sh
tesseract --list-langs
./oneshotscan letter.jpg --ocr=deu+eng
```

Use `--ocr` for English or `--ocr=deu` for German. The language argument
requires `=`. OCR works only with PDF output.

The CLI sends the corrected JPEG to Tesseract over stdin. It places each
recognized word in an invisible text layer at the word's position on the
page. If Tesseract finds no words, you still get the image. If the command
fails, the CLI stops before writing the PDF.

## Scan with a GPU

Linux x86-64 builds can run inference on an NVIDIA GPU. Other desktop builds
use the CPU.

| Option | Behavior on Linux x86-64 |
| --- | --- |
| `--device auto` (default) | Try CUDA and retry on the CPU if the worker or inference fails. |
| `--device cpu` | Skip GPU discovery. |
| `--device gpu` | Fail if CUDA cannot run the scan. |

Install a CUDA build of ONNX Runtime supporting API 22, together with the
driver, CUDA and cuDNN versions it requires. Version 1.23.2 was tested on
an RTX 2080. If the library is outside the search path, set
`ONESHOTSCAN_GPU_LIBRARY` or pass `--gpu-library /path/to/libonnxruntime.so`.
Use a trusted library.

The executable unpacks the GPU worker and models into a private temporary
directory. Set `TMPDIR` to a filesystem with at least 300 MB free that
allows execution.

## Build the browser scanner

Use the Linux tools above and the [Emscripten SDK](https://emscripten.org/docs/getting_started/downloads.html).
The tested setup used CMake 3.31, Ninja and the versions below. Replace
`/path/to/emsdk` with your SDK directory.

```bash
rustup toolchain install 1.99.0 --profile minimal --target wasm32-unknown-emscripten
export RUSTUP_TOOLCHAIN=1.99.0
/path/to/emsdk/emsdk install 4.0.23
/path/to/emsdk/emsdk activate 4.0.23
source /path/to/emsdk/emsdk_env.sh
make web JOBS=4
python3 -m http.server 8000 --bind 127.0.0.1 --directory .build/web/site
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) and drop a JPEG or PNG of up to
16 megapixels onto the page. Download the image-only PDF or the lossless
PNG. The worker corrects EXIF orientation and uses one CPU thread, a
2400-pixel long edge and the CLI's PDF defaults. The photo stays in memory
on the device.

**New scan** opens the picker. Cancelling or failing a scan leaves the
previous result available. A successful scan or **Close** releases it.

### Build with existing models

If you already have `uvdoc.onnx` and `mbd.onnx`, replace `make web JOBS=4`
with the command below. It checks `training.json` if present, downloads
and verifies OpenCV and ONNX Runtime Web, then packages all five models.

```sh
python3.12 tools/web.py --models /path/to/models --jobs 4
```

### Browser and server requirements

- The first scan loads about 85 MB. Later scans use the browser's HTTP
  cache. A 12 MP photo used about 1.4 GB of renderer memory in desktop Chromium.
- The worker needs WebAssembly SIMD, exception handling, [JSPI](https://emscripten.org/docs/porting/asyncify.html),
  module workers and `DecompressionStream`. Emscripten 4.0.23 marks JSPI as
  experimental. Chromium 160 and Firefox 162 were tested on Linux.
- Serve only `.build/web/site/`. Keep the two runtimes, scripts and models
  together. Relative URLs work under a subdirectory. Cross-origin isolation
  is optional.
- Serve `.wasm` as `application/wasm`, `.js` and `.mjs` as JavaScript and
  `.bin` as raw bytes. The worker decompresses the gzip model files itself.

### Test the browser build

Run the following in a Python environment. The Playwright test starts a
local server, limits requests to static GETs and checks invalid input,
cancellation, recovery of the previous scan and both downloads.

```sh
python -m pip install playwright
python -m playwright install --only-shell chromium
python tools/test-web.py
```

[Rust target](https://doc.rust-lang.org/rustc/platform-support/wasm32-unknown-emscripten.html) ·
[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/deploy.html)

## Generate a dataset

The [dataset guide](training.md#generate-a-dataset) covers page layouts,
folds, camera settings and the reference files for each photo.

## Release packages

See [release packages](releases.md) for platform requirements, archive
builds and GitHub Actions cleanup.
