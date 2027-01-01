# Setup

## Build the scanner

On Linux x86-64, install stable Rust, Python 3.12 with `venv`, GNU Make 4.3 or
newer, CMake, Ninja, pkg-config, libclang, and a C/C++ toolchain with static
glibc and libstdc++. For example, on Ubuntu 24.04 (with Rust installed via rustup):

```sh
sudo apt-get install git curl make binutils cmake ninja-build pkg-config \
  libclang-dev g++ libc6-dev python3.12-venv
git clone https://github.com/lklehnert/oneshotscan.git
cd oneshotscan
make
```

The first build downloads the verified native libraries and pretrained model
inputs and creates a training environment. It generates its training pages
locally, fine-tunes the geometry and paper-mask heads, exports ONNX graphs,
and links them into `./oneshotscan`. Allow several GB of free build space and
an internet connection for the first build. You can copy the executable
elsewhere and scan offline without installing libraries or model files for
CPU use.

## Build the browser scanner

Use the Linux build tools above, rustup and the Emscripten SDK. The tested
toolchain uses Rust 1.99.0, Emscripten 4.0.23, CMake 3.31 and Ninja. Run the
following from the project root, substituting your SDK path.
[Emscripten SDK setup](https://emscripten.org/docs/getting_started/downloads.html)

```sh
rustup toolchain install 1.99.0 --profile minimal --target wasm32-unknown-emscripten
export RUSTUP_TOOLCHAIN=1.99.0
/path/to/emsdk/emsdk install 4.0.23
/path/to/emsdk/emsdk activate 4.0.23
source /path/to/emsdk/emsdk_env.sh
make web JOBS=4
python3 -m http.server 8000 --bind 127.0.0.1 --directory .build/web/site
```

`make web` shares `make train`'s model pair. With existing `uvdoc.onnx` and
`mbd.onnx`, run `python3.12 tools/web.py --models /path/to/models --jobs 4`
in place of `make web` to skip training. If present, `training.json` is checked
against the weights. The build downloads checksum-pinned OpenCV and ONNX
Runtime Web, then bundles the five models with lossless gzip compression.

Open `http://127.0.0.1:8000/` and choose or drop a JPEG or PNG of a single
sheet. The scanner uses one CPU thread, EXIF orientation, a 2400-pixel
long edge and the CLI's PDF defaults. The page accepts up to 16 megapixels.
The first scan loads about 85 MB on demand. Subsequent requests use the
browser's normal HTTP cache. A 12-megapixel test in desktop Chromium used
about 1.4 GB of resident memory in the renderer process.

Only serve `.build/web/site/`. All asset URLs are relative, so a subdirectory
works. Serve `.wasm` as `application/wasm`, `.mjs` and `.js` as JavaScript,
and `.bin` as raw bytes. The worker decompresses the model files itself.
Keep both runtimes, their JavaScript files and the models together when
updating the directory.

The regular Rust and OpenCV pipeline calls ONNX Runtime Web in the same
worker through JavaScript Promise Integration (JSPI). Emscripten 4.0.23
marks JSPI as experimental. The browser needs WebAssembly SIMD, exception
handling, JSPI, module workers and `DecompressionStream`. Cross-origin
isolation is optional. Tested on Linux with Chromium 160 and Firefox 162.
[Rust target](https://doc.rust-lang.org/rustc/platform-support/wasm32-unknown-emscripten.html) ·
[JSPI](https://emscripten.org/docs/porting/asyncify.html) ·
[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/deploy.html)

The worker processes files in memory and exits on completion or cancellation.
**New scan** opens the photo picker. The previous scan stays available if
you cancel or the next scan fails. Completing a new scan or choosing **Close**
releases the previous preview and download URLs. The **Scan** view saves
`photo.scan.pdf` or `photo.scan.png` for an input named `photo.jpg`.

Run the optional end-to-end check in a Python environment with Playwright.
It serves the built directory on loopback, restricts requests to static GETs,
checks invalid input, cancellation and recovery of the previous scan, and
downloads both outputs.

```sh
python -m pip install playwright
python -m playwright install --only-shell chromium
python tools/test-web.py
```

## Train and build again

An unchanged second `make` does not retrain or rebuild. `make train` produces
the models and `.build/models/training.json`, which records the generator
configuration, split IDs, optimization steps, validation and test scores,
and model hashes. It generates 64 training and 12 pages each for validation
and testing by default. Change the budget with `TRAIN_SAMPLES`, `TRAIN_EPOCHS`,
and `TRAIN_HELD_OUT`. Use `TRAIN_SEED` to change the samples and
`TRAIN_SYNTHETIC_CONFIG` to pass a generator configuration file. The cache
at `.build/training-data/` holds the verified pretrained weights and model
definitions. With those files and the Python environment already available,
training runs offline.

To train with CUDA, use an environment with CUDA-enabled PyTorch and the
packages in `tools/training-requirements.txt`, then run
`make TRAIN_PYTHON=/path/to/python TRAIN_DEVICE=cuda`. The environment built
automatically by Make uses CPU PyTorch. `make test` checks the Rust code
without running training.

### Recover a misframed foreground sheet

The embedded scanner can try a second mask when the standard contour has
weak support in the photograph. It runs the geometry again if the proposed
mask mostly lies inside the first contour. The scanner accepts the new crop
only when it is substantially smaller, has stronger observed paper edges,
and retains any accordion correction found by the standard scan.
The diagnostic report records the decision in `alternate_crop_selected`.
When supplying an external `--models` directory, pass
`--foreground-mask src/assets/foreground-mask.onnx` to enable this step.

The bundled mask was trained on 3,072 generated pages (seed 93723811,
checkpoint at epoch 7), then fine-tuned on 1,536 pages with more background
objects and sheets (seed 6789237, checkpoint at epoch 4). The training and
export recipe requires only the synthetic generator and the training
environment. Exact binary reproduction depends on library versions.

```sh
python tools/train-foreground-mask.py /tmp/foreground-mask.onnx
```

### Print directions

The scanner embeds `src/assets/print-tangent.onnx` to estimate residual
local text direction. To rebuild this auxiliary model, add Pillow to the
training environment and supply three local font files. The bundled run
used Noto Sans, Cantarell and Noto Sans Italic, in that order.

```bash
python -m pip install Pillow==13.0.0
python tools/train-print-directions.py /tmp/print-tangent.onnx \
  --fonts '/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf' \
          /usr/share/fonts/abattis-cantarell-vf-fonts/Cantarell-VF.otf \
          '/usr/share/fonts/google-noto-vf/NotoSans-Italic[wght].ttf'
```

The training script generates 300,000 distorted patches, including curved
and sharply folded print, diagrams, shadow bands and blank regions. It picks
the checkpoint with the lowest loss on 256 patches from separate page
textures. The export compares mirrored predictions and returns the local
row slope and confidence on an eight-pixel grid. Font files and rendering
library versions affect the generated training images.

The bundled ONNX file has SHA-256
`83891060f0ad812b6feb4096be6c8c8ce012a69fd560b4d911ef429d43eaad8c`.

### Print baselines

`src/assets/baselines.onnx` estimates the positions of text baselines on a
rectified preview. Rebuild it in the same environment with Pillow installed.
The bundled training run used Liberation Sans and Serif in regular, bold
italic and italic styles, followed by DejaVu Sans and Serif. Font order
matters because the renderer samples the list by index.

```bash
python tools/train-print-baselines.py /tmp/baselines.onnx \
  --fonts /usr/share/fonts/liberation-*-fonts/*Regular.ttf \
          /usr/share/fonts/liberation-*-fonts/*Italic.ttf \
          /usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf \
          /usr/share/fonts/dejavu-serif-fonts/DejaVuSerif.ttf
```

The default run trains on 384,000 patches from 104 synthetic page textures.
It selects the checkpoint with the lowest loss on 192 patches from 16 other
textures. The bundled graph has SHA-256
`4d4e4404d244eb1d057650ab1b51b6c93f0f4574bc4ca55143ba6305bb2a1667`.

### Generate a dataset

The generator needs Python, NumPy, and OpenCV. The two training commands use
it directly. Export a dataset when you want to inspect it or train another model.

```sh
python tools/synthetic_documents.py --output /tmp/document-data \
  --train 128 --validation 24 --test 24 --jobs 3
python tools/test_synthetic_documents.py
```

The same seed, split, index, configuration, and library versions reproduce a
sample. Files are organized into `train`, `validation`, and `test`.
`manifest.json` records parameters, sample IDs, and library versions. Every
sample directory contains:

| File | Contents |
| --- | --- |
| `photo.png` | Synthetic camera image, including any simulated JPEG loss. |
| `reference.png` | Flat printing before lighting and camera effects. |
| `paper.png` | Binary mask of the photographed sheet, excluding other papers and objects. |
| `backward.npy` | 89×61×2 array of input-photo `[x, y]` coordinates on a uniform grid of the flat page, including its endpoints. |
| `folds.json` | Each sharp crease as paired polylines in source pixels (`xy`) and normalized flat-page coordinates (`uv`). |

Add `--forward-map` to also save `forward.npy`, an H×W×2 array of flat-page
`[u, v]` coordinates at every camera pixel. Pixels outside the target sheet
contain NaNs. The extra labels are intended for training a model that predicts
page coordinates directly in the photograph.

The renderer combines flat paper, smooth curls, single creases, accordion
folds, crossing creases, and mixed oblique folds. It projects a height field
through a perspective camera onto textured backgrounds, optionally with
overlapping background objects. The target sheet stays in frame and its own
panels do not occlude one another. That keeps the backward map single-valued.
Print layouts include multi-column prose, forms, invoices with barcodes,
charts, and procedural illustrations. The camera varies angle, focal
distance, radial distortion, exposure, shadows, blur, noise, and JPEG quality.

Select `"rigid-accordion"` in `folds` for horizontal creases or
`"rigid-oblique-accordion"` for creases at varying angles. Both families use
parallel, sharp folds between planar panels that preserve their flat
dimensions. Their metadata includes the focal length in pixels and the
projection center. Add either family explicitly to a training or test profile.

Pass `--config profile.json` to the generator or
`make train TRAIN_SYNTHETIC_CONFIG=profile.json` to train with a profile.
For example, the following profile emphasizes large, strongly folded pages.

```json
{
  "formats": ["a4", "letter", "legal", "landscape"],
  "folds": ["flat", "round", "accordion", "cross", "mixed", "mixed"],
  "layouts": ["article", "report", "flyer", "form", "invoice"],
  "backgrounds": ["wood", "fabric", "stone", "desk", "tiles"],
  "cameras": ["clean", "phone", "wide", "low-light"],
  "long_edge": [600, 1400],
  "fold_strength": [0.55, 1.0],
  "clutter": 0.85
}
```

Omitted keys use the defaults. Repeating an entry increases its sampling
weight. `clutter` controls the probability of adding each background object.

### Experimental crease detector

The CPU experiment in `tools/crease-detector.py` learns a crease heatmap from
image features and the generator's exact labels. Threshold selection and
testing use separate generated splits. The report measures localization
within three pixels at a 384-pixel long edge and counts false alarms on
pages without sharp creases.

```sh
python tools/crease-detector.py train --output /tmp/crease-model \
  --seed 202311 --samples 80 --held-out 20
python tools/crease-detector.py predict --model /tmp/crease-model/crease.xml \
  --image docs/examples/accordion-folded-printout-input.jpg \
  --output /tmp/accordion-crease.png
```

To turn a heatmap into candidate polylines, first scan the same input with
`--artifacts /tmp/accordion-base`, then run:

```sh
python tools/crease-detector.py trace --heatmap /tmp/accordion-crease.png \
  --artifacts /tmp/accordion-base --output /tmp/accordion-folds.json
```

The tracer searches for both axial and inclined lines in the backward map
and checks that the heatmap supports the line across the sheet. With a raw
scan available, it also looks for lighting changes or contour kinks near
both ends before accepting a candidate.
Inspect the candidates against the photo and correct or remove false lines
before passing the file to the scanner.

Use `--detected-fold-lines /tmp/accordion-folds.json` to let the scanner
review machine-detected lines. It compares the same printed rows in the
standard scan and in candidate warps. The lines can guide a local text
correction or a refit of the mesh. Corner folds that meet adjacent
edges can guide text correction. The scanner also tries individual
proposals when several lines were found. When no text correction or mesh
refit passes review, it can align the margin to the four observed paper
edges while retaining the geometry of the interior. That alignment
requires a fold connecting two observed edges and an independently
measured kink at one end. Near the border it limits
outward motion to segments where several neighboring measurements agree.
For a mostly horizontal fold, matching printed glyphs can also support separate
scale corrections on the two faces. The scanner fits the correction on one
set of printed rows at a time and checks it against the other rows. It moves
complete image rows together and keeps the measured crease fixed, so the scale
correction keeps horizontal rules straight. If glyph bounding boxes do not
support a correction, the scanner measures the spread of dark ink within each
glyph and checks it against the held-out rows. The selected method and its
measurements appear in `detected_fold_review`.

For one crease spanning opposite edges, the review can also estimate two
projective faces from the paper edges and the shared crease. It uses this
estimate when the face proportions agree across plausible camera geometries
and the resulting map preserves the outline and agrees with any usable print.

The final review can also fit scales jointly between neighboring fold panels.
It checks matching glyphs on held-out portions of each fold, fixes the page
extent and keeps the remapping monotonic. The report calls this method
`joint panel scale`.

To measure the end-to-end effect of crease detection, run the simulated
document benchmark with the scanner and the detector's XML checkpoint.

```sh
python tools/benchmark-folds.py --scanner ./oneshotscan \
  --scanner-models .build/models --crease-model /tmp/crease-model/crease.xml \
  --generated 16 --seed 202311 --output /tmp/crease-benchmark --jobs 2
```

Use the detector's reported `threshold_from_validation` with `--threshold`
to evaluate it at its selected operating point. Each case compares the
normal scan, the reviewed detector polylines, and the generator's true crease lines.
The CSV reports source pixel error in the central 90% of each page dimension,
within 4% in normalized page coordinates of a crease, and at the outer border.
The fold bend error measures the change in displacement on either side of
the crease over a span of 5% in normalized page coordinates, excluding
intersections and the edge of the page. A uniform translation or shear
does not affect this metric.
For generated pages it also reports the fraction of border samples that
land almost entirely outside the paper mask.
Missing or rejected fold candidates use the normal scan for that variant.
The `contour_qualified_fold_variants` section in `summary.json` measures
the supplied-fold step on pairs with an identical input map and a baseline
outline that agrees with the synthetic reference. It reports the coverage and
the reason pairs were excluded. The overall aggregate measures the full
scanner, including localization errors. Use a scanner build that emits
`before-supplied-folds.npy` for the controlled comparison.
Each contour record includes the per-side RMS distance of corresponding
points. `edge_shape_rms_px` measures the bidirectional distance to the
nearest segment of the opposite outline. `edge_along_rms_px` measures the
arc-length offset from each corresponding reference point after projection
onto the reference edge. This separates silhouette errors from shifts of
page coordinates along an edge. `corner_error_px` reports the individual
corner offsets.
The mesh refit requires fold polylines joining opposite edges and can reject
some generated reference folds. The summary gives coverage for each variant
and separate errors for folded and unfolded pages. It counts pages where the
normal scan failed and excludes them from aggregate errors.
Add `--review-reference` to run the same candidate review on the true creases
as on the detected creases. This measures the effect of knowing the correct
crease locations in the input photo separately from forcing the mesh refit.
Both variants still estimate where the creases belong on the flattened page.
For generated pages with creases, the JSON also reports the displacement
perpendicular to the true crease in normalized page coordinates under
`fold_chart`. The match counts show how many reference points the scan map
could place within one source pixel.

Omit `--generated` for the ten controlled cases with axis-aligned folds.
Their JSON report compares where the exact creases land on the flattened
page with their true positions. It measures the error again after a
piecewise linear coordinate change that aligns those positions while holding
the page edges fixed.

### Compare standard scans

Compare two scanner builds on the same generated reference pages without a crease detector.

```bash
python tools/benchmark-folds.py --generated 288 --seed 79301157 \
  --scanner ./baseline/oneshotscan --scanner-models ./models \
  --comparison-scanner ./candidate/oneshotscan --comparison-models ./models \
  --output /tmp/oneshotscan-geometry-comparison
```

The `comparison` section of `summary.json` reports paired errors and deltas for
all pages, folded pages and smooth controls. For generated documents it also
breaks them down by fold family, paper format, camera, layout, background and
input resolution. The median, 90th percentile and maximum deltas show how the
change varies across pages. Availability counts identify pages scanned by both
builds, by either build alone, or by neither. Per-page results and failures
also appear in `loss.csv`.

The scanner uses supported long text runs to correct bent baselines and
nonuniform spacing across a paragraph. A separately checked paragraph margin
can also constrain horizontal alignment. When this step applies,
`pipeline.json` records the supporting rows and strips under `paragraph_spacing`.

After crop selection, the scanner tests whether a single perspective map
and a radial lens correction explain all four edges in the photograph.
A passing `flat_sheet` records the lens coefficient, per-side support and
residuals. This path skips further print fitting. Explicit fold lines and
native panel detections take precedence over the flat-sheet fit.

On other pages, the scanner estimates residual slopes on a
1,136-pixel preview. It integrates them along each row and also tries a
solution that limits drift across gaps in the print. Both keep the corners
and the top and bottom edges fixed. Points on the two side edges can slide
along those edges. A separate baseline detector checks the same source
points in both grids. At least six rows must match, with a measurable change
on three or more and at least two becoming straighter. A row whose vertical
scatter increases by more than 0.20 preview pixels vetoes the candidate.
The `print_directions` receipt reports the counts and the mean scatter
before and after correction on affected rows at a 1,200-pixel long edge.

The `print_baselines` pass fits a shared vertical displacement field to
tracked lines. It checks how well the corrected strokes line up between
sample columns. Dense paragraphs can support a finer pass. Repeated print
also provides independent constraints on horizontal stretch. The fit
penalizes rapid variation between rows to limit artificial character slant.
A second preview checks the spacing and margins of regular paragraphs.

For ruled tables the scanner looks for at least four rows with similar
endpoints, including three wide rows, and columns crossing those rows.
Clusters of steep short tracks that disagree with the table can come from
barcodes. The scanner drops those tracks before fitting and records
`filtered_bars` in the baseline receipt. Table rules alone do not count
toward the six text tracks needed to estimate character widths. A column
correction requires coherent displacement across the table.

At render time the scanner estimates foreshortening from the viewing rays
of the final grid. It tests several candidate width-to-height ratios against
the local distances expected on an unstretched sheet. Disagreement across
focal lengths, grid resolutions and a planar estimate reduces the adjustment.
On curved sheets it also tests 36 possible directions of parallel straight
lines on the surface, allowing diagonal folds. Their common 3D direction
and the arc length across them give an additional estimate. The contribution
is limited to 0.04 in log aspect and affects only the output dimensions.
`projected_hw` records the initial output dimensions and `output_hw` the
rendered dimensions. Both use height first. The requested long edge stays
fixed. A single image leaves some camera parameters ambiguous, especially
when the page occupies only a small portion of the photograph.

### Geometry evaluation, December 2026

The stage study replayed the same saved grids for both alternatives. It
required a paper IoU of at least 0.97 and a bidirectional 95th-percentile
error of at most 1.5% of the photo's long side on every edge at boundary,
paragraph and direction stages. The reference was the direction stage.
The candidate used a flat-sheet fit where supported, otherwise baseline
and spacing corrections. The table pass was evaluated on synthetic forms
and the measured pages. Counts below include eligible pages where the
candidate declined to make a correction.

| Series | Qualified | Row scatter | Spacing error | Column drift |
| --- | ---: | ---: | ---: | ---: |
| Mixed test, seed 736921 | 539 / 768 | 3.121 → 2.681 | 3.121 → 2.946 | 4.737 → 4.403 |
| Flat test, seed 203189 | 266 / 320 | 2.510 → 0.926 | 1.396 → 0.565 | 3.087 → 1.198 |
| [UVDoc measured surfaces](https://github.com/tanguymagne/UVDoc-Dataset) | 46 / 50 | 1.001 → 0.944 | 0.975 → 0.953 | 1.189 → 1.178 |

All values are page means in pixels at an 800-pixel long edge. The study
used 35 × 35 points over the central 90% for row and column scatter and
`chart_row_spacing_rms_800` for spacing. Row scatter includes tilt. The
synthetic series used 500–1392 pixel photos and 133 × 91 reference grids.
The mixed series cycled through the six default fold families plus rigid
and oblique accordion folds. Row scatter improved by over 0.15 pixels on
166 mixed pages and worsened by over 0.15 on four. The largest increase
was 0.91 pixels. Neither the flat nor the measured series had a regression
above 0.15 pixels on any of the three metrics.

A separate CLI run used 240 combinations of layout, format and fold
family (seed 9114382) before the final crop and table guards. Of 240 scans,
181 qualified throughout the stages from boundary to final. On those pages
row scatter fell from 3.338 after paragraph fitting to 2.717 at the final
grid. On the 166 qualifying grids without a flat-sheet fit, the additional
ruling estimate reduced mean absolute log aspect error from 0.07113 to
0.06907. Six improved by over 0.02 and one worsened by over 0.02.

The local 3D displacement experiment increased row scatter on measured
surfaces. A learned edge adjustment recovered 14 mixed contours but added
over two percentage points of background at the rim on five already valid
pages. Both experiments stayed out of the default scan. Partial tables,
severe foreshortening and overlapping sheets remain difficult cases.

## Release packages

Pull requests to `master` run checks. A push to `master` also starts the
release workflow after those checks pass. A push to `deploy` starts it
directly. Runs for the same commit are serialized and skip published tags.
The workflow checks the [mobile signing secrets](../mobile/README.md#signed-builds)
before training. It then passes the same two ONNX files and training
receipt to six native build jobs. Each checks the model hashes, embeds the
models, and runs PNG/PDF smoke tests before uploading its archive. In parallel,
Android and iOS sign and verify their apps from the same commit. Publishing
requires all eight packages and verifies their SHA-256 checksums. The release
stays in draft until every upload succeeds. A retry resumes the draft. Release tags
and filenames contain the first 10 commit SHA characters and the commit date
(`YYYY-MM-DD`).

After a push finishes, [Clean up builds](../.github/workflows/cleanup.yml)
removes the Actions copies of published desktop and mobile packages and their
training artifacts. Temporary uploads expire after one day even if publishing fails.
After expiry, rerun the entire workflow to regenerate the models and packages.
Successful pushes keep the three newest automatic releases by publication
time. Cleanup preserves tags, manual releases, drafts and prereleases.

To reclaim space from older runs before the next build, use Python 3.11+ and
an authenticated GitHub CLI. Preview the selection first, then apply it:

```sh
python3 tools/prune_ci.py lklehnert/oneshotscan
python3 tools/prune_ci.py lklehnert/oneshotscan --apply
```

Both commands target temporary release artifacts from completed runs.
Unpublished builds qualify after one day. Add `--releases` to include older
automatic releases. A manual run of **Clean up builds** on `master` previews
both lists by default. Select **apply** to delete them.

| Platform | Architectures | Package |
| --- | --- | --- |
| Linux | x86-64, ARM64 | `.tar.gz` with a statically linked executable |
| macOS 14+ | Intel, Apple silicon | `.tar.gz` with an executable linked only to OS libraries and frameworks |
| Windows 11 | x86-64, ARM64 | `.zip` with `oneshotscan.exe` and its app-local Microsoft C/C++ runtime |
| Android | ARM64, x86-64 | Signed `.aab` for Google Play |
| iOS | ARM64 | Signed `.ipa` for App Store Connect |

OpenCV and ONNX Runtime are statically linked on all six desktop targets. On Windows,
keep the runtime DLLs next to the executable. Outside Linux x86-64, current
desktop packages use CPU inference. The mobile apps run the same Rust scan pipeline with native
camera capture and OCR on each platform.

All six desktop targets passed the native builds and PNG/PDF smoke tests in the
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
the input. The PDF embeds a JPEG at quality 88 by default. Use `--jpeg-quality`
to adjust compression and `--dpi` to set the
physical size without resampling. `--long-edge` controls the pixel resolution
(default 2400). `--rotate` applies a counterclockwise reading-orientation
adjustment after EXIF rotation.

`--ocr` adds a searchable layer to the native PDF. Install `tesseract` 5 on
`PATH` with the language data shown by `tesseract --list-langs`. Use `--ocr`
for English, `--ocr=deu` for German or `--ocr=deu+eng` for both. The flag uses
an equals sign for the language argument. The CLI passes the final JPEG to
Tesseract on standard input and places the returned TSV word boxes in PDF
coordinates. A failed OCR command stops export before the output is published.
Pages with no detected words keep their image. The browser build produces
image-only PDFs. The [mobile app](../mobile/README.md) supplies native OCR
boxes to the shared writer.

Use `--raw-output` to save `<image stem>.scan.png` instead, with the same
geometry and light correction but lossless encoding. Use `--output PATH` for
a custom location. Existing files are protected unless you pass `--overwrite`;
the input is always protected.

Use `--fold-lines folds.json` to supply crease polylines in source pixels
after EXIF orientation and before any explicit `--rotate`. The file contains
an array of lines, with each line an array of `[x, y]` points. A line must join
opposite paper edges. Lines joining the same pair of edges must be disjoint;
each line from one pair must cross each line from the other pair exactly once.
The scanner snaps nearby endpoints to the recovered contour. When the
existing map supports a straight inclined crease, the scanner retains its
inclination and adjusts the widths of its neighboring panels. Other
supported folds become shared edges of rectified patches, with independent
derivatives on either side.
The `supplied_folds` diagnostics record the snapped polylines,
`preserves_fold_angles`, and the row or column indices of any crease edges
placed on the mesh.
When repeated text rows support an adjustment near a supplied crease, the
scanner applies it on the adjacent faces while holding the crease in place.
The receipt records this as `text_aligned_near_folds`.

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

Add `--geometry-stages` to save the intermediate backward maps of the crop
the scanner selects. They use the same source coordinates and endpoint
convention as `backward-map.npy`, but each stage may have a different grid
size.

| File | Stage |
| --- | --- |
| `stage-localized.npy` | After model inference and localization. |
| `stage-text.npy` | After the first text or printed-structure refinement. |
| `stage-boundary.npy` | After the initial boundary pass, before native fold correction. |
| `stage-surface.npy` | After native fold and form refinement, before paragraph refinement. |
| `stage-row-alignment.npy` | After aligning paragraph rows, before adjusting paragraph spacing and margins. |
| `stage-paragraph.npy` | After paragraph spacing and margin adjustments. |
| `stage-plane.npy` | After the optional flat-sheet fit. |
| `stage-directions.npy` | After checking residual print directions. |
| `stage-baselines.npy` | After measuring baselines, repeated print and paragraph alignment. |

Use the same flag with `tools/benchmark-folds.py` to report per-stage
geometry and contour scores for the baseline scanner. The summary compares
geometry after the boundary stage only on pages that pass the existing
contour checks at the input to each transition.

The benchmark also projects horizontal lines from the known flat page into
each scan and reports their tilt and bend in pixels at an 800-pixel long
edge. It reports the fraction of points that could be located in the scan.
`chart_row_spacing_rms_800` measures how far the projected points deviate
from uniform spacing along each fitted line, allowing a different overall
scale and offset per line. This detects local stretching even on straight
rows. `chart_column_drift_rms_800` measures lateral scatter around the mean
horizontal position of each projected vertical line. It detects varying
indentation even when each row is straight and evenly spaced. All four
scores require at least 85% coverage across the page and use only lines
with at least 75% of their points matched.

`aspect_log_error` is the absolute natural logarithm of the rendered
width-to-height ratio divided by the reference ratio. A value of 0.01 is
roughly a 1% proportion error. The `final_to_render` comparison measures
this error for both output sizes on the same qualified grid. Older receipts
without `projected_hw` still contribute to the end-to-end comparison.

The full RGB gain map is kept in memory only when these artifacts are
requested. Skipping it saves 12 bytes per output pixel without changing
the final scan.

Illumination correction uses linear RGB before quantization. It follows paper
from the margins until brightness or color changes abruptly. Enclosed pictures,
including their gray details, are excluded from the white measurement. For soft
gradients the scanner also checks whether the color occurs along multiple page
edges. It interpolates light across pictures and carries a shadow through them
when exposed paper on opposite sides shows the same change. A shared exposure
limit keeps shaded paper neutral under warm light.

This assumes mostly neutral stock and visible margins. Edge-to-edge photos,
subtle printed gradients and sharp folds through a picture can still confuse
the estimate. Clipped highlights and obscured content cannot be reconstructed.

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

The illumination estimator checks color changes along paths from the page
margins. It excludes printed panels and their highlights from the paper
samples, retaining the exposed paper between pictures. When a shadow crosses
an illustration, the scanner estimates its direction from visible paper and
extends the profile across the picture if measurements at separated locations
agree. It interpolates the remaining variation on a coarse grid. A final
filter reduces color noise in linear RGB while preserving brightness edges.
The diagnostic gain map includes those adjustments.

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
