# A practical geometry-only scanner

> **Archived v1 baseline.** The current CLI defaults to four-view `balanced`;
> use `--quality fast` to reproduce this page's single-view measurements.
> [Current v2 guide, comparisons and gallery](raw-scanner-v2.md).

## What changed and why

The earlier default `PhotoScanner` chains boundary, aspect, ROI, coordinate-grid,
lighting and correction models. A fresh checkout does not contain those trained
assets. The numerous recorded trials also show that a complicated architecture,
excellent training fit, or an exact source-pixel replay does not establish good
test-time geometry.

The new default separates two tasks with very different requirements:

1. **Use a page-filling input.** Full-frame analysis is the default. Optionally,
   `--crop auto` uses a classical contrast contour to propose an axis-aligned
   analysis crop with 5% context. This experimental step is not a
   four-corner rectification. If no complete high-contrast contour is found,
   analysis uses the full photo. False detections are possible; manual framing
   is more reliable. `--crop none` (default) disables this step.
2. **Predict the non-planar map.** The published UVDoc network receives only RGB
   resized to 488 × 712. Its 45 × 31 output grid gives source coordinates for
   the flat page. No new model is trained and no generative image model is used.
3. **Compose coordinates, not images.** Analysis crop and optional quarter-turn
   are inverted in the coordinates. All output locations refer to the original,
   EXIF-oriented photograph.
4. **Sample the original texture once.** Endpoint-aligned bilinear grid
   interpolation followed by bilinear RGB sampling, in row tiles. The low-res
   network input is never the output texture. There is no intermediate
   perspective-warped image, gain map, thresholding, denoising or OCR rendering.

The architecture was already vendored in this repository. The contribution here
is a usable, tested inference path and its framing/sampling/evaluation, **not an
original network or a newly trained SOTA model**. The original MIT license and
copyright remain in `src/oneshotscan/_vendor/LICENSE-UVDoc.txt`.

## Run it

From the repository root, using Python 3.12 for the reproduced dependency stack:

```sh
python -m venv .venv-raw
. .venv-raw/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . -c requirements-raw.txt
python scripts/download_raw_model.py
oneshotscan scan --image photo.jpg --output my-scan --device cpu --quality fast
```

`my-scan` must not already exist. The model download is 32,158,393 bytes and is
pinned to upstream commit `4c9b82b537057aff2526e6dd118a847cdd072e82` and SHA256
`7e90861b8a516eb4bc51f84bd889cb77275743d2d1d3ca8091951ec9f2b7da23`.
An existing different file is not overwritten; inference verifies the hash again
and loads tensor weights with `weights_only=True`. No network is used by `scan`.

Options:

| Option | Meaning |
|---|---|
| `--checkpoint PATH` | Local verified UVDoc checkpoint |
| `--device cpu/cuda/auto` | Explicit CUDA fails when unavailable; auto may choose CPU |
| `--threads 2` | CPU thread count, independent of output size |
| `--long-edge 2400` | Output long edge, up to 8192; does not increase network resolution |
| `--crop none/auto` | Full frame (default), or experimental contrast-based framing |
| `--rotate 0/90/180/270` | CCW analysis rotation; output follows that orientation |
| `--aspect-ratio W/H` | Optional known output ratio; otherwise median projected grid arcs |
| `--backend research` | Archived multi-model chain, still requiring its own assets |

The output is 8-bit RGB PNG, not a camera RAW/DNG export. “Raw texture” means
original captured appearance, including color, shading, print, stains and noise,
subject to necessary geometric interpolation and PNG quantization.

## Evidence and honest interpretation

The full numerical reports and arrays are under
[`data/raw-scanner-v1/`](data/raw-scanner-v1/); the
[gallery](examples/raw-scanner-v1/gallery.md) retains the same fixed examples.

### Full 50-image UVDoc benchmark

All 50 samples are evaluated, without training, image-based case selection, or
providing annotations/cameras/page dimensions to inference. The reference is the
official 45 × 31 subsampling of measured grid nodes in source-photo pixels.
The scorer allows material-chart quarter turns, **not** arbitrary registration;
it does not measure reading orientation. Rejected maps and out-of-photo UVDoc
nodes receive an image-diagonal penalty, not exclusion.

For full-frame inference (`--crop none`), pooled mapping errors are:

| Geometry | Median | p95 |
|---|---:|---:|
| Four-corner homography, same predicted corners | 13.548 px | 45.925 px |
| Four-corner homography, ground-truth corners (oracle) | 13.661 px | 46.079 px |
| Published UVDoc non-planar map, raw sampling | **5.266 px** | **13.512 px** |

All 50 returned maps; 49/50 improve the per-image median versus the same-corner
homography. This demonstrates that the nonlinear map does more than straighten
the outer rectangle. The oracle baseline is annotation-assisted and cannot be
deployed. These errors are **not** below the historical 1 px / 2 px research goal.

UVDoc benchmark textures/backgrounds are composited onto real measured paper
geometries; this is not a collection of 50 uncontrolled phone photos. The
published weights were trained on Doc3D and UVDoc, and this benchmark was already
used in the original paper. Treat this as a reproduction/check of a published
baseline, not fresh independent research or proof of universal generalization.
The experimental auto-crop variant is separately retained in `auto/report.json`:
**9.866 px median / 402.922 px p95**, despite accepting all 50 maps. That severe
tail exposes wrong contour selections. Auto-cropping is therefore **not the
default**, and grid validity is not an accuracy certificate. This ablation was
not hidden or used for further benchmark-specific threshold fitting.

### The three old native gallery examples

The raw native annotations must first be rotated and affine-transformed using
the recorded composition receipts. Comparing original annotations directly to
composed gallery pixels produces meaningless errors. The comparison script
does that transformation **only in the scorer**, verifies the exact input PNG
hashes, and rescores the old saved C4 grid and the new grids on the same 89 × 61
measured nodes. This is a three-case development diagnostic, not a rerun of the
old 126-capture protocol.

| Case | Old saved C4 median / p95 | New auto-crop median / p95 |
|---|---:|---:|
| Curled `08_00010_1` | 23.631 / 58.944 px | **8.779 / 15.032 px** |
| Deep fold `08_00018_1` | **8.254 / 19.573 px** | 12.814 / 34.196 px |
| Landscape `10_00041_1` | 11.166 / 18.624 px | **9.750 / 16.985 px** |

**The deep fold regresses.** The new method is not uniformly superior to the
old C4 model. Without the analysis crop it also fails badly on these small-page,
large-background compositions (medians 141–242 px). The framing step is essential
here, and its failure case is preserved rather than hidden. Published weights
may have trained on these development geometries. Scans and exact grids for both
new framing variants, old scans and numerical errors are linked in the gallery.

### Texture, execution and tests

The selected saved examples have zero float replay difference from their saved
grids, and exact replay of the validity masks. Additionally, 14 independent
weights-free replays load the persisted NPZ, verify the decoded source hash, and
reproduce the stored PNG pixels and masks exactly. This is a texture-provenance
property, **not a geometry-accuracy metric**. Numerical tests independently check
identity on random RGB, fractional bilinear taps, missing-photo support, cell
fold rejection, endpoint agreement with the published PyTorch interpolation,
crop/rotation composition, serialization and verified download behavior.
The final targeted regression run passes **82 tests** (26.27 seconds); it is not
a claim that all historical training/export/mobile tests were run.

Measurements in this change were made on **CPU**, with two threads in the CIP
MicroVM; the full-frame 1200-pixel benchmark takes about 1.2 seconds per scan
(excluding disk encoding/loading the model). A RTX 2080 was visible to
`nvidia-smi`, but CUDA setup encountered VM startup/install failures. No CUDA
speed, CUDA numerical equivalence, or mobile latency is claimed. CPU inference
is already adequate for this bounded experiment; no training cluster is needed.

## Limits that matter

- A single image does not uniquely determine a blank sheet's metric surface or
  hidden texture. The learned prior can be wrong. Severe creases, overlapping
  folds, occlusions and cropped-off page edges are not solved.
- The grid is coarse. Fine wrinkles and rolling-shutter/lens distortions can
  remain; output upscaling does not create source detail. Bilinear sampling can
  alias under strong minification; there is no super-resolution claim.
- Contrast-based framing can choose the wrong object, miss dark/colored paper,
  or fail on white-on-white backgrounds and shadows. Use a closer photo/manual
  crop and `--crop none` when this happens. Local positive cell Jacobians reject
  folds/mirrors but do not certify correct boundaries or absence of all global
  geometric errors.
- Unknown aspect ratio remains ambiguous. The default projected-arc estimate
  may retain foreshortening bias; it does not silently assume A4. Supply a known
  ratio if physical proportions are required.
- `valid.png` means coordinates lie inside the captured photo, **not** that they
  are on paper or visible through an occluder. Unsupported pixels are marked
  invalid and white; no border smearing or inpainting fills them.
- Illumination/shadows stay in the scan by design. “Flat scan geometry” is not
  automatically “uniform albedo under scanner lighting.”

## Reproduce the checks

```sh
python -m pip install '.[test,mat]' -c requirements-raw.txt
python -m pytest -q tests/test_raw_scan.py tests/test_raw_model_download.py \
  tests/test_rgb_grid_reference.py tests/test_pipeline_cli.py \
  tests/test_render_resample.py tests/test_rgb_rectification.py \
  tests/test_tiled_rgb_rectification.py
# Bounded explicit range download: ~73 MB of images, grids and metadata, not the archive.
python scripts/evaluate_raw_scan.py --fetch --crop none --output artifacts/recheck-full
python scripts/evaluate_raw_scan.py --crop auto --output artifacts/recheck-auto
python scripts/compare_raw_gallery.py --fetch --output artifacts/recheck-gallery
```

For a weights-free pixel replay:

```python
import numpy as np
from oneshotscan.data.io import read_rgb, write_rgb
from oneshotscan.pipeline.raw_scan import render_raw

photo = read_rgb('photo.jpg')  # same EXIF-oriented source as the original scan
with np.load('my-scan/backward-map.npz', allow_pickle=False) as saved:
    image, valid = render_raw(photo, saved['xy'], tuple(saved['output_hw']))
write_rgb('replayed.png', image)
```
