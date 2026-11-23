# Raw scanner v2: measured improvements, not a generative scanner

This continues the [v1 baseline](raw-scanner.md). The network weights are not
fine-tuned here. Improvements are in coordinate inference, learned page framing
and an optional RGB-supported geometric correction. Two other published
architectures were also implemented and actually tested on a CIP RTX 2080.

**The final scan still samples the unchanged, EXIF-oriented original RGB once.**
No generated text, restored RGB, whitening, illumination normalization, denoising
or recovery of invisible texture enters the output. “Raw” is captured appearance
with necessary geometric interpolation and 8-bit PNG quantization, not DNG.

[Input-first gallery, including failures](examples/raw-scanner-v2/gallery.md) ·
[Numerical archive](data/raw-scanner-v2/index.json) ·
[Staged experimental protocol](raw-scanner-v2-protocol.md)

## Use the improved path

Keep the v1 installation instructions and verified 32 MB UVDoc weights. The CLI
now defaults to `--quality balanced`; the Python `RawScanner` constructor keeps
`quality="fast"` for compatibility with v1 evaluation scripts.

```sh
# Ordinary page-filling image: four-view coordinate consensus, no extra weights.
oneshotscan scan --image photo.jpg --output scan-balanced --device cpu

# Paper with a substantial background: add learned page framing.
# Explicit download only; 712,981,585 bytes, not needed for balanced/fast.
python scripts/download_docres_models.py --only mask
oneshotscan scan --image photo.jpg --output scan-framed \
  --quality framed --device cuda

# Optional experimental residual correction; can improve OR regress a case.
oneshotscan scan --image photo.jpg --output scan-boundary \
  --quality balanced --refine-boundary --device cpu

# Exact algorithmic v1 escape hatch (minor CPU/CUDA floating-point differences).
oneshotscan scan --image photo.jpg --output scan-v1 --quality fast --device cpu
```

Output directories must be fresh. `scan.png`, `valid.png`, `backward-map.npz`
and `diagnostics.json` are saved together. All old `--long-edge`, `--rotate`
and known-ratio options still apply. Use a numeric ratio, e.g. `0.70710678`,
**only if the desired portrait A-series ratio is actually known**. Otherwise
the projected-arc aspect estimate is foreshortening-biased, not physical metrology.
Reading orientation is not guaranteed by the C4 geometry score or by OCR.

For final RGB sampling (as distinct from `--device` for inference), see the
[opt-in CUDA renderer and benchmark](raw-render-cuda.md). The CPU remains the
reference and default renderer.

`framed` deliberately remains an explicit option: its learned mask can be wrong
and it worsens the UVDoc p95 compared with full-frame consensus. It does not
silently choose the best scored result per photo. Do not combine it with the
old, unreliable contrast-based `--crop auto`; the API rejects that combination.
`--mask-checkpoint PATH` selects an already downloaded, hash-verified mask file.

For CUDA, install a compatible CUDA PyTorch build, not the CPU-only wheel:

```sh
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -e . -c requirements-raw.txt
```

The actually used GPU was `fau-cip/cip4b0`, RTX 2080, 8 GiB, with PyTorch
2.7.1+cu118. Real CUDA tensor computation and complete model inference succeeded;
a pool's GPU label alone is not sufficient. Explicit `--device cuda` errors if
CUDA is unavailable, never silently using CPU. CPU is supported, but the heavy
foreground model can be slow. Same-input CPU/CUDA CLI checks gave:

| Case / method | CPU seconds | CUDA seconds |
|---|---:|---:|
| UVDoc 00001 / balanced | 3.902 (2 threads) | 0.748 |
| UVDoc 00001 / balanced + boundary | 4.381 (2 threads) | 1.177 |
| Native deep fold / framed | 89.208 (1 thread) | 0.710 |

These are single-case scan timings, **not** throughput benchmarks; they exclude
initialization, input decoding and encoding. CPU/CUDA coordinate differences
were below 0.001 source pixels on these three checks, not bit-identical.

## What the inference changes do

1. **Balanced:** predict identity, horizontal, vertical and both-axis reflections.
   Undo each image transform in source coordinates, resolve material-chart C4
   ambiguity against the original **predicted** anchor, then average coordinates.
   No annotation or flat reference selects a view. If the mean folds, retain its
   already valid single-view anchor; an invalid anchor is still rejected.
2. **Framed:** predict a foreground mask with the published DocRes/MBD DeepLab
   path, take its axis-aligned extent plus fixed 5% context, and run the same
   four UVDoc views on that analysis crop. Undo its offset in coordinates.
   No perspective prewarp or mask is applied to the final RGB. A bad cropped
   anchor may retry full-frame analysis, with the same validity checks.
3. **Optional boundary correction:** search narrowly around predicted edges for
   persistent bright-paper/darker-background transitions. Require coherent runs
   on multiple sides; extend accepted normal displacements with a regularized
   membrane/biharmonic solve. Reject unsafe movement, lost source support or
   bad local Jacobians; otherwise keep the original map exactly when evidence
   is insufficient. This cannot reliably fix invisible, dark or cropped edges.

The refiner has one frozen configuration, no annotation-driven threshold sweep.
Its search is 1.2% of the photo's short side, clipped to 4–24 source pixels. It
is residual correction, not a new page detector. On v1 grids it changed 31/50
maps: 26 image medians improved, 5 regressed, 19 remained unchanged. On the framed
native gallery it regresses two of three medians; it is therefore not default.

`valid.png` means **inside the source photograph**, not paper segmentation,
geometry confidence or recovered occlusions. Positive cell Jacobians certify
local orientation, not correct localization, global non-overlap or accuracy.
Agreement between predictions is stability, not a calibrated accuracy score.

## Measured geometry: all 50 previously used UVDoc captures

All rows use the same 45×31 measured nodes in native source-photo pixels, best
C4 scorer gauge only. Rejected/out-of-photo nodes get source-diagonal penalties;
no failed capture is dropped. These are **development/regression data**, with
composited appearance on real paper geometry. Published weights may overlap
the geometries. This is not a fresh holdout or the historical126-image metric.

| Fixed method | Median px | p95 px | Rejected captures |
|---|---:|---:|---:|
| v1 single full-frame UVDoc | 5.266 | 13.512 | 0 |
| **Balanced: four views** | **4.688** | **13.153** | **0** |
| Balanced + optional boundary correction | **4.338** | **13.133** | 0 |
| Framed: learned mask crop + four views | 4.770 | 15.215 | 0 |
| Learned mask crop, single view | 5.321 | 15.618 | 0 |
| All 8 D4 views, mean | 6.055 | 17.270 | 0 |
| All 8 D4 views, median | 5.778 | 16.501 | 0 |
| Second UVDoc residual pass, half strength | 23.127 | 56.321 | 0 |
| Second UVDoc residual pass, full strength | 42.912 | 107.432 | 0 |
| DocRes geometry-only adapter | 19.595 | 1556.962 | 8 |
| DocScanner-L dense research adapter | 1528.788 | 1654.435 | 47 |
| DocScanner-L fixed 45×31 research projection | 7.796 | 25.295 | 0 |

Four views improve 32/50 capture medians versus v1. The optional combined
correction reduces the pooled median by about 17.6%, **not** to subpixel accuracy.
Additional views and repeated passes clearly do not monotonically improve it.

Two proposed automatic framing gates were also tested before confirmation:
an 80%-retained-axis gate, and a 0.75 predicted-sheet/mask bounding-box IoU gate.
Both reproduce unconditional framing's UVDoc aggregate and fail to protect its
tail. Their full reports remain in the archive; neither was promoted as an
automatic selector. No threshold was optimized on confirmation scores.

## The three old difficult native compositions

These are the exact old development inputs, **not untouched new phone photos**.
The same 89×61 measured nodes undergo the recorded rotation/affine composition
before scoring. Comparing raw MATLAB coordinates directly to these PNGs is wrong.
The table reports each capture's median source-pixel error, not a pooled new test.

| Capture | Old C4 | v1 full frame | v1 experimental auto crop | v2 framed | Framed + boundary |
|---|---:|---:|---:|---:|---:|
| `08_00010_1` curled | 23.631 | 241.858 | 8.779 | **8.759** | 9.044 |
| `08_00018_1` deep fold | 8.254 | 140.985 | 12.814 | **7.906** | **7.641** |
| `10_00041_1` landscape | 11.166 | 178.169 | 9.750 | **7.502** | 7.952 |

Thus the dramatic improvement over v1 **full-frame** must not be confused with
an equally dramatic gain over v1's already useful manual experimental-auto
choice. The latter was already comparable on the curled case. Deep fold and
landscape improve meaningfully; optional boundary refinement is not uniformly
better. Framed p95 values are 15.014 /19.075 /12.123 pixels respectively.

## Natural camera photos: a separate sparse proxy, not dense ground truth

The official WarpDoc ZIP was accessed with bounded HTTPS ranges, selecting
exactly 24 members: photo/reference pairs 0000/0001 in each of six categories.
The charged transfer was 68,997,600 bytes; receipts contain member CRC/size/hash.
0000 was development, 0001 separate confirmation. All maps and final algorithm
choices were frozen before opening confirmation scores. No subsequent model,
threshold or refiner adjustment uses those scores.

Common mutual-ratio SIFT correspondences are computed **once from original
photo/reference**, never redetected per method. An affine gauge is fitted on
half, all other matches are scored; unsupported/rejected points get a full
reference-diagonal penalty. False/repeated-text matches remain. Each split has
only **3/6 captures with at least 12 common matches**, and pooled numbers are
dominated by feature-rich captures. Empty/insufficient cases remain recorded.
Macro summaries and per-capture coverage are retained too. This is not PSNR,
measured dense geometry, document-independent generalization or an official
published-benchmark ranking. Source documents/model training may overlap.
**Zero common matches contribute no errors**, so the pooled proxy cannot see
the rejected v1/balanced `rotate-0001` capture. Confirmation's macro mean of the
four nonempty capture medians is 0.2521 for balanced and 0.2515 for framed: one
capture has too few calibration matches for an affine fit and receives unit
penalties for every method. This is another reason not to read the pooled
numbers below as an all-capture success rate.

| Fixed method | Dev median / p95 (reference diagonals) | Confirmation median / p95 |
|---|---:|---:|
| v1 | 0.006230 /0.083179 | 0.003880 /0.011523 |
| Balanced | 0.005866 /0.016165 | 0.003178 /0.012959 |
| **Framed** | **0.005721 /0.013420** | **0.002213 /0.007922** |
| Framed + optional boundary | 0.005723 /0.013331 | 0.002204 /0.007922 |
| DocRes | 0.007600 /1.000000 | 0.003932 /0.017688 |
| DocScanner fixed lattice (NC research) | 0.007833 /1.000000 | 0.006383 /1.000000 |

Balanced's confirmation p95 **regresses** versus v1; the default is not a
universal best method. Framed improves both pooled splits, but limited common
match coverage does not establish correct rectification on all 12 photos.
The gallery includes all 12, including the rejected rotated v1/balanced case.

## Alternatives, provenance and licenses

* **DocRes:** official source `ZZZHANG-jx/DocRes` at
  `d3e3a18c7c7ad10e4615ca2eb6a10f83128d8560`. Geometry and MBD weights are pinned
  by size/SHA256 in `scripts/download_docres_models.py`; inference verifies again,
  loads tensor-only checkpoints strictly, and never downloads assets. Geometry
  consumes the official BGR/mask/coordinate prompt and15 coordinate blurs, not
  the restoration RGB channel. Its cell-centered map uses the OpenCV half-pixel
  resize convention, explicitly saved as `grid_alignment="opencv"`; UVDoc uses
  endpoint nodes. Their conventions must not be silently interchanged.
* DocRes, Restormer and DeepLab attribution/full MIT notices are retained in
  `src/oneshotscan/_vendor/docres/`. UVDoc retains its separate original notice.
  The large foreground model is loaded through verified memory-mapped tensors
  into a meta-initialized architecture, avoiding a second random parameter copy.
* **DocScanner-L:** official source `fh2019ustc/DocScanner` at
  `54f6063a61a52e4ce4012832e943d1871a9c3c66`. Its license is **non-commercial and
  share-alike**, not MIT despite mirror tags. It is isolated under
  [`research/docscanner/`](../research/docscanner/README.md), excluded from the
  installed package/default CLI. The adapter uses12 recurrent iterations and
  discards no bad cases. Dense local-fold rejection is stricter than upstream's
  renderer; the fixed-lattice control diagnoses this representation issue.
  The omitted final native-output3×3 coordinate blur and all adaptations are
  disclosed there. These are adapted comparisons, not official paper scores.

The two architectures did not justify replacing UVDoc here. The useful change
was a better inference/framing strategy plus modest guarded residual geometry,
not declaring a newer restoration model superior or synthesizing sharper text.

## Reproduce, replay, and inspect failures

Use the pinned Python3.12 dependencies in `requirements-raw.txt`. DocRes alone
also needs `python -m pip install -e '.[docres]' -c requirements-raw.txt` and its
geometry weights (`--only geometry`); the framed scanner needs no einops.
Evaluation additionally uses h5py (`python -m pip install -e '.[mat]' -c
requirements-raw.txt`). Start from the repository root:

```sh
# Data acquisition is explicit; no inference command fetches anything.
PYTHONPATH=src python scripts/evaluate_raw_scan.py --help
PYTHONPATH=src python scripts/fetch_warpdoc_check.py --help

# Save every prediction before scoring any UVDoc reference; choose NEW outputs.
PYTHONPATH=src python scripts/compare_raw_models.py --dataset uvdoc \
  --data data/raw-scan-benchmark --methods balanced framed --device cuda \
  --output artifacts/my-uvdoc-reproduction

PYTHONPATH=src python scripts/compare_raw_models.py --dataset warpdoc \
  --data data/warpdoc-check-v2 --methods balanced framed --device cuda \
  --output artifacts/my-warpdoc-reproduction
PYTHONPATH=src python scripts/score_warpdoc_check.py \
  --predictions artifacts/my-warpdoc-reproduction --split development \
  --output artifacts/my-warpdoc-development
PYTHONPATH=src python scripts/score_warpdoc_check.py \
  --predictions artifacts/my-warpdoc-reproduction --split confirmation \
  --output artifacts/my-warpdoc-confirmation

# Frozen-map residual experiment; references open only AFTER all new maps save.
PYTHONPATH=src python scripts/refine_frozen_raw_maps.py \
  --predictions artifacts/my-uvdoc-reproduction --method balanced \
  --references data/raw-scan-benchmark --output artifacts/my-boundary-reproduction

# No weights or network needed: original photograph + saved coordinates suffice.
PYTHONPATH=src python scripts/verify_raw_replay.py \
  --source photo.jpg --scan scan-framed
```

The archived v2 numerical runs retain all errors/maps/rejections, staged mask/
architecture/augmentation ablations, common sparse matches, source hashes and
download receipts. `scripts/export_raw_v2_evidence.py` packages completed runs
without inference and verifies every displayed successful PNG/mask against its
original source. Thumbnails are not substitutes for the original replay inputs.
The immutable v1 archive remains available for comparison.

### Final verification

The [targeted regression suite](data/raw-scanner-v2/tests.log) passed **148 tests**
in50.07 seconds; this is not a claim that every historical training test ran.
The [manifest](data/raw-scanner-v2/manifest.json) covers **2,249 evidence files**.
The exporter verified **92 exact source-RGB/PNG/support-mask replays**:86 displayed
successful results and6 CPU/CUDA CLI smokes. Current CUDA CLI maps equal their
frozen comparison maps exactly on all three smoke cases; their small CPU/CUDA
differences are [recorded separately](data/raw-scanner-v2/cpu-cuda-comparison.json).

`python scripts/audit_raw_v2_evidence.py` checks those hashes, the unchanged v1
manifest, pooled dense/proxy statistics recomputed from saved error arrays,
method-independent common matches/calibration splits, and local gallery links.
It requires no model weights, inference or network. The built wheel was also
checked for all four vendor notices, exact current README metadata, no weights
and no non-commercial DocScanner code. PNG replay is a numerical integrity test,
**not** a claim of human visual approval or proof of correct geometry.

The remaining limiting issues are genuine: unfamiliar backgrounds, ambiguous
boundaries, severe folds/occlusion, reading orientation and unknown physical
aspect. Neither a valid map nor attractive examples prove these solved. A next
training iteration needs a genuinely independent real-capture geometry protocol,
not more fitting of these already consumed public/development cases.
