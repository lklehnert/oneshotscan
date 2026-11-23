# Optional CUDA rendering for raw scans

This accelerates the final sampling step, not the geometry prediction. The
same backward map samples the same unchanged, EXIF-oriented original RGB.
`valid.png` still means support within the source photo, not paper segmentation
or visibility. Out-of-photo samples remain white with a false mask value.

## Run it

In a new Python 3.12 environment on a supported NVIDIA machine, install the
optional renderer in addition to your usual PyTorch build and model weights:

```sh
python -m pip install -e '.[scan,render-cuda]'
oneshotscan scan --image photo.jpg --output scan-cuda --render-device cuda
```

If choosing your own CPU or CUDA PyTorch wheel as in the
[v2 instructions](raw-scanner-v2.md), install `.[render-cuda]` after PyTorch.
CuPy 14 requires NumPy 2, so do **not** constrain this environment with
`requirements-raw.txt`, which pins NumPy 1 for historical replays. The renderer
uses CUDA 12 runtime/NVRTC wheels and an NVIDIA driver; it does not require a
system CUDA compiler. Rendering alone does not require PyTorch.

`--device` chooses geometry inference; `--render-device` independently chooses
the renderer. It is also available in `python -m scripts.scan_raw_localized`.
Missing CUDA dependencies or device errors are reported rather than falling
back silently. Ordinary scans still render on CPU unless explicitly requested.

The CUDA kernel evaluates each output position using the same grid alignment,
photo-bounds tolerance, double-precision intermediates and four-term bilinear
sum order as NumPy. It disables fused multiply-add to keep rounding comparable.
The photo and grid are uploaded once; only a row tile of output is resident on
the device at a time. RGB pixels are sampled once, without an intermediate
image or any learned or generated texture.

## Benchmark and parity checks

The measurements are wall time of `render_raw` on the same CIP VM for both
devices. They include input checks and CPU/GPU transfers, but exclude photo
decoding, model inference, PNG encoding and output comparison. Five repeated
calls per device were timed per case, with alternating order. A fresh process
and empty kernel caches took 4.15 seconds for the first synthetic CUDA render;
the table reports warm medians. Small scans or one-off runs may not benefit.

| Synthetic 4,080,000-pixel output, 12 MP source | CPU | RTX 2080 | Speedup |
|---|---:|---:|---:|
| Endpoint grid | 1,266 ms | 138 ms | 9.20× |
| OpenCV half-pixel grid | 1,355 ms | 139 ms | 9.78× |

Across the five original WarpDoc photos used in the v4 gallery, all **14 valid
saved maps** (Balanced, Framed and Localized) rendered **3.41–14.00×** faster
(median across maps: **3.91×**). For example, Localized `rotate-0000` took
350 ms on CPU and 29 ms on GPU. Balanced `rotate-0001` was already rejected by
the geometry guard and was not rendered.

The benchmark compares **float32 bits** and the complete boolean mask for every
run; all matched. For WarpDoc it also verifies the archived decoded-source
SHA-256 and compares the quantized pixels and masks against the saved v4 scans.
This is a rendering replay on frozen maps, not a new geometry evaluation.

The [synthetic](data/raw-render-cuda/synthetic.json) and
[WarpDoc](data/raw-render-cuda/warpdoc.json) reports contain individual runtimes
and the WarpDoc source and map identities. Both ran on the `cip4c1` VM with an
RTX 2080 (driver 615.71.10), CUDA runtime 12.9, CuPy 14.2 and NumPy 2.2.6.

To reproduce without downloading model weights:

```sh
python -m pip install -e '.[render-cuda,test]'
ONESHOTSCAN_REQUIRE_CUDA=1 python -m pytest -q tests/test_raw_render_cuda.py
python -m scripts.benchmark_raw_render_cuda

# Optional: the same public original-photo subset used in the v4 replays.
python scripts/fetch_warpdoc_check.py --directory data/warpdoc-check-v2
python -m scripts.benchmark_raw_render_cuda --warpdoc-directory data/warpdoc-check-v2
```
