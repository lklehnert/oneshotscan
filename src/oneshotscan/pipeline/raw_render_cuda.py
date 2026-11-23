"""Optional CUDA renderer for the NumPy raw-sampling contract."""

from functools import lru_cache

import numpy as np

_SOURCE = r"""
struct Neighbors {
    size_t tl, tr, bl, br;
    double w_tl, w_tr, w_bl, w_br;

    __device__ Neighbors(double x, double y, int width, int height) {
        // The caller decides support; both samplers clamp before indexing.
        x = fmin(fmax(x, 0.0), width - 1.0);
        y = fmin(fmax(y, 0.0), height - 1.0);
        const int left = static_cast<int>(x), top = static_cast<int>(y);
        const int right = min(left + 1, width - 1);
        const int bottom = min(top + 1, height - 1);
        tl = static_cast<size_t>(top) * width + left;
        tr = static_cast<size_t>(top) * width + right;
        bl = static_cast<size_t>(bottom) * width + left;
        br = static_cast<size_t>(bottom) * width + right;

        const double a = x - left, b = y - top;
        w_tl = (1.0 - b) * (1.0 - a);
        w_tr = (1.0 - b) * a;
        w_bl = b * (1.0 - a);
        w_br = b * a;
    }

    template<typename T>
    __device__ double sample(const T* field, int stride, int channel) const {
        // Keep the four terms and the sum order identical to bilinear_samples.
        return w_tl * field[stride * tl + channel]
             + w_tr * field[stride * tr + channel]
             + w_bl * field[stride * bl + channel]
             + w_br * field[stride * br + channel];
    }
};

extern "C" __global__ void render_raw_tile(
    const float* photo, const double* grid, const double* u, const double* v,
    int source_width, int source_height, int grid_width, int grid_height,
    int width, int start, int count, float* rgb, unsigned char* valid
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }

    const Neighbors nodes(u[i % width], v[start + i / width], grid_width, grid_height);
    const double x = nodes.sample(grid, 2, 0);
    const double y = nodes.sample(grid, 2, 1);
    const bool supported = isfinite(x) && isfinite(y)
        && x >= -1e-5 && x <= source_width - 1.0 + 1e-5
        && y >= -1e-5 && y <= source_height - 1.0 + 1e-5;
    valid[i] = supported;

    if (!supported) {
        rgb[3 * i] = rgb[3 * i + 1] = rgb[3 * i + 2] = 1.0f;
        return;
    }

    const Neighbors pixels(x, y, source_width, source_height);
    for (int c = 0; c < 3; ++c) {
        rgb[3 * i + c] = static_cast<float>(pixels.sample(photo, 3, c));
    }
}
"""


@lru_cache(maxsize=1)
def _raw_kernel():
    try:
        import cupy as cp
    except ImportError as exc:
        raise RuntimeError(
            "CUDA rendering requires CuPy; install oneshotscan[render-cuda]."
        ) from exc

    # Do not contract multiplies/adds into FMA or use fast math: tiny changes
    # can affect rounding or flip photo-boundary validity near the threshold.
    kernel = cp.RawKernel(_SOURCE, "render_raw_tile", options=("--fmad=false",))
    return cp, kernel


def render_cuda_tiles(photo, xy, u, v, *, tile_rows):
    """Render from already validated input, with only a row tile on device."""
    cp, kernel = _raw_kernel()
    try:
        available = not cp.cuda.runtime.is_hip and cp.cuda.runtime.getDeviceCount() > 0
    except cp.cuda.runtime.CUDARuntimeError as exc:
        raise RuntimeError(
            "CUDA rendering requires a working NVIDIA CUDA driver"
        ) from exc

    if not available:
        raise RuntimeError(
            "CUDA rendering requested but no NVIDIA CUDA device is available"
        )

    height, width = len(v), len(u)
    rows = min(tile_rows, height)
    image = np.empty((height, width, 3), dtype=np.float32)
    valid = np.empty((height, width), dtype=bool)

    # This optional renderer can share the GPU with a Torch predictor. Do not
    # retain our upload/tile buffers in CuPy's device pool after a render.
    with cp.cuda.using_allocator(None):
        source = cp.asarray(photo, order="C")
        grid = cp.asarray(xy, dtype=cp.float64, order="C")
        u_device, v_device = cp.asarray(u), cp.asarray(v)
        rgb_tile = cp.empty((rows, width, 3), dtype=cp.float32)
        mask_tile = cp.empty((rows, width), dtype=cp.bool_)
        dimensions = tuple(
            np.int32(n) for n in (*photo.shape[:2][::-1], *xy.shape[:2][::-1], width)
        )

        for start in range(0, height, rows):
            stop = min(start + rows, height)
            count = (stop - start) * width
            kernel(
                ((count + 255) // 256,),
                (256,),
                (
                    source,
                    grid,
                    u_device,
                    v_device,
                    *dimensions,
                    np.int32(start),
                    np.int32(count),
                    rgb_tile,
                    mask_tile,
                ),
            )
            rgb_tile[: stop - start].get(out=image[start:stop])
            mask_tile[: stop - start].get(out=valid[start:stop])

    return image, valid
