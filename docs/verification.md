# Migration verification

The reference is the `classical` arm of `scripts.scan_raw_v4_pipeline` at
[`63eddb9`](https://github.com/lehlud/oneshotscan/tree/63eddb911cfe053a82df55ff5ac8a96c414e62c9).
This checks fidelity to the selected pipeline, not accuracy against independently
measured paper reflectance.

Both versions were run from the same unmodified input photographs, on CPU,
with a 760 px long edge. The reference used PyTorch 2.7.1, OpenCV 4.10 and
SciPy 1.14.1; the Rust build used ONNX Runtime 1.23.2 and OpenCV 4.13.

| Input | Analysis rotation | Pose rescue | Maximum grid displacement (source px) | Raw MAE (8-bit levels) | Corrected MAE (8-bit levels) |
| --- | ---: | --- | ---: | ---: | ---: |
| UVDoc `00002` (reported blue/purple cast) | 0° | No | 0.000431 | 0.000270 | 0.000464 |
| WarpDoc `fold/0001` | 0° | No | 0.001062 | 0.000713 | 0.000972 |
| WarpDoc `rotate/0000` | 0° | Yes | 0.000421 | 0.000390 | 0.000480 |
| WarpDoc `rotate/0000` | 90° | Yes | 0.000442 | 0.000351 | 0.000468 |

Dimensions, pose-rescue decisions, photo validity and projected paper support
matched in all four runs. On `00002`, every RGB channel of every corrected pixel
was within one 8-bit level of the Python reference. Over all four runs the
worst corrected-channel discrepancy was three levels. Effective transmission
had a mean absolute difference below `3e-6` in each case. Outside the projected
support, transmission was exactly one and the two Rust PNGs matched there.

## Reproduce an image comparison

Use a separate worktree for the archived Python setup (see its README for the
dependencies and geometry checkpoints). With the same `$photo`, `$rotation`, and
long edge in each worktree, run:

```sh
# Archived worktree, with its Python environment active
PYTHONPATH=src:. python -m scripts.scan_raw_v4_pipeline \
  --light classical --image "$photo" --rotate "$rotation" \
  --long-edge 760 --output "$python_result"

# Current worktree, with the Rust binary and converted geometry assets
target/release/oneshotscan \
  --image "$photo" --rotate "$rotation" --long-edge 760 \
  --ort-library "$ort_library" --output "$rust_result"
```

Compare decoded `scan.png`, `corrected.png`, and `valid.png`, not their file
hashes (PNG encoders can differ). Compare `np.load(python_map)["xy"]` from
`backward-map.npz` with `np.load(rust_map)` from `backward-map.npy`.
