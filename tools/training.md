# Train the scanner models

Run these commands from the repository root with the [Linux build tools](README.md#build-the-scanner).

```sh
make train
```

This creates `.build/venv/`, downloads the pretrained weights and generates
pages locally. Training updates the last convolution in each model. Once the
environment and `.build/training-data/` cache are in place, training can run
offline.

| File in `.build/models/` | Contents |
| --- | --- |
| `mbd.onnx` | Mask that separates paper from the background |
| `uvdoc.onnx` | Grid that maps the flat page back to the photo |
| `training.json` | Generator settings, split IDs, optimization steps, validation and test scores, model hashes |

## Adjust a training run

```sh
make train TRAIN_SAMPLES=128 TRAIN_EPOCHS=2 TRAIN_HELD_OUT=24
```

| Make variable | Default | Meaning |
| --- | --- | --- |
| `TRAIN_SAMPLES` | `64` | Training pages |
| `TRAIN_EPOCHS` | `1` | Passes over those pages |
| `TRAIN_HELD_OUT` | `12` | Pages in each of the validation and test sets |
| `TRAIN_SEED` | `202311` | Seed for page generation and training |
| `TRAIN_SYNTHETIC_CONFIG` | Built-in defaults | Path to a [generator profile](#change-the-generated-pages) |
| `TRAIN_DEVICE` | `auto` | Training device (`cpu` or `cuda`) |

Use the same settings on a subsequent `make` to embed those models.
Changing the settings triggers training again.

The default environment installs CPU PyTorch. For CUDA, install CUDA-enabled
PyTorch 2.7.1 and the packages in [training-requirements.txt](training-requirements.txt)
in a separate environment, then run the following.

```sh
make train TRAIN_PYTHON=/path/to/python TRAIN_DEVICE=cuda
```

## Generate a dataset

Training generates its own pages. Export a dataset if you want to inspect
the images and labels or train a different model. Use a new output directory.

```sh
. .build/venv/bin/activate
python tools/synthetic_documents.py --output /tmp/document-data \
  --train 128 --validation 24 --test 24 --jobs 3
python tools/test_synthetic_documents.py
```

The generator needs Python, NumPy and OpenCV. To reproduce a page, use
the same library versions, seed, split, index and configuration. See
`manifest.json` for the settings and sample IDs. The `train/`, `validation/`
and `test/` directories contain one folder per page.

| File | Contents |
| --- | --- |
| `photo.png` | Simulated camera image, including any JPEG loss |
| `reference.png` | Flat page before lighting and camera effects |
| `paper.png` | Binary mask of the target sheet only |
| `backward.npy` | 89 × 61 × 2 grid of photo coordinates `[x, y]` at evenly spaced points on the flat page, including its edges |
| `folds.json` | Crease polylines in photo pixels (`xy`) and normalized page coordinates (`uv`) |
| `forward.npy` | With `--forward-map`, an H × W × 2 array of page coordinates `[u, v]` at each photo pixel. Pixels outside the sheet contain NaNs. |

### Change the generated pages

Save this example as `profile.json`. It gives more weight to mixed folds
and raises the minimum fold strength.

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

Pass `--config profile.json` to the generator or run
`make train TRAIN_SYNTHETIC_CONFIG=profile.json`. Omitted keys keep their
defaults. Repeating an entry increases its weight. `clutter` is the
probability of adding each background object.

The generator keeps the whole sheet in frame. A fold never hides another
part of the sheet. Camera settings vary the perspective, lens distortion,
shadows, exposure, blur, noise and JPEG quality.

For flat panels joined by parallel creases, add `rigid-accordion`
(horizontal) or `rigid-oblique-accordion` (angled) to `folds`. These
preserve panel dimensions and record focal length and projection center.

## Rebuild the auxiliary models

The following three files ship in [src/assets](../src/assets). Normal
builds use them as checked in. Run these commands in the activated training
environment. The font paths are examples. Font order and library versions
affect the generated images and model weights.

### Foreground mask

```sh
python tools/train-foreground-mask.py /tmp/foreground-mask.onnx
```

This model proposes a tighter crop when the first outline follows the
background. Training used 3,072 pages (seed 93723811, epoch 7), then 1,536
pages with more background objects and sheets (seed 6789237, epoch 4).

When testing an external model pair with `--models DIR`, add
`--foreground-mask src/assets/foreground-mask.onnx` to enable the second crop.
Check `alternate_crop_selected` in [pipeline.json](diagnostics.md#page-edges).

### Print directions

```bash
python -m pip install Pillow==13.0.0
python tools/train-print-directions.py /tmp/print-tangent.onnx \
  --fonts '/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf' \
          /usr/share/fonts/abattis-cantarell-vf-fonts/Cantarell-VF.otf \
          '/usr/share/fonts/google-noto-vf/NotoSans-Italic[wght].ttf'
```

Supply Noto Sans, Cantarell and Noto Sans Italic in that order. The script
trains on 300,000 distorted patches, then selects the lowest loss on 256
patches from separate page textures. The model combines mirrored predictions
to estimate row slope and confidence every eight pixels.

### Print baselines

Use the same Pillow installation. The bundled run used Liberation Sans and
Serif (regular, bold italic and italic), then DejaVu Sans and Serif.

```bash
python tools/train-print-baselines.py /tmp/baselines.onnx \
  --fonts /usr/share/fonts/liberation-*-fonts/*Regular.ttf \
          /usr/share/fonts/liberation-*-fonts/*Italic.ttf \
          /usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf \
          /usr/share/fonts/dejavu-serif-fonts/DejaVuSerif.ttf
```

This model locates text baselines on a straightened preview. Training used
384,000 patches from 104 page textures. The script selects the lowest loss
on 192 patches from 16 other textures.

### SHA-256 of the bundled files

```text
83891060f0ad812b6feb4096be6c8c8ce012a69fd560b4d911ef429d43eaad8c  src/assets/foreground-mask.onnx
bfbeec8d11d968c5fba65c56387d9efb4b578aab1a7f4142ee245983532e86e5  src/assets/print-tangent.onnx
4d4e4404d244eb1d057650ab1b51b6c93f0f4574bc4ca55143ba6305bb2a1667  src/assets/baselines.onnx
```

[Compare builds and test crease detection](benchmarks.md)
