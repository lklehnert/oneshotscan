# DocRes geometry-only dependencies

Minimal model definitions from official DocRes, revision
`d3e3a18c7c7ad10e4615ca2eb6a10f83128d8560`:
https://github.com/ZZZHANG-jx/DocRes

- `restormer.py`: `models/restormer_arch.py`, derived from Restormer.
- `resnet.py`, `aspp.py`, `decoder.py`: `data/MBD/model/deep_lab_model/`,
  derived from `jfzhang95/pytorch-deeplab-xception`.
- Original DocRes, Restormer and DeepLab MIT notices are retained separately.

Local changes: package-relative imports, inference-only ordinary BatchNorm
(the official single-image path also disables synchronized BN), no training
scripts, no debugger/example code, and removal of the unused pretrained-backbone
network/TLS-override loader. Inference never downloads weights or disables TLS
verification. The model state names and inference layers are retained. Black
formatting is allowed to improve readability, not numerical behavior.

Only DocRes's first two coordinate channels are consumed. Appearance restoration,
deshadowing, binarization, deblurring and the original image-writing pipeline are
not exposed by this integration. The final scan is sampled from original RGB.
