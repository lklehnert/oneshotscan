# Third-party notices

The runtime uses OpenCV and ONNX Runtime. Model assets are obtained separately:

- [UVDoc](https://github.com/tanguymagne/UVDoc), revision
  `4c9b82b537057aff2526e6dd118a847cdd072e82` (MIT). The published checkpoint
  was trained with Doc3D and UVDoc. Only the 2D backward-grid head is exported.
- [DocRes](https://github.com/ZZZHANG-jx/DocRes), revision
  `d3e3a18c7c7ad10e4615ca2eb6a10f83128d8560` (MIT). The MBD foreground model
  uses DeepLab code from [pytorch-deeplab-xception](https://github.com/jfzhang95/pytorch-deeplab-xception)
  (MIT). Only the MBD mask model is exported; no appearance restoration models
  are used.

The original [UVDoc], [DocRes], and [DeepLab] copyright and license texts are
retained in `licenses/`. The release executable embeds ONNX weights fine-tuned
on a subset of the UVDoc training release, with details in `training.json`.
Release archives also contain notices for the linked runtime libraries. To
rebuild from source, see `tools/README.md` in the repository at the release tag.
Training captures and benchmark images are not included in releases. The README
examples use synthetic inputs created for this repo.

[UVDoc]: licenses/LICENSE-UVDoc.txt
[DocRes]: licenses/LICENSE-DocRes.txt
[DeepLab]: licenses/LICENSE-DeepLab.txt
