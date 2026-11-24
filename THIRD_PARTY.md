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
Training captures and README photographs are not bundled in release archives.

## README photographs

- `datasheet-input.jpg` and `office-letter-input.jpg` are camera frames from
  [SmartDoc 2015 – Challenge 1][SmartDoc], contributed by the SmartDoc team and
  released under [CC BY 4.0][CC BY]. The archive members are
  `background01/datasheet001/frame_0060.jpeg` and
  `background01/letter001/frame_0055.jpeg` in the [dataset release][SmartDoc data].
- `archive-letter-input.jpg` is [*A parents address to his firstborn son pt2*][Letter],
  a photograph by Tyne & Wear Archives & Museums (reference DX-378-5-2), marked
  [no known copyright restrictions][Flickr Commons] by the contributing archive.

The `-input.jpg` files are unchanged copies. The before/after panels resize
the photos for display and pair them with the flattened, lighting-corrected
outputs from oneshotscan. The same reuse terms apply to the panels.

[UVDoc]: licenses/LICENSE-UVDoc.txt
[DocRes]: licenses/LICENSE-DocRes.txt
[DeepLab]: licenses/LICENSE-DeepLab.txt
[SmartDoc]: https://github.com/jchazalon/smartdoc15-ch1-dataset
[SmartDoc data]: https://github.com/jchazalon/smartdoc15-ch1-dataset/releases/tag/v2.0.0
[CC BY]: https://creativecommons.org/licenses/by/4.0/
[Letter]: https://commons.wikimedia.org/wiki/File:A_parents_address_to_his_firstborn_son_pt2_(8738817332).jpg
[Flickr Commons]: https://www.flickr.com/commons/usage/
