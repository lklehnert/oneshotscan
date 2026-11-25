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

- `folded-map-input.jpg`: [*Map of the New Great Greece*][Map], published by
  *Hesperia*, London, 1920. Wikimedia Commons marks the source as public domain.
- `creased-letter-input.jpg`: [handwritten document signed by John Hancock][Hancock],
  photograph from the auction listing credited on Wikimedia Commons, where it
  is marked public domain.
- `folded-letter-input.jpg`: [folded postal correspondence from Manzanillo to
  Trinidad, 1868][Postal letter]. Wikimedia Commons marks the source as public domain.

The `-input.jpg` files are JPEG copies sized for the README, with no manual
retouching. The `-scan.png` files are direct oneshotscan outputs. The same
reuse terms apply to both.

[UVDoc]: licenses/LICENSE-UVDoc.txt
[DocRes]: licenses/LICENSE-DocRes.txt
[DeepLab]: licenses/LICENSE-DeepLab.txt
[Map]: https://commons.wikimedia.org/wiki/File:Great_Greece_map_London_1920.jpg
[Hancock]: https://commons.wikimedia.org/wiki/File:John_Hancock_-_4e440cbaaa_(2).jpg
[Postal letter]: https://commons.wikimedia.org/wiki/File:1868-Cuba-Bisect-Manzanillo-to-Trinidad.jpg
