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
- `folded-typescript-input.jpg`: [letter from James Naismith to J. Percy Page][Naismith],
  photographed by the Provincial Archives of Alberta (A11417), marked
  [no known copyright restrictions][Flickr Commons] by the contributing archive.
- `banknote-input.jpg`: [ten-ruble credit note][Banknote], digitized by the Museum
  of the National Bank of the Republic of Belarus. Wikimedia Commons marks the
  source as public domain.
- `datasheet-input.jpg` and `office-letter-input.jpg`: camera frames from
  [SmartDoc 2015 – Challenge 1][SmartDoc], contributed by the SmartDoc team under
  [CC BY 4.0][CC BY]. The files are `background01/datasheet001/frame_0060.jpeg`
  and `background01/letter001/frame_0055.jpeg` in the [dataset release][SmartDoc data].
- `archive-letter-input.jpg`: [*A parents address to his firstborn son pt2*][Archive letter],
  photographed by Tyne & Wear Archives & Museums (DX-378-5-2), marked
  [no known copyright restrictions][Flickr Commons] by the contributing archive.

The `-input.jpg` files are source JPEGs or display-sized copies, with no manual
retouching. The `-scan.png` files are direct oneshotscan outputs. The same reuse
terms apply to both.

[UVDoc]: licenses/LICENSE-UVDoc.txt
[DocRes]: licenses/LICENSE-DocRes.txt
[DeepLab]: licenses/LICENSE-DeepLab.txt
[Map]: https://commons.wikimedia.org/wiki/File:Great_Greece_map_London_1920.jpg
[Hancock]: https://commons.wikimedia.org/wiki/File:John_Hancock_-_4e440cbaaa_(2).jpg
[Postal letter]: https://commons.wikimedia.org/wiki/File:1868-Cuba-Bisect-Manzanillo-to-Trinidad.jpg
[Naismith]: https://commons.wikimedia.org/wiki/File:Letter_to_J._Percy_Page_from_Dr._J._Naismith._(15659496680).jpg
[Banknote]: https://commons.wikimedia.org/wiki/Special:Redirect/page/201885115
[SmartDoc]: https://github.com/jchazalon/smartdoc15-ch1-dataset
[SmartDoc data]: https://github.com/jchazalon/smartdoc15-ch1-dataset/releases/tag/v2.0.0
[CC BY]: https://creativecommons.org/licenses/by/4.0/
[Archive letter]: https://commons.wikimedia.org/wiki/File:A_parents_address_to_his_firstborn_son_pt2_(8738817332).jpg
[Flickr Commons]: https://www.flickr.com/commons/usage/
