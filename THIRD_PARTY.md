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

`creased-letter-input.jpg` is an uncropped copy of the photograph of a
[handwritten document signed by John Hancock][Hancock], sourced from the
auction listing credited on Wikimedia Commons. Commons marks it public domain.

The remaining photos are unchanged camera frames from [SmartDoc 2015 –
Challenge 1][SmartDoc], contributed by the SmartDoc team under [CC BY 4.0][CC BY].

| README input | File in the [dataset release][SmartDoc data] |
| --- | --- |
| `magazine-input.jpg` | `background02/magazine001/frame_0075.jpeg` |
| `datasheet-input.jpg` | `background01/datasheet001/frame_0060.jpeg` |
| `patent-input.jpg` | `background01/patent002/frame_0130.jpeg` |
| `research-paper-input.jpg` | `background01/paper001/frame_0060.jpeg` |
| `office-letter-input.jpg` | `background01/letter001/frame_0055.jpeg` |
| `form-input.jpg` | `background01/tax004/frame_0060.jpeg` |
| `specification-input.jpg` | `background02/datasheet005/frame_0110.jpeg` |

None of the inputs is cropped to the page. The `-scan.png` files are direct
oneshotscan outputs. The same reuse terms apply to both.

[UVDoc]: licenses/LICENSE-UVDoc.txt
[DocRes]: licenses/LICENSE-DocRes.txt
[DeepLab]: licenses/LICENSE-DeepLab.txt
[Hancock]: https://commons.wikimedia.org/wiki/File:John_Hancock_-_4e440cbaaa_(2).jpg
[SmartDoc]: https://github.com/jchazalon/smartdoc15-ch1-dataset
[SmartDoc data]: https://github.com/jchazalon/smartdoc15-ch1-dataset/releases/tag/v2.0.0
[CC BY]: https://creativecommons.org/licenses/by/4.0/
