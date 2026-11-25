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

Wikimedia Commons marks these historical manuscript images as public domain:

- `creased-letter-input.jpg`: [document signed by John Hancock][Hancock].
- `folded-persian-input.jpg`: [copy of the letter from Prince Haidar][Haidar].
- `creased-punjab-input.jpg`: [letter from a Cis-Sutlej Sikh ruler][Punjab].
- `folded-vellum-input.jpg`: [letter of safe conduct on vellum, dated 1474][Vellum].

The other four inputs are Matt Zucker's [`page_dewarp` example photos][Zucker],
from revision `d3257d7b564bff994187a872d00537bc2fda7d3d`, with the repository's
[MIT notice](licenses/LICENSE-page-dewarp-examples.txt):

| README input | Upstream example |
| --- | --- |
| `cookbook-curve-input.jpg` | `boston_cooking_a.jpg` |
| `cookbook-shadow-input.jpg` | `boston_cooking_b.jpg` |
| `thesis-gradient-input.jpg` | `linguistics_thesis_a.jpg` |
| `thesis-curl-input.jpg` | `linguistics_thesis_b.jpg` |

Input files keep the source framing and were resized or re-encoded for display,
not cropped or retouched. The `-scan.png` files are direct oneshotscan outputs.

[UVDoc]: licenses/LICENSE-UVDoc.txt
[DocRes]: licenses/LICENSE-DocRes.txt
[DeepLab]: licenses/LICENSE-DeepLab.txt
[Hancock]: https://commons.wikimedia.org/wiki/File:John_Hancock_-_4e440cbaaa_(2).jpg
[Haidar]: https://commons.wikimedia.org/wiki/Special:Redirect/page/122798662
[Punjab]: https://commons.wikimedia.org/wiki/Special:Redirect/page/166989263
[Vellum]: https://commons.wikimedia.org/wiki/Special:Redirect/page/126225014
[Zucker]: https://github.com/mzucker/page_dewarp/tree/d3257d7b564bff994187a872d00537bc2fda7d3d/example_input
