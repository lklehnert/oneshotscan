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

| README input | Source and attribution | License |
| --- | --- | --- |
| `crumpled-receipt-input.jpg` | DennisLadd, [*Receipt that was badly scanned*][Crumpled receipt] | [CC BY-SA 4.0][CC BY-SA] |
| `curled-printout-input.jpg` | Floor Verhoeven, Tanguy Magne, and Olga Sorkine-Hornung, [*UVDoc: Neural Grid-based Document Unwarping*][UVDoc article], figure 1, second input photograph. This is an embedded mobile-phone photo, not a rendered benchmark image. | [CC BY 4.0][CC BY] |
| `restaurant-receipt-input.jpg` | Lsu MIN oTihew 338, [*Tao Heung restaurant receipt*][Restaurant receipt] | [CC0 1.0][CC0] |

The other five inputs are full camera frames from [SmartDoc 2015 – Challenge
1][SmartDoc] ([CC BY 4.0][CC BY]). The dataset was created by Jean-Christophe
Burie, Joseph Chazalon, Mickaël Coustaty, Sébastien Eskenazi, Muhammad Muzzamil
Luqman, Maroua Mehri, Nibal Nayef, Jean-Marc Ogier, Sophea Prum, and Marçal
Rusiñol for *ICDAR2015 Competition on Smartphone Document Capture and OCR*.

| README input | Frame in the [SmartDoc release][SmartDoc data] |
| --- | --- |
| `counter-form-input.jpg` | `background01/tax004/frame_0060.jpeg` |
| `color-specification-input.jpg` | `background02/datasheet005/frame_0110.jpeg` |
| `angled-patent-input.jpg` | `background01/patent002/frame_0130.jpeg` |
| `office-letter-input.jpg` | `background01/letter001/frame_0055.jpeg` |
| `technical-printout-input.jpg` | `background01/paper001/frame_0060.jpeg` |

Inputs keep the framing of the published photos. The `-scan.png` files crop to
the detected paper, unwarp it, and correct the lighting. Each pair is available
under its source photo's license.

[UVDoc]: licenses/LICENSE-UVDoc.txt
[DocRes]: licenses/LICENSE-DocRes.txt
[DeepLab]: licenses/LICENSE-DeepLab.txt
[Crumpled receipt]: https://commons.wikimedia.org/wiki/Special:Redirect/page/68632156
[Restaurant receipt]: https://commons.wikimedia.org/wiki/Special:Redirect/page/202270069
[UVDoc article]: https://arxiv.org/abs/2302.02887v2
[SmartDoc]: https://github.com/jchazalon/smartdoc15-ch1-dataset
[SmartDoc data]: https://github.com/jchazalon/smartdoc15-ch1-dataset/releases/tag/v2.0.0
[CC BY]: https://creativecommons.org/licenses/by/4.0/
[CC BY-SA]: https://creativecommons.org/licenses/by-sa/4.0/
[CC0]: https://creativecommons.org/publicdomain/zero/1.0/
