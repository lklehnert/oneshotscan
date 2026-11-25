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

`curled-printout-input.jpg` is the second input photograph in figure 1 of
[*UVDoc: Neural Grid-based Document Unwarping*][UVDoc article] by Floor
Verhoeven, Tanguy Magne, and Olga Sorkine-Hornung ([CC BY 4.0][CC BY]). It is
a mobile-phone photo, not a rendered benchmark image.

The other seven inputs are full camera frames from [SmartDoc 2015 – Challenge
1][SmartDoc] ([CC BY 4.0][CC BY]). The dataset was created by Jean-Christophe
Burie, Joseph Chazalon, Mickaël Coustaty, Sébastien Eskenazi, Muhammad Muzzamil
Luqman, Maroua Mehri, Nibal Nayef, Jean-Marc Ogier, Sophea Prum, and Marçal
Rusiñol for *ICDAR2015 Competition on Smartphone Document Capture and OCR*.

| README input | Frame in the [SmartDoc release][SmartDoc data] |
| --- | --- |
| `color-layout-input.jpg` | `background02/magazine001/frame_0075.jpeg` |
| `shadowed-letter-input.jpg` | `background05/letter003/frame_0045.jpeg` |
| `sideways-letter-input.jpg` | `background04/letter004/frame_0045.jpeg` |
| `illustrated-print-input.jpg` | `background03/magazine003/frame_0036.jpeg` |
| `patent-drawing-input.jpg` | `background02/patent001/frame_0117.jpeg` |
| `low-contrast-form-input.jpg` | `background03/tax001/frame_0099.jpeg` |
| `research-printout-input.jpg` | `background02/paper002/frame_0126.jpeg` |

Inputs keep the framing of the published photos. The `-scan.png` files crop to
the detected paper, unwarp it, and correct the lighting. The sideways letter
uses `--rotate 270` for reading orientation. Each pair is available under its
source photo's license.

[UVDoc]: licenses/LICENSE-UVDoc.txt
[DocRes]: licenses/LICENSE-DocRes.txt
[DeepLab]: licenses/LICENSE-DeepLab.txt
[UVDoc article]: https://arxiv.org/abs/2302.02887v2
[SmartDoc]: https://github.com/jchazalon/smartdoc15-ch1-dataset
[SmartDoc data]: https://github.com/jchazalon/smartdoc15-ch1-dataset/releases/tag/v2.0.0
[CC BY]: https://creativecommons.org/licenses/by/4.0/
