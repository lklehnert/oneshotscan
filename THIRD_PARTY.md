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
on locally generated documents, with details in `training.json`.
Release archives also contain notices for the linked runtime libraries. To
rebuild from source, see `tools/README.md` in the repository at the release tag.
Training captures and README photographs are not bundled in release archives.

The browser build includes gzip-compressed model files and ONNX Runtime Web.
The static site includes the Emscripten, OpenCV, Rust crate and ONNX Runtime
notices under `licenses/`.

The bundled foreground-mask recovery model uses oneshotscan's synthetic
documents and its own training recipe in `tools/train-foreground-mask.py`.
oneshotscan trains the print direction and baseline models on locally
rendered text. The training scripts use Noto Sans, Cantarell, Liberation
Sans and Serif, and DejaVu Sans and Serif. The scanner embeds the resulting
ONNX weights. Font files are separate training inputs.

The Windows packages include the app-local [Microsoft C/C++ runtime
redistributables](https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files)
from Visual Studio. DirectML is provided by Windows itself.

## OCR and mobile

Optional CLI recognition runs the separately installed [Tesseract](https://github.com/tesseract-ocr/tesseract).
The [mobile app](mobile/README.md) uses [React Native](https://github.com/facebook/react-native),
[Expo](https://github.com/expo/expo), and [safe-area-context](https://github.com/AppAndFlow/react-native-safe-area-context).
The build gathers notices from the installed dependencies and the [Expo license](mobile/Expo-LICENSE.txt).
The mobile scanner links OpenCV and [ONNX Runtime](https://github.com/microsoft/onnxruntime).
On ARM64 Android, [ncnn](https://github.com/Tencent/ncnn) runs the Vulkan
version of UVDoc. The build converts it with [pnnx](https://github.com/pnnx/pnnx)
and includes the ncnn license in the Android notices.
Apple supplies Vision and AVFoundation on iOS. Android uses [CameraX](https://developer.android.com/media/camera/camerax)
and [Tesseract4Android](https://github.com/adaptech-cz/Tesseract4Android)
(Copyright 2019 Adaptech s.r.o., Robert Pösel) with the German and English
[tessdata_fast models](https://github.com/tesseract-ocr/tessdata_fast).
Tesseract4Android includes Tesseract, Leptonica, libjpeg and libpng.
This software is based in part on the work of the Independent JPEG Group.
The Android package includes license texts under `assets/licenses/`.

## README photographs

`curled-printout-input.jpg` is the second input photograph in figure 1 of
[*UVDoc: Neural Grid-based Document Unwarping*][UVDoc article] by Floor
Verhoeven, Tanguy Magne, and Olga Sorkine-Hornung ([CC BY 4.0][CC BY]). It is
a mobile-phone photo, not a rendered benchmark image.

`color-layout-input.jpg` is `background02/magazine001/frame_0075.jpeg` in the
[SmartDoc 2015 – Challenge 1 release][SmartDoc data] ([CC BY 4.0][CC BY]). The
[dataset][SmartDoc] was created by Jean-Christophe
Burie, Joseph Chazalon, Mickaël Coustaty, Sébastien Eskenazi, Muhammad Muzzamil
Luqman, Maroua Mehri, Nibal Nayef, Jean-Marc Ogier, Sophea Prum, and Marçal
Rusiñol for *ICDAR2015 Competition on Smartphone Document Capture and OCR*.

Six photos are examples from the pinned [DocRes input
directory][DocRes photos], provided by Jiaxin Zhang and the DocRes authors
under the repository's [MIT license][DocRes]. They were resized and
JPEG-encoded for display without cropping or retouching.

| README input | DocRes example |
| --- | --- |
| `wavy-printout-input.jpg` | `input/for_dewarping.png` |
| `creased-paper-input.jpg` | `input/189_origin.png` |
| `buckled-article-input.jpg` | `input/151_in.png` |
| `bent-color-print-input.jpg` | `input/190_in.png` |
| `curved-edge-input.jpg` | `input/208_in.png` |
| `warped-column-print-input.jpg` | `input/218_in.png` |

The `folded-newspaper`, `crumpled-placeholder`, `accordion-folded-printout`,
`cross-folded-printout`, `overlapping-printouts`, and `newspaper-overlap`
photos were contributed for this README. The printout photos and
`newspaper-overlap` were resized and stripped of camera metadata. Writing on
a background sheet in `newspaper-overlap-input.jpg` was blurred. The dataset
licenses apply to their respective example pairs.

The inputs keep the framing of the source photos. The `-scan.png` files
are direct oneshotscan outputs.

[UVDoc]: licenses/LICENSE-UVDoc.txt
[DocRes]: licenses/LICENSE-DocRes.txt
[DocRes photos]: https://github.com/ZZZHANG-jx/DocRes/tree/d3e3a18c7c7ad10e4615ca2eb6a10f83128d8560/input
[DeepLab]: licenses/LICENSE-DeepLab.txt
[UVDoc article]: https://arxiv.org/abs/2302.02887v2
[SmartDoc]: https://github.com/jchazalon/smartdoc15-ch1-dataset
[SmartDoc data]: https://github.com/jchazalon/smartdoc15-ch1-dataset/releases/tag/v2.0.0
[CC BY]: https://creativecommons.org/licenses/by/4.0/
