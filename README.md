# oneshotscan

**A cleaner scan from a single photo.**

No flatbed, calibration targets, or cloud upload. Point your camera at a loose
sheet and get a flat, evenly lit scan. oneshotscan samples the original photo
and corrects the light without redrawing the text. Everything runs locally.

## See the difference

**Full photo in. Just the sheet out.** See what happens when a loose sheet
curls off the desk or buckles along a crease. The photos keep their original
surroundings, and the scans come straight from oneshotscan. One loose sheet at
a time, not bound pages or book spreads.

| Original photo | oneshotscan |
| :---: | :---: |
| [![Loose color print photographed under uneven light](docs/examples/color-layout-input.jpg)](docs/examples/color-layout-input.jpg) | [![Scan of the color print](docs/examples/color-layout-scan.png)](docs/examples/color-layout-scan.png) |
| [![Curled printout photographed in uneven light](docs/examples/curled-printout-input.jpg)](docs/examples/curled-printout-input.jpg) | [![Scan of the curled printout](docs/examples/curled-printout-scan.png)](docs/examples/curled-printout-scan.png) |
| [![Loose printout with a visibly wavy upper edge](docs/examples/wavy-printout-input.jpg)](docs/examples/wavy-printout-input.jpg) | [![Scan of the wavy printout](docs/examples/wavy-printout-scan.png)](docs/examples/wavy-printout-scan.png) |
| [![Research printout with a bowed edge and a diagonal crease](docs/examples/creased-paper-input.jpg)](docs/examples/creased-paper-input.jpg) | [![Scan of the creased paper](docs/examples/creased-paper-scan.png)](docs/examples/creased-paper-scan.png) |
| [![Buckled article print on a dark surface](docs/examples/buckled-article-input.jpg)](docs/examples/buckled-article-input.jpg) | [![Scan of the buckled article](docs/examples/buckled-article-scan.png)](docs/examples/buckled-article-scan.png) |
| [![Color print with bent sides and uneven shading](docs/examples/bent-color-print-input.jpg)](docs/examples/bent-color-print-input.jpg) | [![Scan of the bent color print](docs/examples/bent-color-print-scan.png)](docs/examples/bent-color-print-scan.png) |
| [![Illustrated sheet with strongly curved side edges](docs/examples/curved-edge-input.jpg)](docs/examples/curved-edge-input.jpg) | [![Scan of the illustrated sheet](docs/examples/curved-edge-scan.png)](docs/examples/curved-edge-scan.png) |
| [![Loose print with text columns on warped paper](docs/examples/warped-column-print-input.jpg)](docs/examples/warped-column-print-input.jpg) | [![Scan of the warped column print](docs/examples/warped-column-print-scan.png)](docs/examples/warped-column-print-scan.png) |
| [![Newspaper page with a vertical fold and uneven light](docs/examples/folded-newspaper-input.png)](docs/examples/folded-newspaper-input.png) | [![Scan of the folded newspaper page](docs/examples/folded-newspaper-scan.png)](docs/examples/folded-newspaper-scan.png) |

The newspaper shows a sharp fold, rather than a smooth curl. The scan applies
a local correction when several separated lines or edges show the same kink.
Diagonal folds and folds without enough visible detail may still show through.

[Photo credits and reuse terms](THIRD_PARTY.md#readme-photographs)

## From photo to PDF in one command

Grab a native build from [Releases](https://github.com/lehlud/oneshotscan/releases):
**Linux, macOS, or Windows**, on **x86-64 or ARM64**. Or install the
[build dependencies](tools/README.md), clone the repo and run `make` on Linux
x86-64. The models are built into the executable. No Python, model downloads,
or internet connection when you scan. On Windows, extract the whole ZIP and
run `oneshotscan.exe` with the included runtime DLLs beside it.

```sh
./oneshotscan photo.jpg               # photo.scan.pdf
./oneshotscan photo.jpg --raw-output  # photo.scan.png (lossless)
```

Both files go beside the original photo. The image-only PDF uses JPEG
compression to save space; the PNG keeps every scan pixel. The terminal shows
scan progress from 0% to 100%, and standard output prints only the output path.
Add `--rotate 90` for a sideways page, `--jpeg-quality 95` for a higher-quality
PDF, or `--help` for all options.
For the same scan resolution used in the table, add `--long-edge 1200`.
