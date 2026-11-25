# oneshotscan

**A cleaner scan from a single photo.**

No flatbed, calibration targets, or cloud upload. Give oneshotscan a picture of
a page and get a flattened, evenly lit scan. It samples the original photo and
corrects the light without redrawing the text. Everything runs locally.

## See the difference

**Full photo in. Just the page out.** These photos keep their original framing,
including the background or neighboring pages. See how the scanner handles
creases, folded manuscripts, curled book pages, and uneven light. The scans are
direct outputs; physical damage can still leave visible marks.

| Original photo | oneshotscan |
| :---: | :---: |
| [![Photograph of a creased handwritten letter](docs/examples/creased-letter-input.jpg)](docs/examples/creased-letter-input.jpg) | [![Corrected scan of the creased letter](docs/examples/creased-letter-scan.png)](docs/examples/creased-letter-scan.png) |
| [![Folded Persian manuscript in its original framing](docs/examples/folded-persian-input.jpg)](docs/examples/folded-persian-input.jpg) | [![Scan of the folded Persian manuscript](docs/examples/folded-persian-scan.png)](docs/examples/folded-persian-scan.png) |
| [![Creased letter from Punjab with visible background](docs/examples/creased-punjab-input.jpg)](docs/examples/creased-punjab-input.jpg) | [![Scan of the letter from Punjab](docs/examples/creased-punjab-scan.png)](docs/examples/creased-punjab-scan.png) |
| [![Folded and torn vellum manuscript](docs/examples/folded-vellum-input.jpg)](docs/examples/folded-vellum-input.jpg) | [![Scan of the vellum manuscript](docs/examples/folded-vellum-scan.png)](docs/examples/folded-vellum-scan.png) |
| [![Curved cookbook page beside the book gutter](docs/examples/cookbook-curve-input.jpg)](docs/examples/cookbook-curve-input.jpg) | [![Scan of the curved cookbook page](docs/examples/cookbook-curve-scan.png)](docs/examples/cookbook-curve-scan.png) |
| [![Cookbook page curling into shadow](docs/examples/cookbook-shadow-input.jpg)](docs/examples/cookbook-shadow-input.jpg) | [![Scan of the shadowed cookbook page](docs/examples/cookbook-shadow-scan.png)](docs/examples/cookbook-shadow-scan.png) |
| [![Curved thesis page with a strong lighting gradient](docs/examples/thesis-gradient-input.jpg)](docs/examples/thesis-gradient-input.jpg) | [![Scan of the thesis page under uneven light](docs/examples/thesis-gradient-scan.png)](docs/examples/thesis-gradient-scan.png) |
| [![Curved thesis page photographed at an angle](docs/examples/thesis-curl-input.jpg)](docs/examples/thesis-curl-input.jpg) | [![Scan of the angled thesis page](docs/examples/thesis-curl-scan.png)](docs/examples/thesis-curl-scan.png) |

[Photo credits and reuse terms](THIRD_PARTY.md#readme-photographs)

## From photo to PDF in one command

Grab the Linux x86-64 binary from [Releases](https://github.com/lehlud/oneshotscan/releases),
or install the [build dependencies](tools/README.md), clone the repo and run
`make`. The models are built into the executable. No Python, model downloads,
or internet connection when you scan.

```sh
./oneshotscan photo.jpg               # photo.scan.pdf
./oneshotscan photo.jpg --raw-output  # photo.scan.png (lossless)
```

Both files go beside the original photo. The PDF uses JPEG compression to
save space; the PNG keeps every scan pixel. Add `--rotate 90` for a sideways
page, `--jpeg-quality 95` for a higher-quality PDF, or `--help` for all options.
For the same scan resolution used in the table, add `--long-edge 1200`.
