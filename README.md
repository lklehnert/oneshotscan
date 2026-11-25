# oneshotscan

**A cleaner scan from a single photo.**

No flatbed, calibration targets, or cloud upload. Give oneshotscan a picture of
a page and get a flattened, evenly lit scan. It samples the original photo and
corrects the light without redrawing the text. Everything runs locally.

## See the difference

**Full photo in. Just the page out.** Each input shows the whole document and
its surroundings. The scan finds the page, flattens it, and corrects the light.
Click any photo to try it yourself.

| Challenge | Original photo | oneshotscan |
| --- | :---: | :---: |
| **Creased letter** with curled edges | [![Photograph of a creased handwritten letter](docs/examples/creased-letter-input.jpg)](docs/examples/creased-letter-input.jpg) | [![Corrected scan of the creased letter](docs/examples/creased-letter-scan.png)](docs/examples/creased-letter-scan.png) |
| **Magazine page** in a wide shot | [![Full camera frame with a magazine page on a tabletop](docs/examples/magazine-input.jpg)](docs/examples/magazine-input.jpg) | [![Corrected scan of the magazine page](docs/examples/magazine-scan.png)](docs/examples/magazine-scan.png) |
| **Datasheet** under cool, uneven light | [![Datasheet photographed under cool lighting](docs/examples/datasheet-input.jpg)](docs/examples/datasheet-input.jpg) | [![Corrected scan of the datasheet](docs/examples/datasheet-scan.png)](docs/examples/datasheet-scan.png) |
| **Patent page** photographed off-center | [![Full camera frame with an off-center patent page](docs/examples/patent-input.jpg)](docs/examples/patent-input.jpg) | [![Corrected scan of the patent page](docs/examples/patent-scan.png)](docs/examples/patent-scan.png) |
| **Research paper** with fine print | [![Full camera frame with a research paper](docs/examples/research-paper-input.jpg)](docs/examples/research-paper-input.jpg) | [![Corrected scan of the research paper](docs/examples/research-paper-scan.png)](docs/examples/research-paper-scan.png) |
| **Office letter** photographed at an angle | [![Photograph of an office letter taken at an angle](docs/examples/office-letter-input.jpg)](docs/examples/office-letter-input.jpg) | [![Corrected scan of the office letter](docs/examples/office-letter-scan.png)](docs/examples/office-letter-scan.png) |
| **Printed form** against a dark surface | [![Full camera frame with a printed form on a dark surface](docs/examples/form-input.jpg)](docs/examples/form-input.jpg) | [![Corrected scan of the form](docs/examples/form-scan.png)](docs/examples/form-scan.png) |
| **Specification sheet** with a busy background | [![Full camera frame with a specification sheet and surrounding objects](docs/examples/specification-input.jpg)](docs/examples/specification-input.jpg) | [![Corrected scan of the specification sheet](docs/examples/specification-scan.png)](docs/examples/specification-scan.png) |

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
