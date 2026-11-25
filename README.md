# oneshotscan

**A cleaner scan from a single photo.**

No flatbed, calibration targets, or cloud upload. Give oneshotscan a picture of
a page and get a flattened, evenly lit scan. It samples the original photo and
corrects the light without redrawing the text. Everything runs locally.

## See the difference

**Real paper, real folds.** Click any image to open it at full size and try
the inputs yourself. The scans are direct outputs; damaged paper can still
show marks after flattening and lighting correction.

| Challenge | Original photo | oneshotscan |
| --- | :---: | :---: |
| **Wrinkled map** with uneven light | [![Photograph of a wrinkled map](docs/examples/folded-map-input.jpg)](docs/examples/folded-map-input.jpg) | [![Corrected scan of the map](docs/examples/folded-map-scan.png)](docs/examples/folded-map-scan.png) |
| **Creased letter** with curled edges | [![Photograph of a creased handwritten letter](docs/examples/creased-letter-input.jpg)](docs/examples/creased-letter-input.jpg) | [![Corrected scan of the creased letter](docs/examples/creased-letter-scan.png)](docs/examples/creased-letter-scan.png) |
| **Folded correspondence** with a dark crease | [![Photograph of folded, stamped correspondence](docs/examples/folded-letter-input.jpg)](docs/examples/folded-letter-input.jpg) | [![Corrected scan of the folded correspondence](docs/examples/folded-letter-scan.png)](docs/examples/folded-letter-scan.png) |
| **Folded typescript** with dark edges | [![Archival photograph of a folded typed letter](docs/examples/folded-typescript-input.jpg)](docs/examples/folded-typescript-input.jpg) | [![Corrected scan of the folded typescript](docs/examples/folded-typescript-scan.png)](docs/examples/folded-typescript-scan.png) |
| **Worn banknote** with dense engraving | [![Photograph of a worn ten-ruble note](docs/examples/banknote-input.jpg)](docs/examples/banknote-input.jpg) | [![Corrected scan of the banknote](docs/examples/banknote-scan.png)](docs/examples/banknote-scan.png) |
| **Datasheet** under cool, uneven light | [![Datasheet photographed under cool lighting](docs/examples/datasheet-input.jpg)](docs/examples/datasheet-input.jpg) | [![Corrected scan of the datasheet](docs/examples/datasheet-scan.png)](docs/examples/datasheet-scan.png) |
| **Office letter** photographed at an angle | [![Photograph of an office letter taken at an angle](docs/examples/office-letter-input.jpg)](docs/examples/office-letter-input.jpg) | [![Corrected scan of the office letter](docs/examples/office-letter-scan.png)](docs/examples/office-letter-scan.png) |
| **Archival handwriting** on yellowed paper | [![Archival photograph of a handwritten letter](docs/examples/archive-letter-input.jpg)](docs/examples/archive-letter-input.jpg) | [![Corrected scan of the archival letter](docs/examples/archive-letter-scan.png)](docs/examples/archive-letter-scan.png) |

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
