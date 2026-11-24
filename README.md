# oneshotscan

**A cleaner scan from a single photo.**

No flatbed, calibration targets, or cloud upload. Give oneshotscan a picture of
a page and get a flattened, evenly lit scan. It samples the original photo and
corrects the light without redrawing the text. Everything runs locally.

## See the difference

**Real photos in. Clean scans out.** The left side shows the original camera
image; the right side is the scanner output. Click an example to see it full
size, or try the original yourself.

[![A datasheet photographed at an angle under cool, uneven light, next to the corrected scan](docs/examples/datasheet.jpg)](docs/examples/datasheet.jpg)

*A datasheet under cool, uneven light.* [Try this input](docs/examples/datasheet-input.jpg) · SmartDoc

[![A typed letter photographed at an angle on a tabletop, next to the corrected scan](docs/examples/office-letter.jpg)](docs/examples/office-letter.jpg)

*A typed letter photographed at an angle.* [Try this input](docs/examples/office-letter-input.jpg) · SmartDoc

[![An archival photograph of a handwritten letter, next to the corrected scan](docs/examples/archive-letter.jpg)](docs/examples/archive-letter.jpg)

*A handwritten letter from the late 19th century.* [Try this input](docs/examples/archive-letter-input.jpg) · Tyne & Wear Archives & Museums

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
For the same scan resolution used in the comparisons, add `--long-edge 1600`.
