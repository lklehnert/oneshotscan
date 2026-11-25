# oneshotscan

**A cleaner scan from a single photo.**

No flatbed, calibration targets, or cloud upload. Point your camera at a loose
sheet and get a flat, evenly lit scan. oneshotscan samples the original photo
and corrects the light without redrawing the text. Everything runs locally.

## See the difference

**Full photo in. Just the sheet out.** A curled printout, a letter in deep
shadow, a sideways capture, and a form that nearly blends into its background.
The inputs keep their original surroundings. The scans are straight from
oneshotscan. One loose sheet at a time, not bound pages or book spreads.

| Original photo | oneshotscan |
| :---: | :---: |
| [![Loose color print photographed under uneven light](docs/examples/color-layout-input.jpg)](docs/examples/color-layout-input.jpg) | [![Scan of the color print](docs/examples/color-layout-scan.png)](docs/examples/color-layout-scan.png) |
| [![Curled printout photographed in uneven light](docs/examples/curled-printout-input.jpg)](docs/examples/curled-printout-input.jpg) | [![Scan of the curled printout](docs/examples/curled-printout-scan.png)](docs/examples/curled-printout-scan.png) |
| [![Letter in a scene with deep shadows](docs/examples/shadowed-letter-input.jpg)](docs/examples/shadowed-letter-input.jpg) | [![Scan of the letter under uneven light](docs/examples/shadowed-letter-scan.png)](docs/examples/shadowed-letter-scan.png) |
| [![Loose letter photographed sideways](docs/examples/sideways-letter-input.jpg)](docs/examples/sideways-letter-input.jpg) | [![Upright scan using the rotate option](docs/examples/sideways-letter-scan.png)](docs/examples/sideways-letter-scan.png) |
| [![Illustrated print on a dark, patterned surface](docs/examples/illustrated-print-input.jpg)](docs/examples/illustrated-print-input.jpg) | [![Scan of the illustrated print](docs/examples/illustrated-print-scan.png)](docs/examples/illustrated-print-scan.png) |
| [![Patent drawing photographed off-center](docs/examples/patent-drawing-input.jpg)](docs/examples/patent-drawing-input.jpg) | [![Scan of the patent drawing](docs/examples/patent-drawing-scan.png)](docs/examples/patent-drawing-scan.png) |
| [![Loose form against a similar-toned background](docs/examples/low-contrast-form-input.jpg)](docs/examples/low-contrast-form-input.jpg) | [![Scan of the form](docs/examples/low-contrast-form-scan.png)](docs/examples/low-contrast-form-scan.png) |
| [![Research printout photographed at an angle](docs/examples/research-printout-input.jpg)](docs/examples/research-printout-input.jpg) | [![Scan of the research printout](docs/examples/research-printout-scan.png)](docs/examples/research-printout-scan.png) |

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
