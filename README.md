# oneshotscan

**A cleaner scan from a single photo.**

No flatbed, calibration targets, or cloud upload. Point your camera at a loose
sheet and get a flat, evenly lit scan. oneshotscan samples the original photo
and corrects the light without redrawing the text. Everything runs locally.

## See the difference

**Full photo in. Just the sheet out.** Crumpled receipts, curled printouts, and
forms photographed at an angle: the inputs keep the surroundings from the
source photos. The scans are straight from oneshotscan. The scanner is designed
for one loose sheet at a time, not bound pages or book spreads.

| Original photo | oneshotscan |
| :---: | :---: |
| [![Crumpled receipt photographed against a patterned background](docs/examples/crumpled-receipt-input.jpg)](docs/examples/crumpled-receipt-input.jpg) | [![Scan of the crumpled receipt](docs/examples/crumpled-receipt-scan.png)](docs/examples/crumpled-receipt-scan.png) |
| [![Curled printout photographed in uneven light](docs/examples/curled-printout-input.jpg)](docs/examples/curled-printout-input.jpg) | [![Scan of the curled printout](docs/examples/curled-printout-scan.png)](docs/examples/curled-printout-scan.png) |
| [![Restaurant receipt in its original surroundings](docs/examples/restaurant-receipt-input.jpg)](docs/examples/restaurant-receipt-input.jpg) | [![Scan of the restaurant receipt](docs/examples/restaurant-receipt-scan.png)](docs/examples/restaurant-receipt-scan.png) |
| [![Loose form photographed on a counter](docs/examples/counter-form-input.jpg)](docs/examples/counter-form-input.jpg) | [![Scan of the form](docs/examples/counter-form-scan.png)](docs/examples/counter-form-scan.png) |
| [![Loose specification sheet with colored print](docs/examples/color-specification-input.jpg)](docs/examples/color-specification-input.jpg) | [![Scan of the specification sheet](docs/examples/color-specification-scan.png)](docs/examples/color-specification-scan.png) |
| [![Patent sheet photographed at an angle](docs/examples/angled-patent-input.jpg)](docs/examples/angled-patent-input.jpg) | [![Scan of the patent sheet](docs/examples/angled-patent-scan.png)](docs/examples/angled-patent-scan.png) |
| [![Office letter in a full camera frame](docs/examples/office-letter-input.jpg)](docs/examples/office-letter-input.jpg) | [![Scan of the office letter](docs/examples/office-letter-scan.png)](docs/examples/office-letter-scan.png) |
| [![Loose technical printout photographed with its background](docs/examples/technical-printout-input.jpg)](docs/examples/technical-printout-input.jpg) | [![Scan of the technical printout](docs/examples/technical-printout-scan.png)](docs/examples/technical-printout-scan.png) |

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
