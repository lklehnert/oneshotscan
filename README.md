# oneshotscan

**A cleaner scan from a single photo.**

No flatbed, calibration targets, or cloud upload. Give oneshotscan a picture of
a page and get a flattened, evenly lit scan. It samples the original photo and
corrects the light without redrawing the text. Everything runs locally.

## See the difference

Each strip shows the **input → unwarped scan → lighting-corrected scan**.
These are synthetic inputs, processed with the scanner as-is. Click a strip to
see it full size.

[![A page with a purple lighting gradient, before and after unwarping and light correction](docs/examples/gradient.jpg)](docs/examples/gradient.jpg)

*Uneven light and color cast.* [Try this input](docs/examples/gradient-input.jpg)

[![An angled page with a sharp fold shadow, before and after unwarping and light correction](docs/examples/fold.jpg)](docs/examples/fold.jpg)

*A sharp shadow across a fold.* [Try this input](docs/examples/fold-input.jpg)

[![A diagonal crease under uneven light, before and after unwarping and light correction](docs/examples/crease.jpg)](docs/examples/crease.jpg)

*A crease and a brightness gradient in the same shot.* [Try this input](docs/examples/crease-input.jpg)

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
To reproduce the preview dimensions, use `--long-edge 1200`.
