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

## Make your first scan

[Build the Rust CLI and prepare the models](tools/README.md), then run:

```sh
target/release/oneshotscan \
  --image photo.jpg --output my-scan \
  --ort-library /path/to/libonnxruntime.so
```

Open `my-scan/corrected.png`. You also get the uncorrected scan and the
estimated illumination field as separate files. For a sideways page, add
`--rotate 90`. To reproduce the previews, add `--long-edge 1200`.
