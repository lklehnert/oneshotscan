# oneshotscan

oneshotscan scans one sheet of paper from a JPEG or PNG photo. It finds
the edges, straightens the page and corrects uneven lighting. You can
save the result as a PDF or PNG.

## Scan a photo

[Download the archive](https://github.com/lklehnert/oneshotscan/releases)
for Linux, macOS or Windows (x86-64 or ARM64). Extract it and run the
scanner from that directory.

```sh
./oneshotscan photo.jpg
```

This writes `photo.scan.pdf` next to the original. The executable includes
the models, so you can scan offline. On Windows, run `.\oneshotscan.exe photo.jpg`
and keep the DLLs beside the executable.

| Output | Command |
| --- | --- |
| Lossless PNG of the corrected page | `./oneshotscan photo.jpg --raw-output` |
| Searchable PDF in German and English | `./oneshotscan photo.jpg --ocr=deu+eng -o searchable.pdf` |
| PDF rotated 90° counterclockwise | `./oneshotscan photo.jpg --rotate 90 -o rotated.pdf` |

For text recognition, install Tesseract 5 and the language packs you need.
See [output options](tools/README.md#output-files) or run `./oneshotscan --help`.

## Example

Keep all four edges in the frame and leave a little space around the sheet.
The photo below shows a page with two folds.

| Photo | Scan |
| --- | --- |
| [![Printout with two sharp accordion folds](docs/examples/accordion-folded-printout-input.jpg)](docs/examples/accordion-folded-printout-input.jpg) | [![Scan of the accordion-folded printout](docs/examples/accordion-folded-printout-scan.png)](docs/examples/accordion-folded-printout-scan.png) |

Sharp folds can leave text slightly bent. If sheets overlap, the scan may
include part of the next page. The scanner is designed for loose sheets.
Bound pages and book spreads can give poor results.

[More photos and scans](docs/examples/README.md) · [Photo credits](THIRD_PARTY.md#readme-photographs)

## Other ways to scan

On [Android and iPhone](mobile/README.md), you can scan several sheets,
reorder the pages and save one searchable PDF.

The [browser version](tools/README.md#build-the-browser-scanner) runs locally
and saves a PDF or PNG without text recognition.

## Development

[Build and test](tools/README.md) · [Train the models](tools/training.md) ·
[Inspect a scan](tools/diagnostics.md) · [Compare builds](tools/benchmarks.md)

## License

The [oneshotscan Network Copyleft License (No Anthropic), version 1.0](LICENSE)
is a custom source-available license based on [AGPLv3](licenses/AGPL-3.0-reference.txt).
It excludes Anthropic, its affiliates and anyone acting on their behalf.
Independent users may choose their own tools. If you run a modified version
as a network service, you must offer its corresponding source to eligible
remote users free of charge.

[Support](SUPPORT.md) · [iPhone privacy policy](PRIVACY.md) · [Third-party notices](THIRD_PARTY.md)
