# Example scans

Each row shows the full photo and the resulting scan. The scanner used its
default resolution of 2400 pixels on the long edge. The PNGs here are scaled
to 1200 pixels. Open either image to see the file.

[Folded paper](#folded-paper) · [Curved pages](#curved-pages) ·
[Overlapping sheets](#overlapping-sheets) · [Photo credits and reuse terms](../../THIRD_PARTY.md#readme-photographs)

## Folded paper

On the newspaper, follow the lines of small print across the center fold.
Some lines still bend near the crease.

| Photo | Scan |
| --- | --- |
| [![Printout with two sharp accordion folds](accordion-folded-printout-input.jpg)](accordion-folded-printout-input.jpg) | [![Scan of the accordion-folded printout](accordion-folded-printout-scan.png)](accordion-folded-printout-scan.png) |
| [![Printout with intersecting vertical and horizontal folds](cross-folded-printout-input.jpg)](cross-folded-printout-input.jpg) | [![Scan of the cross-folded printout](cross-folded-printout-scan.png)](cross-folded-printout-scan.png) |
| [![Heavily crumpled printout with intersecting wrinkles](crumpled-placeholder-input.jpg)](crumpled-placeholder-input.jpg) | [![Scan of the heavily crumpled printout](crumpled-placeholder-scan.png)](crumpled-placeholder-scan.png) |
| [![Research printout with a bowed edge and a diagonal crease](creased-paper-input.jpg)](creased-paper-input.jpg) | [![Scan of the creased paper](creased-paper-scan.png)](creased-paper-scan.png) |
| [![Newspaper page with a vertical fold and uneven light](folded-newspaper-input.png)](folded-newspaper-input.png) | [![Scan of the folded newspaper page](folded-newspaper-scan.png)](folded-newspaper-scan.png) |

## Curved pages

| Photo | Scan |
| --- | --- |
| [![Curled printout photographed in uneven light](curled-printout-input.jpg)](curled-printout-input.jpg) | [![Scan of the curled printout](curled-printout-scan.png)](curled-printout-scan.png) |
| [![Loose printout with a visibly wavy upper edge](wavy-printout-input.jpg)](wavy-printout-input.jpg) | [![Scan of the wavy printout](wavy-printout-scan.png)](wavy-printout-scan.png) |
| [![Buckled article print on a dark surface](buckled-article-input.jpg)](buckled-article-input.jpg) | [![Scan of the buckled article](buckled-article-scan.png)](buckled-article-scan.png) |
| [![Color print with bent sides and uneven shading](bent-color-print-input.jpg)](bent-color-print-input.jpg) | [![Scan of the bent color print](bent-color-print-scan.png)](bent-color-print-scan.png) |
| [![Illustrated sheet with strongly curved side edges](curved-edge-input.jpg)](curved-edge-input.jpg) | [![Scan of the illustrated sheet](curved-edge-scan.png)](curved-edge-scan.png) |
| [![Loose print with text columns on warped paper](warped-column-print-input.jpg)](warped-column-print-input.jpg) | [![Scan of the warped column print](warped-column-print-scan.png)](warped-column-print-scan.png) |

## Overlapping sheets

The scanner can mistake the edge of a second sheet for the edge of the
page. Check the margins for parts of the background.

| Photo | Scan |
| --- | --- |
| [![Folded printout on top of two other sheets](overlapping-printouts-input.jpg)](overlapping-printouts-input.jpg) | [![Scan from the photo of the overlapping printouts](overlapping-printouts-scan.png)](overlapping-printouts-scan.png) |
| [![Newspaper page lying over other papers with an uneven cut edge](newspaper-overlap-input.jpg)](newspaper-overlap-input.jpg) | [![Scan of the overlapping newspaper page](newspaper-overlap-scan.png)](newspaper-overlap-scan.png) |

## Reproduce a scan

From the repository root, run the [command-line scanner](../../README.md#scan-a-photo)
on any input file. This writes the full-size scan to `accordion.png`.

```sh
./oneshotscan docs/examples/accordion-folded-printout-input.jpg --raw-output -o accordion.png
```
