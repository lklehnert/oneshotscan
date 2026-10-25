# Feature input, full-page scan and U-Net correction

The main README uses three columns for each of four selected UVDoc cases:

1. The original RGB preview with detected feature points and reference outlines
   overlaid in magenta.
2. The complete-page INT8 geometric scan, before illumination correction.
3. That scan after the selected residual-envelope U-Net estimates its lighting.

The feature overlay is a display visualization. Detections come from the
separately rendered marker exposure used by the geometric pipeline. The source
RGB photograph does not contain those magenta marks. These examples require
registered marker/RGB channels and externally known capture orientation; they
do not demonstrate a newly captured physical projector or one-shot UV/NIR camera.

The RGB previews preserve aspect ratio and have a maximum side of 1,000 pixels.
The unchanged, unmarked previews remain available:
[`00001`](00001-original.png), [`00023`](00023-original.png),
[`00016`](00016-original.png) and [`00041`](00041-original.png).
The full-page scan and U-Net PNGs are byte-for-byte copies of saved 881 × 601
outputs. Their stored resolution has not been changed for the gallery.

## Page coverage

The former examples showed an interior crop. The current middle column includes
the complete observed page. In `00001`, the title “NED WAYBURN—AN INSPIRATION”,
line endings and bottom page number `27` remain visible in both scan columns.
The illumination stage does not move the pixels or modify the backward map.

| Example | Full-page map p95, native source pixels | Observed and annotated paper-footprint coverage |
| --- | --- | --- |
| `00001` | 0.5040 px | 100% |
| `00023` | 0.5017 px | 100% |
| `00016` | 0.4678 px | 100% |
| `00041` | 0.4934 px | 100% |

Map errors are sampled at all 881 × 601 output positions and are conditional on
accepted valid maps. Footprint coverage measures the source-image area enclosed
by the mapped boundary. It does not measure readability. The historical OCR
values for the former interior crop remain labeled separately in the provenance.

## Illumination and remaining defects

The right column uses a trained 391,443-parameter U-Net with an observed-paper
illumination prior. Its predicted field supplies bounded linear-RGB gains; it
has no RGB content output. The geometric scan stays unchanged, and the saved
gains reproduce every corrected uint8 pixel exactly.

| Example | RGB reference error, raw → U-Net | Visible limitation after correction |
| --- | --- | --- |
| `00001` | 0.23147 → 0.00882 | OCR disagreement increases despite a whiter background |
| `00023` | 0.30751 → 0.00514 | Faint background variation remains |
| `00016` | 0.28762 → 0.01938 | Narrow dark creases still cross small contents entries |
| `00041` | 0.34175 → 0.01501 | Blue-gray cast and hard shadow edges remain near folds |

RGB errors use the compositing-derived reference described in the
[illumination report](../illumination.md). They are not absolute physical albedo
measurements. The U-Net has slightly higher aggregate benchmark RGB error than
the classical baseline, and neither method guarantees improved ink color or OCR.

The examples were selected for illustration after evaluation. The complete-page
mapper and illumination model were developed using the existing validation
split. Results on these already-consumed benchmark cases are post-hoc
regressions, not independent unseen-test measurements.

[provenance.json](provenance.json) records source and output hashes, detected
point counts, decoded reference IDs, model hashes, per-case measurements and
historical-interior values. The [full-page report](../full-page.md) and
[illumination report](../illumination.md) include aggregate results, denominators,
rejections and reproduction steps. The older frozen reports, cropped scan
artifacts and research archive are preserved.

## Source and rights

- [UVDoc dataset repository](https://github.com/tanguymagne/UVDoc-Dataset)
- [UVDoc project](https://igl.ethz.ch/projects/uvdoc/)

The project code license does not automatically license the source document
textures. These selected benchmark illustrations retain their dataset provenance;
consult the upstream dataset and source-document terms before redistribution.
