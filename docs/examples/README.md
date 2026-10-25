# Original photographs and complete-page scans

The main README shows two visually good and two visually weak results from the
UVDoc-derived marker track. Original photographs are on the left; complete-page
INT8 scans are on the right. The weak examples retain shadows and low contrast.

The source photographs are UVDoc benchmark RGB images. Their aspect-preserving
previews have a maximum side of 1,000 pixels. The full-page scan PNGs are
byte-for-byte copies of saved 881 × 601 outputs; they have no display resize,
contrast change, sharpening, inpainting or generated content.

The separate marker exposure is rendered from held-out UVDoc geometry using
training-only dot appearance. It is not visible in the original-RGB previews.
The demonstrated pipeline still requires registered marker/RGB channels and
known capture orientation.

## Coverage correction

The former examples showed an interior crop. The replacements include the whole
observed page. In `00001`, the title “NED WAYBURN—AN INSPIRATION”, the line endings
and the bottom page number `27` are visible. Previously evaluated interior
pixels remain unchanged; the new output adds source-image content around them.

The mapper was developed on the existing validation split. These examples come
from a separately reported regression on the already-consumed benchmark. They
were selected for illustration and do not describe an unbiased quality sample.

| Example | Full-page map p95, native source pixels | Observed and annotated paper-footprint coverage |
| --- | --- | --- |
| `00001` | 0.5040 px | 100% |
| `00023` | 0.5017 px | 100% |
| `00016` | 0.4678 px | 100% |
| `00041` | 0.4934 px | 100% |

Map errors are sampled at all 881 × 601 output positions and are conditional on
accepted valid maps. Footprint coverage measures the source-image area enclosed
by the mapped boundary. It does not measure readability. The historical OCR
values for the former interior crop do not apply to these replacement images.

[provenance.json](provenance.json) records original and scan hashes, output paths,
per-case map measurements and the explicitly labeled historical-interior values.
[The full-page report](../full-page.md) includes aggregate results and rejections.
The old frozen reports, cropped scan artifacts and research archive are preserved.

## Source and rights

- [UVDoc dataset repository](https://github.com/tanguymagne/UVDoc-Dataset)
- [UVDoc project](https://igl.ethz.ch/projects/uvdoc/)

The project code license does not automatically license the source document
textures. These selected benchmark illustrations retain their dataset provenance;
consult the upstream dataset and source-document terms before redistribution.
