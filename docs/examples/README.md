# README example sources

These examples come from the completed, frozen UVDoc-derived-marker evaluation.
They illustrate the final INT8 `graph-dense-bilinear` output. No model, threshold
or renderer changed when the cases were selected for the README.

## Image provenance

- Dataset: [UVDoc project](https://igl.ethz.ch/projects/uvdoc/) and
  [dataset repository](https://github.com/tanguymagne/UVDoc-Dataset).
- Original inputs: `UVDoc_benchmark/img/00001.png`, `00023.png`, `00016.png` and
  `00041.png` from the public benchmark archive.
- Input previews: aspect-preserving thumbnails, at most 1000 pixels on either
  side, saved as PNG. No crop, contrast adjustment or color correction is applied.
- Scan images: byte-identical copies of the frozen 801 × 541 output PNGs from
  `heldout-text/images/ID/graph-dense-bilinear.png`.
- Detailed paths, dimensions, source/display SHA-256 values and report hashes:
  [provenance.json](provenance.json).

The displayed RGB inputs are the document pixels to resample. The system also
requires its separately rendered hierarchical marker exposure. These are
UVDoc-derived research examples, not RGB-only inference or newly captured
one-shot UV/NIR hardware results. The output is the interior material rectangle;
page margins and some edge content are outside that rectangle.

## Selected cases

| ID | Visual category | Native map p95 | Digital OCR disagreement |
| --- | --- | --- | --- |
| `00001` | Good: folded page | 0.210 px | 1.31% |
| `00023` | Good: curved page | 0.221 px | 1.76% |
| `00016` | Bad: crumple shadows and small text | 0.333 px | 95.99% |
| `00041` | Bad: uneven lighting | 0.325 px | 56.09% |

The map measurements sample the frozen 321 × 217 evaluation grid and use native
source pixels. The displayed scans come from the separate 801 × 541 text
assessment. OCR disagreement compares pinned Tesseract output with OCR of the
nominal digital-texture reference; it is not human-transcript CER. The weak
examples pass geometry checks while retaining substantial lighting and text
readability problems. They are not labeled as failed lattice reconstruction.

The four examples were chosen after evaluation to show different visual outcomes.
They are not an unbiased sample of the test distribution; aggregate measurements
remain in [the full results report](../results.md).

## Attribution and artifact scope

UVDoc benchmark media and the underlying source-document rights remain with their
respective owners. The capture-code MIT license does not establish a blanket
license for these images or their source textures. These display copies retain
UVDoc attribution; no broader redistribution license is asserted.

The previously produced `flatscan-research-v2.zip` archive is unchanged and
continues to exclude original dataset media. These README illustrations are a
later documentation addition, outside the frozen model/evaluation assets.
