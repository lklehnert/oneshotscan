# Complete-page restoration

The default `infer-uvdoc` output now includes the complete visible paper boundary.
The earlier implementation mapped an interior marker rectangle onto the whole
output image. Its nominal bounds were rows 4–84 of 0–88 and columns 3–57 of 0–60.
That removed about 4.5% of the page height at each end and 5% of the width on each
side. Titles, line endings and page numbers could fall outside the result.

The four [README examples](../README.md#visual-examples) now use complete-page
outputs. In `00001`, the title “NED WAYBURN—AN INSPIRATION”, complete line endings
and bottom page number `27` are visible. The original photograph previews are
unchanged. The scan PNGs are byte-for-byte copies of saved INT8 results, with
hashes in [the example provenance](examples/provenance.json).

Optional [U-Net illumination correction](illumination.md) is applied afterward
and saved separately. The geometry and coverage measurements below describe
the scan before that correction.

## Mapping and boundary observations

The CNN and its weights are unchanged. The page-extent correction uses the
existing referenced marker graph and the native marker-channel image:

1. Fit the same interior grid as before and hold its coordinates fixed.
2. Fit the surrounding grid from independently referenced markers near all four
   sides. The unobserved outer grid coordinates provide an initial boundary
   estimate. They are not treated as detected dots.
3. Extract the paper silhouette from the marker pixels. Match observed contour
   turns to the four estimated corners and retain each complete boundary arc.
4. Map the full nominal range, rows 0–88 and columns 0–60. Curved boundary
   corrections stay within the outermost row or column of grid cells.
5. Check cell orientation, overlap, boundary coverage and protection of usable
   interior cells. Resample the registered original RGB through the saved map.

A one-source-pixel outward silhouette guard covers segmentation uncertainty.
It can retain a thin background rim. It does not invent missing document
content. Boundary estimation receives no annotation coordinates or segmentation
masks. Evaluation annotations are loaded after restoration for scoring.

The default output is 881 × 601 pixels. This retains the previous sampling
density: its interior slice `[40:841, 30:571]` corresponds to the former
801 × 541 output. Every accepted scan in the evaluations below preserved the
interior fitted coordinates, backward map, validity mask and RGB pixels exactly.
An independent resampling audit also matched every saved CLI output pixel for
`00001`.

## Failures are explicit

A full-page scan requires a complete observed outline and sufficient referenced
markers near every side. A page touching the camera frame is rejected because
content beyond that frame is unavailable. Empty silhouettes, ambiguous boundary
ordering, folded boundary cells and collars that overlap previously usable
interior cells also cause rejection. The CLI does not silently fall back to an
interior crop.

A prototype extension preserved interior coordinates but invalidated additional
interior pixels in development capture `08_00015_1`. The final implementation
rejects that unsafe collar. The earlier prototype report and its failed
interior-mask audit remain in `artifacts/full-page-development-v1/`.

The silhouette extractor is specific to the demonstrated UVDoc-derived marker
channel. These results do not establish segmentation quality for arbitrary RGB
photographs. Registered marker/RGB exposures and externally known capture
orientation remain required. Occluded or out-of-frame text cannot be recovered
from the original image.

## Validation

Both evaluations use unchanged cached float and INT8 detector/graph predictions.
The full-page mapper receives only those predictions and native marker pixels.
The 50-case benchmark had already been consumed before this correction; its
results below are post-fix regressions, not a new unseen-test measurement.
The earlier frozen cropped results and source archive remain unchanged.

| INT8 measurement | Development: 126 captures | Consumed benchmark: 50 captures |
| --- | --- | --- |
| Accepted complete-page scans | 119 / 126 | 49 / 50 |
| Minimum observed-paper footprint coverage, accepted scans | 100% | 100% |
| Minimum annotation footprint coverage, scored afterward | 100% | 100% |
| Pooled full-page map p95, native source pixels | 0.5034 px | 0.5092 px |
| Pooled added-margin map p95, native source pixels | 0.7511 px | 0.7919 px |
| All-reference map recall within 1 native pixel, rejections included | 93.4866% | 96.9291% |
| Interior coordinates, masks and RGB pixels exactly preserved | All accepted scans | All accepted scans |

Map errors include the added margins and are sampled at all 881 × 601 output
positions. Their p95 values are conditional on valid accepted maps. The
all-reference recall includes rejected captures as misses. Footprint coverage
measures the source-image area enclosed by the mapped page boundary; it is
separate from mapping accuracy and OCR readability.

Float inference accepted 120 / 126 development captures and 49 / 50 benchmark
captures. Paired full-page float/INT8 map drift had p95 / maximum values of
0.0022 / 2.2361 native pixels on development and 0.0025 / 3.1623 native pixels on
the consumed benchmark. These measurements use the complete 881 × 601 maps.
They leave the previously reported standalone CNN drift failure unchanged.

Development INT8 rejections were six captures with insufficient referenced
interior markers and the overlapping collar in `08_00015_1`. Benchmark capture
`00012` was rejected by the boundary-cell validity check in both runtimes.
The failure remains visible in the report; no cropped substitute is counted as
a successful full-page scan.

The full-page follow-up did not retrain the model. Doc3D assets were unavailable;
all evaluated geometries and model-training data here come from UVDoc. Aggregate
OCR disagreement, Android latency and new physical spectral captures were not
measured in this correction. A bounded OCR check found the title words in
`00001`; its page number was verified visually because full-page Tesseract did
not return that footer.

Machine-readable summaries, rejection reasons and evidence hashes are in
[full-page-results.json](full-page-results.json). Detailed reports are stored in:

- `artifacts/full-page-development-v2/report.json`
- `artifacts/full-page-benchmark-regression-v2/report.json`
- `artifacts/full-page-cli-00001-v2/source-pixel-audit.json`

## Run a complete-page scan

Use the same registered marker/RGB capture profile described in the main README.
The page extent and 881 × 601 dimensions are defaults; they are explicit here:

```bash
PYTHONPATH=src .venv/bin/python -m oneshotscan infer-uvdoc \
    --checkpoint artifacts/uvdoc-research-freeze-v2/detector.pt \
    --tflite artifacts/uvdoc-research-freeze-v2/detector.int8.tflite \
    --image capture/markers.png --source capture/original-rgb.png \
    --canonical-orientation --reference-mode coded --constrain-references \
    --centroid-mode components --direction-mode macro-tps \
    --input-frame uvdoc-canvas --extent page --width 601 --height 881 \
    --filter bilinear --output artifacts/capture-full-page
```

The `restored.png`, validity mask and saved backward map retain their existing
file formats. `diagnostics.json` records the extent, nominal bounds, observed
paper coverage and boundary checks. RGB and marker inputs must have registered
dimensions and unchanged page pose.

For an explicit reproduction of the former interior extent, use
`--extent interior --width 541 --height 801`. The old frozen evaluation,
qualification and profiling paths select this extent explicitly. Reproduce the
original freeze with its archived source; the current source includes the
full-page change and therefore has different source hashes.

## Reproduce the regression

The following commands require the existing UVDoc-derived data and cached
predictions. Each output directory must be new.

```bash
PYTHONPATH=src .venv/bin/python scripts/evaluate_page_extent.py \
    --manifest data/uvdoc-hierarchical-crop-validation-512/manifest.json \
    --predictions-int8 artifacts/uvdoc-hierarchical-pyramid-native-12000/detection-crop-canvas-validation-int8 \
    --predictions-float artifacts/uvdoc-hierarchical-pyramid-native-12000/detection-crop-canvas-validation-float \
    --output artifacts/full-page-development-repeat

PYTHONPATH=src .venv/bin/python scripts/evaluate_page_extent.py \
    --manifest data/uvdoc-benchmark-derived-v2/manifest.json \
    --predictions-int8 artifacts/uvdoc-research-freeze-v2/heldout-detection-int8 \
    --predictions-float artifacts/uvdoc-research-freeze-v2/heldout-detection-float \
    --split test --allow-regression \
    --save-id 00001 --save-id 00023 --save-id 00016 --save-id 00041 \
    --output artifacts/full-page-benchmark-repeat
```

`--allow-regression` acknowledges reuse of the consumed benchmark. The script
checks exact interior images and source-pixel resampling, then scores the full
page and added margins against annotations. Regression tests also cover content
on all four sides, curved boundaries between grid nodes, folds, camera-frame
truncation, empty boundary evidence, collar overlap and the production CLI.

The final full suite passed 348 tests, with four CUDA-only skips in the CPU
evaluation runtime. Black checked 99 Python files; the modified source was also
reviewed for grouping and readable control flow.
