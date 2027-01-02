# Compare scans

Run these checks from the repository root in the [training environment](training.md).
Use a new output directory for each run. The benchmark scans on one CPU
thread per job with a 900-pixel long edge.

## Compare two builds

To isolate a code change, give both builds the same model files.
Adjust the executable paths below to match your builds.

```bash
python tools/benchmark-folds.py --generated 288 --seed 79301157 \
  --scanner ./baseline/oneshotscan --scanner-models .build/models \
  --comparison-scanner ./candidate/oneshotscan --comparison-models .build/models \
  --output /tmp/oneshotscan-geometry-comparison
```

Omit both model flags to compare the models packaged in the executables.
With external models the CLI skips the [second mask](training.md#foreground-mask)
unless explicitly enabled.

Read `summary.json` in the output directory.

1. Check `comparison.scan_availability`. It counts pages scanned by both
   builds, by one build alone or by neither.
2. Check `comparison.aggregate` for errors on paired pages. `delta` is the
   candidate value minus the baseline. For error metrics, a negative delta
   means less error. Compare the median, 90th percentile and maximum to
   find regressions that the mean can hide.
3. Use `comparison.by_factor` to narrow results by fold, camera, paper
   format, layout, background or resolution. Open `loss.csv` for individual
   pages and failures.

For a quick check of a single build, run the ten fixed cases, including
flat and rounded controls.

```sh
python tools/benchmark-folds.py --scanner ./oneshotscan \
  --geometry-stages --output /tmp/oneshotscan-stages
```

`--geometry-stages` scores the [intermediate grids](diagnostics.md#intermediate-grids)
of the baseline. From the boundary stage onward, a comparison requires the
input outline to pass the contour checks. To test a different set of pages,
add `--generated 32 --seed 202311` and optionally
`--synthetic-config profile.json`.

## Read the measurements

The benchmark knows the flat page and where it appears in the source
photo. It compares the scanner's grid to this reference.

| Metric in `summary.json` | What it measures |
| --- | --- |
| `rms_px` | Position error in source pixels over the central 90% of each dimension |
| `near_fold_rms_px` | Position error within 4% of a crease in normalized page coordinates |
| `fold_bend_rms_px` | Change in displacement across a 5% span centered on a crease. Excludes intersections and edges. A uniform shift or shear cancels out. |
| `outer_border_rms_px` | Position error at the page border |
| `outer_background_fraction` | Fraction of border samples almost entirely outside the generated paper mask |
| `chart_row_tilt_rms_800` | Tilt of horizontal lines on the flat page after scanning |
| `chart_row_bend_rms_800` | Bending of those lines |
| `chart_row_spacing_rms_800` | Uneven spacing along each line after allowing for its overall scale and offset |
| `chart_column_drift_rms_800` | Sideways scatter around the mean position of each vertical line |
| `aspect_log_error` | Absolute natural log of the rendered aspect ratio divided by the reference ratio. A value of 0.01 is about 1% error. |

The four `_800` metrics use pixels at an 800-pixel long edge. They require
85% coverage across the page and 75% along each included line.
`chart_inverse_coverage` reports the fraction of points located in the scan.

`final_to_render` compares proportions before and after the output size
adjustment on the same grid. Older records without `projected_hw` still
contribute to the overall comparison.

### Contours

Each side has a root mean square (RMS) distance between corresponding points.
Use these measurements to distinguish a misplaced boundary from a shift
along a correctly placed edge.

- `edge_shape_rms_px` measures distance to the nearest segment on the other
  outline in both directions.
- `edge_along_rms_px` measures the offset along the reference edge after
  projecting the scanned points onto it.
- `corner_error_px` gives the offset at each corner.

## Test the crease detector

The experimental CPU detector learns from generated pages. It selects a
threshold on the validation split and scores a separate test split. See
`metrics.json` for matches within three pixels at a 384-pixel long edge and
false alarms on pages without sharp creases.

```sh
python tools/crease-detector.py train --output /tmp/crease-model \
  --seed 202311 --samples 80 --held-out 20
python tools/crease-detector.py predict --model /tmp/crease-model/crease.xml \
  --image docs/examples/accordion-folded-printout-input.jpg \
  --output /tmp/accordion-crease.png
```

Scan the same photo to get its grid, then trace candidate lines in the heatmap.

```sh
./oneshotscan docs/examples/accordion-folded-printout-input.jpg \
  -o /tmp/accordion-base.pdf --artifacts /tmp/accordion-base
python tools/crease-detector.py trace --heatmap /tmp/accordion-crease.png \
  --artifacts /tmp/accordion-base --output /tmp/accordion-folds.json
```

The tracer looks for straight or inclined lines that the heatmap supports
across the page. It also checks the raw scan for changes in light or a bend
near the endpoints. Inspect `/tmp/accordion-folds.json` against the photo.
If it contains lines, [review them in the scanner](diagnostics.md#review-detected-folds).

```sh
./oneshotscan docs/examples/accordion-folded-printout-input.jpg \
  --detected-fold-lines /tmp/accordion-folds.json \
  -o /tmp/accordion-reviewed.pdf --artifacts /tmp/accordion-reviewed
```

### Measure the effect of detected folds

```sh
python tools/benchmark-folds.py --scanner ./oneshotscan \
  --scanner-models .build/models --crease-model /tmp/crease-model/crease.xml \
  --generated 16 --seed 202311 --output /tmp/crease-benchmark --jobs 2
```

The tracer and benchmark default to `--threshold 0.85`. To test the
threshold chosen during training, pass the value of
`threshold_from_validation` in `metrics.json` to both commands.

The report compares the normal scan, reviewed detections and known crease
locations supplied directly to the mesh fit. Some reference folds cannot
join opposite edges. Add `--review-reference` to pass the known locations
through the same review as the detector output. Both approaches must
estimate where each crease belongs on the flat page.

- `aggregate` includes errors in locating the page. Missing or rejected
  proposals use the normal scan. Failed baseline scans count toward
  `baseline_failures` and drop out of the averages.
- `contour_qualified_fold_variants` compares only pairs with the same input
  grid and a baseline outline close to the reference. It uses
  `before-supplied-folds.npy` and lists the reasons for excluded pairs.
- On generated pages, `fold_chart` gives displacement perpendicular to
  the true crease in normalized page coordinates. Match counts include
  points located within one source pixel.
- Omit `--generated` to measure the fixed cases. The report compares crease
  positions before and after a piecewise linear adjustment that aligns the
  folds and fixes the page edges.

## Geometry study, December 2026

This study replayed saved grids. The table compares the print direction
stage with a flat-sheet fit where possible, or with baseline and spacing
corrections elsewhere. Values are mean errors per page in pixels at an
800-pixel long edge. Lower values mean less error.


| Series | Qualified | Row scatter | Spacing error | Column drift |
| --- | ---: | ---: | ---: | ---: |
| Mixed test, seed 736921 | 539 / 768 | 3.121 → 2.681 | 3.121 → 2.946 | 4.737 → 4.403 |
| Flat test, seed 203189 | 266 / 320 | 2.510 → 0.926 | 1.396 → 0.565 | 3.087 → 1.198 |

A page qualified when paper overlap (intersection over union) reached
0.97 and the bidirectional 95th-percentile distance on each edge stayed
within 1.5% of the photo's long side at the boundary, paragraph and direction
stages. Counts include qualified pages where the scanner made no correction.

Row and column scatter used 35 × 35 points over the central 90%. Row scatter
includes tilt. Spacing used `chart_row_spacing_rms_800`. Synthetic photos
had long edges of 500–1392 pixels and reference grids of 133 × 91 points.
The mixed set covered the six default fold families and both rigid accordion
variants. The table correction was tested on synthetic forms and measured pages.

- On 166 mixed pages, row scatter fell by more than 0.15 pixels. It rose by
  more than 0.15 on four pages, with a maximum increase of 0.91. No flat
  or measured page regressed by more than 0.15 on any of the three metrics.
- A separate CLI run (seed 9114382) predated the final crop and table checks.
  Of 240 cases, 181 qualified from boundary to final grid. Mean row scatter
  fell from 3.338 after paragraph fitting to 2.717 at the final grid.
  On the 166 qualifying grids without a flat-sheet fit, the additional
  ruling estimate reduced mean absolute log aspect error from 0.07113 to
  0.06907. Six improved by more than 0.02 and one worsened by more than 0.02.
- Two experiments stayed out of the default scanner. Local 3D displacement
  increased scatter on measured surfaces. A learned edge adjustment recovered
  14 mixed contours but added over two percentage points of background to
  the rim on five previously valid pages.
