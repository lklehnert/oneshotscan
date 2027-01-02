# Inspect a scan

Run the [CLI](README.md#build-the-scanner) from the repository root.
Choose a new directory for `--artifacts` each time.

```sh
./oneshotscan docs/examples/creased-paper-input.jpg -o page.pdf \
  --artifacts page-details --geometry-stages
```

Open `page-details/scan.png` and `page-details/corrected.png` side by side.
Both show the same page after straightening. Only the second includes
lighting correction and edge cleanup.

| Problem | Where to look |
| --- | --- |
| Missing margin or a second sheet in the scan | [Page edges](#page-edges) |
| Bent text, uneven spacing or a distorted table | [Text and lines](#text-and-lines) |
| A sharp crease through the page | [Fold lines](#fold-lines) |
| Shadows, washed-out print or a colored border | [Lighting and cleanup](#lighting-and-cleanup) |
| Wrong proportions | [Output dimensions](#output-dimensions) |

`pipeline.json` records the inference device, rotation, dimensions, decisions
and pixel counts. Some fields appear only when a correction applies.

## Page edges

MBD estimates which pixels belong to the paper. UVDoc maps points on the
flat page back to the photo. The scanner compares that outline with visible
edges. It can trim background, recover a clipped margin or follow a curved
side when the color change persists along the edge.

With two light sheets, the scanner can infer a straight edge from its
visible ends. With a curved edge it falls back to the predicted outline
where the contrast is weak. On dark backgrounds, matching protrusions on
opposite sides can mark the ends of a fold.

| Field in `pipeline.json` | What changed |
| --- | --- |
| `boundary_refinement_used` | The scanner adjusted the paper boundary. |
| `alternate_crop_selected` | A second mask produced a smaller crop with stronger edges and preserved any accordion correction. |
| `crease_refinement_used` | The scanner adjusted the grid around a sharp fold. |
| `source_folds_xy` | The scanner located the two folds of an accordion in the photo. |

The scanner can try a [second mask](training.md#foreground-mask) when
the first outline has weak support and most of the new mask lies inside it.
Supplying fold lines disables this crop check.

## Text and lines

Compare the [intermediate grids](#intermediate-grids) to find the first
stage where the lines change.

- **Paragraphs.** Long rows guide baseline alignment. `paragraph_spacing`
  lists the rows and strips used to adjust spacing and margins.
- **Flat pages.** If perspective and radial lens distortion explain all four
  edges, `flat_sheet` records the lens coefficient, support and error per
  edge. The scanner skips further print fitting. Supplied fold lines and
  detected folded panels take precedence.
- **Row direction.** On a 1,136-pixel preview the scanner estimates slopes
  across each row. It tries a second fit that limits drift across gaps.
  Both fix the corners and the top and bottom edges. Points on the sides
  can slide along the edges.
- **Baselines.** `print_baselines` records adjustments based on tracked
  text lines. Repeated characters help estimate horizontal stretch.
  The scanner checks alignment between columns and rechecks paragraph
  spacing and margins on a second preview.
- **Forms.** When text is sparse, the scanner follows the edges of printed
  panels and rules. Three nearby rules must agree before it corrects local
  shear. Three overlapping rules can correct residual waves while keeping
  the outline fixed.

For `print_directions`, a separate detector must match at least six rows.
At least three must change measurably and two must straighten. An increase
in scatter above 0.20 preview pixels on any row rules out the change.
The report gives counts and mean scatter on affected rows at a 1,200-pixel
long edge.

For ruled tables the scanner looks for four rows with similar endpoints,
including three wide rows, plus columns that cross them. Short steep
tracks can come from barcodes. `filtered_bars` counts those removed.
Column adjustments require consistent displacement across the table.
Character width estimates require six text tracks, excluding table rules.

## Fold lines

The scanner checks whether a sharp bend fits printed lines better than a
smooth curve. Three separated traces must agree on the location. Repeated
letters on either side can reveal compressed text or a shift in the baseline.
The scanner checks separate rows before changing stroke width, height or
slant. Alignment stops at gaps between columns.

### Supply measured folds

Use `--fold-lines folds.json` for creases you have checked on the photo.
Coordinates are pixels after EXIF orientation and before `--rotate`.
This example shows the file format for one crease. Replace the three
points with coordinates from your photo.

```json
[
  [[120, 450], [640, 456], [1150, 463]]
]
```

- Supply 1–12 lines with 2–128 `[x, y]` points each.
- Join opposite edges. The scanner snaps nearby endpoints to the outline.
- Keep lines between the same two edges disjoint. Each line in one
  direction must cross each line in the other direction exactly once.

The scanner can preserve a straight inclined crease and adjust the widths
of neighboring panels. Otherwise it places the crease along shared grid
edges and fits each side separately. `supplied_folds` records the snapped
lines, `grid_rows`, `grid_columns` and `preserves_fold_angles`.
`text_aligned_near_folds` indicates that repeated rows supported a local
adjustment with the crease held fixed.

### Review detected folds

Use `--detected-fold-lines folds.json` for [experimental detector output](benchmarks.md#test-the-crease-detector).
Choose one fold option per scan. The scanner compares the same rows before
and after each proposed change. It can try individual lines or leave the
original grid in place. See `detected_fold_review` for the chosen method.

| Evidence | Possible correction |
| --- | --- |
| Printed rows near a crease, including a corner fold | Local text alignment |
| Crease across opposite edges | Refit the mesh or estimate two planar faces when the outline, proportions and print agree |
| Consistent edge measurements and a bend at one endpoint | Adjust the margin while keeping the interior fixed |
| Matching letters across a mostly horizontal fold | Adjust the two panel scales. Check glyph bounds or ink spread on other rows and keep the crease fixed. |
| Matching letters across neighboring panels | `joint panel scale` fits the panels together, keeping the page extent and point order fixed. |

## Lighting and cleanup

Check these files alongside `scan.png`. White pixels mark the relevant area.

| File | White pixels |
| --- | --- |
| `valid.png` | The grid samples pixels inside the photo. |
| `lighting-support.png` | The sample also falls on predicted paper. |
| `edge-cleanup.png` | The last pass removed background or corrected a lighting seam. |

The scanner estimates paper color in linear RGB, starting at exposed
margins. It excludes printed panels and pictures from the white reference.
If paper on both sides shows the same shadow, the scanner extends that
shadow estimate across the picture. It interpolates the rest.

At a verified fold, printed strokes can confirm that a darker area is
shaded paper. The scanner limits highlight gain, restores contrast in weak
strokes and filters color noise. The final pass checks thin borders against
the backing in the photo. It can transfer the lighting adjustment to a
strip of paper while keeping its texture. This pass keeps the page size.

`illumination.npy` stores the reciprocal of the applied gain before edge
cleanup (float32, H × W × 3). A value of 1 leaves the channel unchanged.
Larger values darken it. Omitting `--artifacts` saves 12 bytes per output
pixel and gives the same scan.

The estimate assumes mostly neutral paper with visible margins.
Edge-to-edge pictures, faint printed gradients and folds across illustrations
can distort it. Clipped highlights and hidden content are lost.

## Output dimensions

Compare `projected_hw` with `output_hw` in `pipeline.json`. Both list height
first. The scanner keeps the requested long edge and estimates the other
dimension from viewing angles and distances on the sheet.

A small page in the frame leaves the camera angle uncertain. Disagreement
between focal lengths, grid resolutions and a planar estimate reduces the
adjustment. On curved pages the scanner also tests 36 directions for
parallel straight lines on the surface. This estimate changes only the
dimensions, by at most 0.04 in log aspect ratio.

The renderer samples the original photo once. Where the image shrinks,
it averages a larger area to reduce moiré. It uses the center sample near
the boundary when extra samples would fall outside the paper or photo.
Large reductions can still produce aliasing.

## Intermediate grids

`backward-map.npy` stores the final grid (float64, H × W × 2). Each entry
is an `[x, y]` pixel center in the EXIF-oriented photo. The grid includes
the page endpoints. `grid_hw` gives its dimensions.

With either fold option, `before-supplied-folds.npy` stores the grid before
that step. Add `--geometry-stages` to save each grid for the selected crop.
Grid sizes can differ between stages.

| File | Last step |
| --- | --- |
| `stage-localized.npy` | Model inference and page location |
| `stage-text.npy` | First text or structure adjustment |
| `stage-boundary.npy` | Paper edges |
| `stage-surface.npy` | Folds and forms |
| `stage-row-alignment.npy` | Paragraph rows |
| `stage-paragraph.npy` | Spacing and margins |
| `stage-plane.npy` | Flat-sheet fit |
| `stage-directions.npy` | Print directions |
| `stage-baselines.npy` | Baselines, repeated print and paragraph alignment |

[Compare geometry across builds](benchmarks.md)
