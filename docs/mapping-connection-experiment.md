# Mapping-connection experiment

The RGB mapping-connection scanner and its coordinate-regression control both
failed the native-pixel accuracy target on the fixed 126-capture development
protocol. Both returned 126 scans and replayed the source pixels exactly.
Unsupported scoring sites remain in the error distributions.

| Configuration | Accepted / total | Median, source px | p95, source px |
| --- | ---: | ---: | ---: |
| Mapping connection | 126 / 126 | 14.2721 | 44.5122 |
| Coordinate control | 126 / 126 | 10.8942 | 26.8329 |

The target is below 1 pixel median and 2 pixels p95 in native source-photo
coordinates. The repeatedly used development split does not establish
unseen-data generalization. Exact scores, resources and report hashes are in
[mapping-connection-results.json](mapping-connection-results.json).

## Formulation and control

The connection model predicts six coefficients at each node of a 33 × 25
material-coordinate grid. These coefficients relate the second derivatives of
the backward map to its first derivatives: `H_ij(g) = J(g) Γ_ij`.
A sparse least-squares solve reconstructs the source-coordinate map, with three
predicted source positions fixing its affine placement. A separate head predicts
page aspect ratio. Orientation selection and source-pixel sampling use the
resulting map. Inference receives only the ordinary RGB photograph.

An affine change of source coordinates leaves the ideal coefficients unchanged.
This property motivated the experiment: perhaps learning local changes in
mapping derivatives would be easier than learning absolute positions. The
coefficients describe the two-dimensional mapping; the method does not recover
a physical three-dimensional surface connection. The earlier differential-map
trial predicted first derivatives and used dense anchors. This trial changes
the derivative representation and integration equations within the broader
learned-mapping family. Its negative result does not establish a fresh solution
to the scanner problem.

Both models started from the same randomly initialized image features, used the
same two-view cache and per-step capture schedule, and trained for 50,000 steps
with batch size four and 512-pixel inputs. Training covered 2,111 capture IDs:
1,337 Doc3D and 774 UVDoc. The matched expanded Doc3D preparation applied a
black-background filter. A later [input audit](native-information-audit.md)
found three entries with recorded black-background fractions at or above 0.5.
This historical corpus fails the current nonblack-background requirement.
The validation captures remain disjoint from training. Neither model contains
the earlier frozen coarse mapper.

The coordinate control directly predicts source positions. Its output head,
objective and parameter count differ from the connection model, so this is a
data- and feature-initialization-matched comparison, without parameter-count
matching. The control is not counted as another independent architecture.

| Measurement | Connection | Coordinate control |
| --- | ---: | ---: |
| Parameters | 5,250,717 | 3,557,817 |
| Training GPU | RTX 3070 | RTX 2080 |
| Recorded training segment | 402.34 s | 855.92 s |
| Peak allocated CUDA memory | 363,571,200 bytes | 366,159,872 bytes |
| Peak process RAM | 4,998,348,800 bytes | 5,030,273,024 bytes |
| Geometry time, median / p95 | 325.20 / 595.90 ms | 474.72 / 826.23 ms |

The different GPUs prevent a hardware-matched speed comparison. These timings
also do not qualify either model for mobile deployment.

## Fold, margin and aspect errors

Annotation-derived regions are assigned after inference. Fold regions use a
normal turn of at least 10 degrees; margins cover five percent per page edge.
The mapping scores pool material-lattice points and retain failure penalties.

| Region or quantity | Connection, median / p95 | Coordinate control, median / p95 |
| --- | ---: | ---: |
| Fold mapping error, source px | 19.7925 / 55.1803 | 15.3975 / 38.1758 |
| Margin mapping error, source px | 14.7196 / 50.4064 | 11.6768 / 27.0285 |
| Relative aspect error | 0.10264 / 0.29709 | 0.10883 / 0.26319 |

Both the interior geometry and full-page placement remain inaccurate. Accepting
all captures does not demonstrate that every visible page edge was recovered
correctly.

## Post-inference component replacements

A separate diagnostic replaces the connection field or the three placement
anchors with annotation-derived values. RGB predictions are completed before
annotations enter these replacements. All 126 captures and scoring sites are
retained. These raw-map measurements omit the final scanner orientation and
resampling stages and cannot qualify scanner accuracy.

| Connection field | Placement anchors | Median, source px | p95, source px |
| --- | --- | ---: | ---: |
| Predicted | Predicted | 14.2722 | 44.5124 |
| Annotation | Predicted | 6.8235 | 16.1427 |
| Predicted | Annotation | 12.6466 | 44.2423 |
| Annotation | Annotation | 0.1538 | 0.6446 |

Replacing either component leaves substantial error in the other predicted
component. Supplying both annotations measures a representation floor. It
does not show that RGB inference can reach that floor or that another approach
cannot. The [complete diagnostic report](data/mapping-connection-study-v1/component-decomposition.json)
records the replacements and their support.

The first diagnostic attempt failed before its first capture record because it
interpreted composition metadata as XYZ geometry. The corrected implementation
uses the XY corner-rotation convention directly. A regression test exercises the
126-entry lifecycle with metadata in the fourth composition return value. The
failed output and source snapshot were preserved separately.

## The same three native photographs

The [comparison gallery](examples/mapping-connection-native-v1/gallery.md) places
raw inputs first, cases in columns and configurations in rows. Stored PNGs keep
the completed evaluations' native dimensions. The curled portrait is
`08_00010_1`, the deep fold is `08_00018_1`, and the landscape page is
`10_00041_1`.

The saved scans retain bowing, shear and fold errors. The connection scan of the
deep fold also includes background above the page. The coordinate control has
lower mapping error on that case while retaining visible distortion. Neither
row is a successful full-page scan at the required accuracy.

[Stage diagnostics](examples/mapping-connection-native-v1/diagnostics.md) link
source sampling points and density, geometry-only scans, illumination displays,
corrected scans and raw arrays. The cue-density images are empty because these
models emit no source-cue locations. They have no learned heatmap or
query-selection stage. Illumination PNGs are display-clipped; the NPZ files preserve the original
floating-point fields and selected predicted geometry arrays. Correction uses
multiplicative gains on source samples and generates no replacement content.

Earlier [native galleries](architecture-comparison.md) remain available. The
separate [single-object symmetry screen](symmetry-cue-experiment.md) reports a
negative fine-scale heuristic-cue test; it supplies no complete scanner mapping.
