# Closed-drawing incidence reconstruction

This fully heuristic scanner uses the topology of closed figure and table borders.
It detects a page from RGB with an automatically seeded watershed, estimates a
projective chart from four corner regions, and traces closed ink contours inside
that chart. A candidate drawing must have four corner regions and alternating
predominantly horizontal and vertical curved sides. The detector can reject a
circle even when its bounding rectangle has four corners.

Each accepted side constrains one coordinate to be constant on the flattened
page. The coordinate value is an unknown in the fit. Corner intersections connect
the side constraints, while the detected outer page boundary supplies the four
normalization values. A regularized least-squares solve reconstructs a forward
paper-coordinate chart. Numerical inversion of that chart supplies the sampling
map. The model assumes neither equal row spacing nor known drawing dimensions.
It has no font bank, learned weights or geometry-model initialization.
First- and second-difference penalties control departures from the initial
projective chart. Corner anchors constrain corner neighborhoods; normal-boundary
observations start farther along each edge. The numerical inverse rejects
foldovers and unsupported queries.

The aspect estimate uses opposite projected corner-edge lengths. This leaves a
weakly constrained global scale ratio under perspective. The experiment must
report aspect error as well as mapping error. Incorrectly detected rectangles,
missing internal drawings and inaccurate watershed boundaries can all cause
failures. A capture without accepted ink cycles still enters the native evaluation
with its boundary-only reconstruction. Failed inversion rejects the capture.

The tests check coordinate-basis interpolation, inverse-map accuracy, free line
levels, source-pixel replay and inference with ML runtime imports blocked. The
full trial uses all 126 native development captures, including rejection and
unsupported-point penalties. The three saved examples are `08_00010_1`,
`08_00018_1` and `10_00041_1`. Each scan resamples the original photograph and uses
the existing classical illumination correction.

[Revisiting Document Image Dewarping by Grid Regularization](https://arxiv.org/abs/2203.16850)
uses learned boundary and text-line detectors followed by constrained grid fitting.
The authors' [repository](https://github.com/XiangWeiJiang/Document_Geometry_Dewarping)
lists Doc3D, DTD and PubLayNet-related inputs. This experiment implements its own
closed-drawing observations and solver. It imports no code, detector weights or
training data from that project. Its measurements use this repository's native
coordinate protocol, so they cannot be compared directly with the paper's OCR
or DocUNet image-quality scores.
