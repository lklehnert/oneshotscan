# Geometry cue experiments

The full-page scanner accuracy target remains unmet: median mapping error below
1 pixel and p95 below 2 pixels in original source-photo coordinates across all
126 development captures, including rejected captures and unsupported points.

These experiments screen two new non-ML cues and introduce an untrained RGB
comparison model. Neither cue experiment produces a complete scanner mapping.
Their measurements cannot replace the full native-photo accuracy evaluation.

## Local texture regularity

A low-rank texture objective rewards patches whose rows or columns contain
similar patterns. The implementation removes slowly varying intensity, then
measures each patch's nuclear norm divided by its Frobenius norm. A second
statistic measures the coherence of image gradients. Both use classical image
operations and require no trained weights.

The screen starts with an annotation-derived rectification and aspect ratio.
It compares that reference against three smooth deformation fields, each with
two signs and four amplitudes. The four page boundaries stay fixed. Amplitude
is the maximum imposed displacement in native source-photo pixels, before
resampling to a 1,000-pixel-long-edge diagnostic image. Geometry annotations
are inputs to this sensitivity experiment; this is not RGB-only scanner
inference.

All 126 captures completed. Each amplitude has 756 candidate perturbations.
The comparison uses the same active patches in both images. A contrast guard
rejects candidates that lose more than 25% of the reference patch contrast or
lose texture support. The percentages below include only candidates that pass
that guard; the rejected counts remain in the report.

| Maximum displacement, source pixels | Guard passed | Guard rejected | Reference preferred by rank | Reference preferred by gradient coherence |
|---:|---:|---:|---:|---:|
| 0.5 | 752 | 4 | 54.5% | 51.9% |
| 2 | 736 | 20 | 63.7% | 49.0% |
| 8 | 589 | 167 | 81.8% | 49.6% |
| 32 | 270 | 486 | 92.6% | 41.1% |

The rank objective frequently prefers a perturbed map at the displacement
scales relevant to the accuracy target. Gradient coherence performs near
chance at those scales. This screen rejects both as primary fine-geometry
objectives in their current form.

Blank images, halved contrast, crop-and-resize, and Gaussian blur are separate
degeneracy controls. The contrast guard rejects all blank, halved-contrast and
crop-and-resize controls. A blur with sigma 1 passes the guard on one capture
and improves its rank score, exposing a remaining failure. A blur with sigma 3
passes on no capture. These results do not establish that every low-rank or
texture-based method will fail.

The complete candidate records and controls are in
[the texture report](fresh-cue-results/texture-rank-report.json).

## Repeated printed shapes

The second cue pipeline finds connected ink components in the RGB photograph.
It compares normalized shape descriptors, aligns candidate repetitions with
bidirectional affine ECC registration, and checks inverse consistency and
cycles among three occurrences. It uses no OCR, learned weights, glyph
dictionary or flat reference document. Match selection finishes before the
scorer reads geometry annotations.

The native probe uses the same three cases as the architecture gallery.
Coverage counts the 16 × 16 paper-space bins containing a selected motif
center. The outer-bin columns below refer to the outermost 1/16-width strips;
they are not the separate 5% margins used by the full scanner protocol.

| Case | Detected motifs | Registered pairs | Cycle-selected pairs | Page bins with selected cues | Outer-bin coverage on each side |
|---|---:|---:|---:|---:|---:|
| `08_00010_1` | 686 | 19 | 12 | 3.5% | 0% |
| `08_00018_1` | 1,500 | 190 | 119 | 18.0% | 0% |
| `10_00041_1` | 1,500 | 162 | 109 | 20.7% | 0% |

All cycle-selected pairs lie within annotation support. The p95 distance from
the full scoring lattice to the nearest selected cue is 250.8, 215.5 and
153.3 native source pixels, respectively. Sparse coverage leaves much of the
page unconstrained, including its margins.

A separate differential test compares each selected affine transformation
with the local Jacobians of the annotated mapping. Its probe offsets are
10 source pixels long. The resulting residuals measure local affine
consistency; they are not errors of a recovered full-page map.

| Case | Raw differential residual, median / p95 | Area-normalized differential residual, median / p95 |
|---|---:|---:|
| `08_00010_1` | 1.752 / 3.158 | 1.647 / 3.181 |
| `08_00018_1` | 1.455 / 4.024 | 1.268 / 4.017 |
| `10_00041_1` | 0.840 / 2.104 | 0.666 / 2.193 |

Identical-looking glyphs at different font sizes can pass appearance cycles
while giving the wrong geometric scale. Area normalization removes that scale
factor, but font-style differences and registration errors remain. The
current matches are too sparse and inconsistent to determine complete-page
geometry on their own.

The [motif report](fresh-cue-results/repeated-motifs-report.json) records
coverage, unsupported locations and differential statistics. Per-pair scores
are stored alongside it. The example NPZ files retain actual motif centers,
affine transformations, raw correlations and selection flags.

## RGB relative comparisons

`TripletRGBComparator` is a newly initialized model that answers a relative
question: is one queried point closer to an anchor than a second queried
point in paper space? It encodes the photograph once and returns binary
comparison logits for source-pixel triplets. Swapping the two alternatives
negates the logit by construction.

The proposed training labels come from Doc3D and UVDoc geometry. A separate
numerical optimizer reconstructs point coordinates from comparison
inequalities. Translation, rotation, reflection and scale remain unresolved;
a complete scanner would still need RGB-derived boundary support and a
consistent page orientation and aspect ratio.

The implementation has passed focused CPU and CUDA tests for comparison
ordering, swap symmetry, finite gradients and numerical fixture recovery.
It has no trained checkpoint, native precision screen or complete scanner
result. The analytic fixtures are numerical tests; no document model is
trained on them.

## Shared examples

The first three rows show RGB input and inference evidence. Green lines join
selected repeated-shape pairs; red points are their detected locations. The
score images show those actual locations. PNG score displays are clipped to
[0, 1], while NPZ files retain raw correlations.

The last two rows belong to the annotation-assisted texture screen. The
perturbed image shown for each case had a lower rank score than its reference
and passed the contrast guard. Its geometry is deliberately wrong. These
images are diagnostic renderings with a 1,000-pixel long edge, not native
scanner outputs. The input and motif evidence PNGs retain native dimensions.

| Evidence | `08_00010_1` | `08_00018_1` | `10_00041_1` |
|---|---|---|---|
| Input photograph | [![input](examples/fresh-cues-v1/08_00010_1-input.png)](examples/fresh-cues-v1/08_00010_1-input.png) | [![input](examples/fresh-cues-v1/08_00018_1-input.png)](examples/fresh-cues-v1/08_00018_1-input.png) | [![input](examples/fresh-cues-v1/10_00041_1-input.png)](examples/fresh-cues-v1/10_00041_1-input.png) |
| RGB-only motif matches | [![matches](examples/fresh-cues-v1/08_00010_1-matches.png)](examples/fresh-cues-v1/08_00010_1-matches.png) | [![matches](examples/fresh-cues-v1/08_00018_1-matches.png)](examples/fresh-cues-v1/08_00018_1-matches.png) | [![matches](examples/fresh-cues-v1/10_00041_1-matches.png)](examples/fresh-cues-v1/10_00041_1-matches.png) |
| Actual motif score locations | [![scores](examples/fresh-cues-v1/08_00010_1-motif-scores.png)](examples/fresh-cues-v1/08_00010_1-motif-scores.png) | [![scores](examples/fresh-cues-v1/08_00018_1-motif-scores.png)](examples/fresh-cues-v1/08_00018_1-motif-scores.png) | [![scores](examples/fresh-cues-v1/10_00041_1-motif-scores.png)](examples/fresh-cues-v1/10_00041_1-motif-scores.png) |
| Annotation-derived reference | [![reference](examples/fresh-cues-v1/08_00010_1-annotation-reference.png)](examples/fresh-cues-v1/08_00010_1-annotation-reference.png) | [![reference](examples/fresh-cues-v1/08_00018_1-annotation-reference.png)](examples/fresh-cues-v1/08_00018_1-annotation-reference.png) | [![reference](examples/fresh-cues-v1/10_00041_1-annotation-reference.png)](examples/fresh-cues-v1/10_00041_1-annotation-reference.png) |
| Lower-ranked perturbed map | [![wrong map](examples/fresh-cues-v1/08_00010_1-lower-rank-wrong.png)](examples/fresh-cues-v1/08_00010_1-lower-rank-wrong.png) | [![wrong map](examples/fresh-cues-v1/08_00018_1-lower-rank-wrong.png)](examples/fresh-cues-v1/08_00018_1-lower-rank-wrong.png) | [![wrong map](examples/fresh-cues-v1/10_00041_1-lower-rank-wrong.png)](examples/fresh-cues-v1/10_00041_1-lower-rank-wrong.png) |

The [evidence manifest](examples/fresh-cues-v1/manifest.json) gives source paths,
SHA-256 hashes and dimensions. All exports are byte-identical copies. The two
cue experiments used identical input PNGs for these cases. The repeatedly used
development set provides no evidence of unseen-data generalization.

## Sources and implementation

- [Repetition Maximization based Texture Rectification, Eurographics 2012](https://diglib.eg.org/items/610bc407-492f-4e0c-b771-88e38d3b475a)
  studies repeated textures on an unknown plane and searches homographies.
  Its planar result does not establish accuracy for local folded-page cues.
- [OpenCV ECC registration API](https://docs.opencv.org/4.x/dc/d6b/group__video__track.html)
  documents the template-to-input warp used by the motif matcher.
- [Insights into Ordinal Embedding Algorithms, JMLR 2023](https://jmlr.org/papers/v24/21-1170.html)
  evaluates reconstruction from relative triplet comparisons. The current
  unit-RMS, annealed comparison optimizer is an experimental variant and
  inherits no recovery guarantee from that paper.

The maintained implementations are
[`texture_regularity.py`](../src/oneshotscan/geometry/texture_regularity.py),
[`repeated_motifs.py`](../src/oneshotscan/geometry/repeated_motifs.py), and
[`ordinal_geometry.py`](../src/oneshotscan/geometry/ordinal_geometry.py).
The native diagnostic entry points are
`python -m oneshotscan.evaluation.texture_screen` and
`python -m oneshotscan.evaluation.motif_probe`.
Both require the provenance-checked manifest, native RGB root and a new output
directory. The texture module's `--all-captures` option reproduces the complete
126-capture sensitivity screen; the motif module defaults to the three shared
cases. Neither entry point supplies a complete scanner mapping or changes the
selected scanner defaults.
