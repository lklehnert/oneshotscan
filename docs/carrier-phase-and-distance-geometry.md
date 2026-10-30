# Carrier phase and nonlocal distance geometry

Three candidates investigate different observations and reconstruction rules:
a classical scanner that measures periodic print texture, a learned field of
periodic material coordinates, and a learned matrix of distances between page
points. These candidates are unimplemented. They have no scanner accuracy
results. Previous source-address, whitespace and shape-atlas experiments remain
historical evidence and supply no weights or geometry predictions to this work.

Every scanner receives one ordinary, unmarked RGB photograph. It must estimate
the complete page extent and aspect ratio, sample the original pixels and apply
illumination correction. Camera intrinsics, supplied boundaries, page dimensions,
markers and projected patterns are excluded from inference. Training remains
limited to the provenance-checked Doc3D and UVDoc corpus, including the expanded
matched Doc3D subset and existing black-background and leakage exclusions.

## Classical carrier-phase scanner

A periodic printing screen can produce peaks in an image's Fourier spectrum.
The proposed detector searches RGB and opponent-color channels for two independent
carrier directions. It scores peak prominence, spatial support and agreement
between neighboring patches. Candidate scores and actual source locations must
be saved. Repeated text rows, aliasing and image compression can also produce
peaks, so peak strength alone cannot identify a usable printing screen.

For each selected carrier, a narrow frequency band gives a complex-valued image.
Removing the estimated carrier leaves a slowly varying phase residual. A
weighted phase-unwrapping solve reconstructs continuous phase from neighboring
complex samples. Confidence depends on modulation strength and the residual
between measured and reconstructed phase differences. The two phase fields
provide image-to-lattice coordinates.

A separate deterministic contrast detector finds the page contour. A square,
locally regular printing lattice would provide a material-plane metric up to
rigid motion and scale. The detected outer contour then fixes page extent,
orientation and aspect in that plane. Numerical inversion produces a sampling
map for the complete rectangle. Source-pixel resampling and the existing
illumination stage produce the scan.

The square-lattice assumption is restrictive. A page may have no visible screen,
and camera sampling can replace the printing frequency with an aliased one.
Illustrations may contain several screen orientations. Missing carriers,
inconsistent phase, incomplete contour support and foldovers must produce an
explicit rejection or a separately identified boundary-only attempt. They cannot
remove a capture from the evaluation or justify a crop around textured content.

The first experiment tests a printed-lattice fixture with known deformation,
rotation and color variation, plus negative fixtures containing ordinary text,
noise and a blank page. These are unit fixtures and provide no real-photo scanner
qualification. The native experiment retains all 126 captures and compares the
carrier scanner with its contrast-boundary-only control. An annotation-assisted
check can subsequently measure whether accepted phase gradients follow material
coordinates; those annotations cannot select carriers during inference.

## Learned periodic material coordinates

For a material coordinate u, the target contains sine and cosine of 2*pi*f*u at
frequencies f = 0.5, 2, 8 and 32. A second set encodes v. The half-cycle channel
provides a coarse, unambiguous coordinate on the closed unit interval. Higher
frequencies provide finer phase information. The network predicts these fields
and foreground confidence from RGB. All weights start from scratch.

Training uses circular phase errors and agreement between frequencies. It does
not load a previous mapper or predict source-address tokens. At inference,
numerical decoding chooses phase orders that agree across frequencies and refines
the continuous coordinate. Decoding must report circular residuals and ambiguous
orders. The resulting source-to-material field is inverted numerically, with
missing or folded regions retained in support accounting.

This formulation could amplify small prediction errors into whole-period
mistakes. The first tests therefore cover exact decoding, endpoints, noise,
missing channels and contradictory frequencies. An eight-capture training
control uses four Doc3D and four UVDoc training captures. Its measured output is
the fully decoded geometry in prepared-image pixels. Phase loss alone cannot
establish a useful sampling map. A matched RGB-shuffle control checks whether the
model uses the photograph. Promising controls proceed to the expanded training
split and the full native scanner evaluation.

These sinusoidal fields are internal geometry predictions. The photograph
contains no required fringe pattern, and no pattern is projected or supplied to
the scanner. The network generates no document text or replacement image pixels.

## Learned nonlocal distance matrices

The third candidate predicts the squared material-plane distance between pairs
of source-image points. The prediction uses RGB features at both points, their
source locations and whole-image context. Each pair receives a distance and a
confidence weight. Symmetry and zero diagonal are enforced by construction.
There is no inherited coordinate mapper, shape catalogue or learned phase field.

A classical multidimensional-scaling solve embeds the predicted distances in two
dimensions. Double-centering a squared distance matrix gives a centered Gram
matrix; its two leading nonnegative eigenvalues and eigenvectors provide the
embedding. Weighted stress refinement can then use the predicted confidences.
Negative eigenvalues, discarded spectral energy and reconstruction stress must
be reported. Projecting a noisy matrix onto a two-dimensional embedding does not
prove that its predicted geometry is correct.

RGB-detected boundary points fix the embedding's rigid-motion ambiguity. The
embedded outer contour supplies extent and aspect; interpolation and numerical
inversion produce a complete source sampling map. Distances refer to the flat
material plane, with scale normalized during training. Three-dimensional chord
lengths across a folded sheet would be different targets and are excluded.

The representation control reconstructs known distances with missing pairs and
controlled outliers, measuring both embedding error and gauge ambiguity. A
separate training-only eight-capture control measures predicted distances,
embedding stress and reconstructed geometry. A complete scanner must choose all
query points and boundary constraints from RGB. Annotation-selected query sets
are capacity diagnostics and cannot qualify that scanner.

## Selection and scoring

Implementation checks precede GPU training. Decoder tests must expose invalid
inputs and unsupported geometry. New model files must have no dependency on a
retired geometry checkpoint. The heuristic scanner must run with ML runtime
imports blocked and reproduce its geometric scan exactly from source pixels.

The two learned controls use the same newly selected training captures and
record source, manifest, array and checkpoint hashes. Full training uses the
expanded 2,111-capture training split. A failed capacity test calls for diagnosing
that formulation before committing a full training run.

Every promising complete scanner is evaluated on all 126 fixed native-photo
development captures. Mapping errors are pooled across the 177-by-121 scoring
lattice, including diagonal penalties for rejections and unsupported points.
The target remains below 1 pixel median and below 2 pixels p95 in original
source-photo coordinates. Prepared-frame errors, exact-label controls and
training-set fits remain separate diagnostics. Repeated use of this development
split cannot establish unseen-data generalization.

The comparison uses `08_00010_1`, `08_00018_1` and `10_00041_1` for every completed
approach. Examples remain columns and approaches remain rows, with native RGB
inputs first. Each row must expose actual observations or predicted-field
confidence, actual sampling addresses, rectification, the unmodified numerical
illumination field and the corrected scan. Failures remain visible.

## Primary references and scope

- Galasso and Lasenby, [Shape from Texture of Developable Surfaces Via Fourier
  Analysis](https://link.springer.com/chapter/10.1007/978-3-540-76858-6_68),
  derive shape from local frequencies under a texture-homogeneity assumption.
  That assumption needs testing on these document photographs.
- [Fourier Document Restoration for Robust Document Dewarping and
  Recognition](https://arxiv.org/abs/2203.09910v1) describes high-frequency image
  features and a thin-plate-spline transform. Its reported results do not measure
  the periodic-coordinate decoder proposed here.
- [Temporal phase unwrapping using deep
  learning](https://www.nature.com/articles/s41598-019-56222-3) studies
  multi-frequency ambiguity using physically projected, phase-shifted fringes.
  Those inference inputs are excluded from oneshotscan. Only phase mathematics
  informs the internal geometry-code proposal.
- Dokmanic and colleagues, [Euclidean Distance Matrices: Essential Theory,
  Algorithms and Applications](https://arxiv.org/abs/1502.07541), describe
  distance-matrix properties, denoising and reconstruction. They provide no
  document-scanner accuracy claim for the proposed RGB predictor.
