# Chromatic-defocus cue screen

The tested spectral edge-blur calibrations had greater pooled squared depth error than a constant-depth control on spatially held-out edges. The screen processed all 126 native development captures. It produced no rectification map and cannot supply a scanner-accuracy result.

## Hypothesis and method

Wavelength-dependent blur could provide a geometric cue independently of page boundaries, text straightness or learned shape priors. The hypothesis was that differences between red, green and blue edge widths would vary with the sheet's depth. [Trouvé and colleagues' 2013 publication](https://ptrouve.github.io/publication/2013-01-10-AO) provides background on depth estimation through chromatic aberration; this experiment uses no pretrained model or supplied camera calibration.

The extractor uses contrast to select a page region, finds strong image gradients and samples short RGB profiles across those gradients at native resolution. It measures each channel's edge-spread variance, expressed in source-pixel-squared units. Contrast, monotonicity and blurred-step fit checks reject unsuitable profiles. The extractor receives only the ordinary RGB photograph. Its measurements do not identify depth by themselves.

After freezing the RGB-selected locations and measurements, a diagnostic fits a camera to the annotated sheet. It uses the resulting depth only for calibration and scoring. Each photo is split into two sets of opposite image quadrants. A linear calibration is fitted on one set and tested on the other, then the roles are reversed. The target is inverse annotation-camera depth normalized by the sheet's median depth. This projective quantity does not identify physical distance.

## Complete native-capture screen

The extractor retained 25,330 optical-edge candidates across 126 captures. Of these, 10,133 lay outside annotation-supported sheet regions and therefore had no depth target. Calibration succeeded for 72 captures. Another 43 had fewer than 32 supported edges, and 11 lacked twelve edges in each spatial half. Those 54 uncalibrated captures remain counted in the report.

The following scores pool 13,954 held-out edges from the 72 calibrated captures. They exclude edges without depth targets and cannot be compared with the scanner's all-capture mapping errors.

| Calibration features | Median absolute relative inverse-depth error | p95 error | Pooled R² against the constant training-mean control |
| --- | ---: | ---: | ---: |
| Red–green and blue–green variance differences | 0.016992 | 0.063742 | −0.108994 |
| All three channel variances | 0.016960 | 0.064511 | −0.088036 |
| Quadratic image position | 0.011710 | 0.121950 | −77,809.776573 |
| Image position and spectral differences | 0.011600 | 0.123550 | −77,128.256224 |

Negative R² means that the fitted calibration had greater pooled squared error than the control. The image-position fits had especially large extrapolation errors between spatial halves. Their lower medians conceal those failures.

## Image-formation limitation

The native evaluation protocol multiplies printed texture into a photographed blank sheet digitally. Those synthetic printed edges do not pass through the camera lens during capture. A blur measurement on such an edge can reflect texture resampling instead of optical defocus.

A second audit replayed the exact frozen locations on the blank-photo reference. It verified unchanged composed input pixels and edge variances before comparing profiles. Of the 25,330 selected edges, 15,197 were inside the annotated page. Within that subset, 5,721 retained the required contrast in every channel of the blank-photo reference, and 5,105 also passed the blur-profile checks. Across the entire selection, 869 reference profiles left the RGB range and were kept explicitly invalid without clipping.

This composition mismatch limits the negative result: the screen does not establish whether chromatic defocus can recover geometry from genuinely photographed print. It also supplies no evidence that the cue can meet the native mapping target. The blank reference and geometry annotations are diagnostic inputs unavailable to the scanner.

## Same native examples

The first row contains the same photographs used by the scanner comparison. The second row marks the actual locations retained by the RGB extractor in red. The linked PNGs retain native dimensions; the browser scales only their previews. These overlays show selected measurements, without inferred depth or a corrected scan.

| Evidence | 08_00010_1: curled portrait | 08_00018_1: deep fold | 10_00041_1: landscape |
| --- | --- | --- | --- |
| Raw input | [![Curled portrait input](examples/architecture-comparison-v19/08_00010_1-input.png)](examples/architecture-comparison-v19/08_00010_1-input.png) | [![Deep-fold input](examples/architecture-comparison-v19/08_00018_1-input.png)](examples/architecture-comparison-v19/08_00018_1-input.png) | [![Landscape input](examples/architecture-comparison-v19/10_00041_1-input.png)](examples/architecture-comparison-v19/10_00041_1-input.png) |
| Actual RGB-selected optical-edge locations | [![Curled portrait selected edges](examples/chromatic-defocus-native-v1/08_00010_1-actual-optical-edge-locations.png)](examples/chromatic-defocus-native-v1/08_00010_1-actual-optical-edge-locations.png) | [![Deep-fold selected edges](examples/chromatic-defocus-native-v1/08_00018_1-actual-optical-edge-locations.png)](examples/chromatic-defocus-native-v1/08_00018_1-actual-optical-edge-locations.png) | [![Landscape selected edges](examples/chromatic-defocus-native-v1/10_00041_1-actual-optical-edge-locations.png)](examples/chromatic-defocus-native-v1/10_00041_1-actual-optical-edge-locations.png) |

The examples contain 171, 359 and 218 selected edges respectively. Their calibration states are uncalibrated, calibrated and calibrated. Selection includes page boundaries and fold-shadow edges; it does not cover every fold or establish complete-page geometry.

Report paths, hashes, selection settings and image identities are recorded in [the results metadata](chromatic-defocus-results.json). The separate [source-region graph trial](source-region-graph-experiment.md) tests an ML model whose source nodes are selected from RGB regions.
