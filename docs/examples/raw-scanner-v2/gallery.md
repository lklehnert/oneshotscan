# Raw scanner v2: inputs, outputs and failures

[Method, complete results and limitations](../../raw-scanner-v2.md). Input previews are at most1000px; scores/maps refer to the full originals. Scan PNGs are copied unchanged from1200-long-edge original-RGB renders. No reference-dependent orientation is applied. Jacobians and exact replay do NOT prove correct page localization or geometry. Third-party benchmark content retains its original rights; no new dataset license is granted.

## Three previously consumed development compositions

Not new phone photos or an independent holdout. All three old cases, including regressions from optional boundary refinement, are shown.

### native: 08_00010_1

![Original input preview](native-08_00010_1-input.png)

| v1 full frame | v2 learned framing +4 views | Framed + optional boundary | DocRes (alternative) | DocScanner fixed lattice (NC research) |
|---|---|---|---|---|
| ![v1 full frame](../../data/raw-scanner-v2/raw-models-native-v2/08_00010_1/v1/scan.png) | ![v2 learned framing +4 views](../../data/raw-scanner-v2/raw-production-native-v2/08_00010_1/framed/scan.png) | ![Framed + optional boundary](../../data/raw-scanner-v2/raw-boundary-native-v2/08_00010_1/boundary/scan.png) | ![DocRes (alternative)](../../data/raw-scanner-v2/raw-models-native-v2/08_00010_1/docres/scan.png) | ![DocScanner fixed lattice (NC research)](../../data/raw-scanner-v2/raw-extended-native-v2/08_00010_1/docscanner_coarse/scan.png) |

### native: 08_00018_1

![Original input preview](native-08_00018_1-input.png)

| v1 full frame | v2 learned framing +4 views | Framed + optional boundary | DocRes (alternative) | DocScanner fixed lattice (NC research) |
|---|---|---|---|---|
| ![v1 full frame](../../data/raw-scanner-v2/raw-models-native-v2/08_00018_1/v1/scan.png) | ![v2 learned framing +4 views](../../data/raw-scanner-v2/raw-production-native-v2/08_00018_1/framed/scan.png) | ![Framed + optional boundary](../../data/raw-scanner-v2/raw-boundary-native-v2/08_00018_1/boundary/scan.png) | ![DocRes (alternative)](../../data/raw-scanner-v2/raw-models-native-v2/08_00018_1/docres/scan.png) | ![DocScanner fixed lattice (NC research)](../../data/raw-scanner-v2/raw-extended-native-v2/08_00018_1/docscanner_coarse/scan.png) |

### native: 10_00041_1

![Original input preview](native-10_00041_1-input.png)

| v1 full frame | v2 learned framing +4 views | Framed + optional boundary | DocRes (alternative) | DocScanner fixed lattice (NC research) |
|---|---|---|---|---|
| ![v1 full frame](../../data/raw-scanner-v2/raw-models-native-v2/10_00041_1/v1/scan.png) | ![v2 learned framing +4 views](../../data/raw-scanner-v2/raw-production-native-v2/10_00041_1/framed/scan.png) | ![Framed + optional boundary](../../data/raw-scanner-v2/raw-boundary-native-v2/10_00041_1/boundary/scan.png) | ![DocRes (alternative)](../../data/raw-scanner-v2/raw-models-native-v2/10_00041_1/docres/scan.png) | ![DocScanner fixed lattice (NC research)](../../data/raw-scanner-v2/raw-extended-native-v2/10_00041_1/docscanner_coarse/scan.png) |

## Four fixed UVDoc indices

Same indices as v1, not cherry-picked new successes. Composite appearance on measured geometry; previously consumed development data. Full50 errors and all rejections of all tested methods remain in the numerical archive.

### uvdoc: 00001

![Original input preview](uvdoc-00001-input.png)

| v1 | v2 balanced (default) | Balanced + optional boundary | Framed (can regress) |
|---|---|---|---|
| ![v1](../../data/raw-scanner-v2/raw-models-uvdoc-v2/00001/v1/scan.png) | ![v2 balanced (default)](../../data/raw-scanner-v2/raw-production-uvdoc-v2/00001/balanced/scan.png) | ![Balanced + optional boundary](../../data/raw-scanner-v2/raw-boundary-flip4-v2/00001/boundary/scan.png) | ![Framed (can regress)](../../data/raw-scanner-v2/raw-production-uvdoc-v2/00001/framed/scan.png) |

### uvdoc: 00016

![Original input preview](uvdoc-00016-input.png)

| v1 | v2 balanced (default) | Balanced + optional boundary | Framed (can regress) |
|---|---|---|---|
| ![v1](../../data/raw-scanner-v2/raw-models-uvdoc-v2/00016/v1/scan.png) | ![v2 balanced (default)](../../data/raw-scanner-v2/raw-production-uvdoc-v2/00016/balanced/scan.png) | ![Balanced + optional boundary](../../data/raw-scanner-v2/raw-boundary-flip4-v2/00016/boundary/scan.png) | ![Framed (can regress)](../../data/raw-scanner-v2/raw-production-uvdoc-v2/00016/framed/scan.png) |

### uvdoc: 00023

![Original input preview](uvdoc-00023-input.png)

| v1 | v2 balanced (default) | Balanced + optional boundary | Framed (can regress) |
|---|---|---|---|
| ![v1](../../data/raw-scanner-v2/raw-models-uvdoc-v2/00023/v1/scan.png) | ![v2 balanced (default)](../../data/raw-scanner-v2/raw-production-uvdoc-v2/00023/balanced/scan.png) | ![Balanced + optional boundary](../../data/raw-scanner-v2/raw-boundary-flip4-v2/00023/boundary/scan.png) | ![Framed (can regress)](../../data/raw-scanner-v2/raw-production-uvdoc-v2/00023/framed/scan.png) |

### uvdoc: 00041

![Original input preview](uvdoc-00041-input.png)

| v1 | v2 balanced (default) | Balanced + optional boundary | Framed (can regress) |
|---|---|---|---|
| ![v1](../../data/raw-scanner-v2/raw-models-uvdoc-v2/00041/v1/scan.png) | ![v2 balanced (default)](../../data/raw-scanner-v2/raw-production-uvdoc-v2/00041/balanced/scan.png) | ![Balanced + optional boundary](../../data/raw-scanner-v2/raw-boundary-flip4-v2/00041/boundary/scan.png) | ![Framed (can regress)](../../data/raw-scanner-v2/raw-production-uvdoc-v2/00041/framed/scan.png) |

## All12 predeclared WarpDoc camera photos

Six categories, indices0000/0001; not twelve independent source documents. The sparse correspondence scores are noisy proxies with insufficient matches on several captures, not dense ground truth or a universal ranking. Rejected cases are deliberately retained below.

### warpdoc: curved-0000

![Original input preview](warpdoc-curved-0000-input.png)

| v1 | Balanced | Framed | Framed + optional boundary | DocRes (alternative) |
|---|---|---|---|---|
| ![v1](../../data/raw-scanner-v2/raw-models-warpdoc-v2/curved-0000/v1/scan.png) | ![Balanced](../../data/raw-scanner-v2/raw-production-warpdoc-v2/curved-0000/balanced/scan.png) | ![Framed](../../data/raw-scanner-v2/raw-production-warpdoc-v2/curved-0000/framed/scan.png) | ![Framed + optional boundary](../../data/raw-scanner-v2/raw-boundary-warpdoc-v2/curved-0000/boundary/scan.png) | ![DocRes (alternative)](../../data/raw-scanner-v2/raw-models-warpdoc-v2/curved-0000/docres/scan.png) |

### warpdoc: curved-0001

![Original input preview](warpdoc-curved-0001-input.png)

| v1 | Balanced | Framed | Framed + optional boundary | DocRes (alternative) |
|---|---|---|---|---|
| ![v1](../../data/raw-scanner-v2/raw-models-warpdoc-v2/curved-0001/v1/scan.png) | ![Balanced](../../data/raw-scanner-v2/raw-production-warpdoc-v2/curved-0001/balanced/scan.png) | ![Framed](../../data/raw-scanner-v2/raw-production-warpdoc-v2/curved-0001/framed/scan.png) | ![Framed + optional boundary](../../data/raw-scanner-v2/raw-boundary-warpdoc-v2/curved-0001/boundary/scan.png) | ![DocRes (alternative)](../../data/raw-scanner-v2/raw-models-warpdoc-v2/curved-0001/docres/scan.png) |

### warpdoc: fold-0000

![Original input preview](warpdoc-fold-0000-input.png)

| v1 | Balanced | Framed | Framed + optional boundary | DocRes (alternative) |
|---|---|---|---|---|
| ![v1](../../data/raw-scanner-v2/raw-models-warpdoc-v2/fold-0000/v1/scan.png) | ![Balanced](../../data/raw-scanner-v2/raw-production-warpdoc-v2/fold-0000/balanced/scan.png) | ![Framed](../../data/raw-scanner-v2/raw-production-warpdoc-v2/fold-0000/framed/scan.png) | ![Framed + optional boundary](../../data/raw-scanner-v2/raw-boundary-warpdoc-v2/fold-0000/boundary/scan.png) | ![DocRes (alternative)](../../data/raw-scanner-v2/raw-models-warpdoc-v2/fold-0000/docres/scan.png) |

### warpdoc: fold-0001

![Original input preview](warpdoc-fold-0001-input.png)

| v1 | Balanced | Framed | Framed + optional boundary | DocRes (alternative) |
|---|---|---|---|---|
| ![v1](../../data/raw-scanner-v2/raw-models-warpdoc-v2/fold-0001/v1/scan.png) | ![Balanced](../../data/raw-scanner-v2/raw-production-warpdoc-v2/fold-0001/balanced/scan.png) | ![Framed](../../data/raw-scanner-v2/raw-production-warpdoc-v2/fold-0001/framed/scan.png) | ![Framed + optional boundary](../../data/raw-scanner-v2/raw-boundary-warpdoc-v2/fold-0001/boundary/scan.png) | ![DocRes (alternative)](../../data/raw-scanner-v2/raw-models-warpdoc-v2/fold-0001/docres/scan.png) |

### warpdoc: incomplete-0000

![Original input preview](warpdoc-incomplete-0000-input.png)

| v1 | Balanced | Framed | Framed + optional boundary | DocRes (alternative) |
|---|---|---|---|---|
| ![v1](../../data/raw-scanner-v2/raw-models-warpdoc-v2/incomplete-0000/v1/scan.png) | ![Balanced](../../data/raw-scanner-v2/raw-production-warpdoc-v2/incomplete-0000/balanced/scan.png) | ![Framed](../../data/raw-scanner-v2/raw-production-warpdoc-v2/incomplete-0000/framed/scan.png) | ![Framed + optional boundary](../../data/raw-scanner-v2/raw-boundary-warpdoc-v2/incomplete-0000/boundary/scan.png) | **Rejected**: Predicted grid has folded, mirrored or degenerate cells |

### warpdoc: incomplete-0001

![Original input preview](warpdoc-incomplete-0001-input.png)

| v1 | Balanced | Framed | Framed + optional boundary | DocRes (alternative) |
|---|---|---|---|---|
| ![v1](../../data/raw-scanner-v2/raw-models-warpdoc-v2/incomplete-0001/v1/scan.png) | ![Balanced](../../data/raw-scanner-v2/raw-production-warpdoc-v2/incomplete-0001/balanced/scan.png) | ![Framed](../../data/raw-scanner-v2/raw-production-warpdoc-v2/incomplete-0001/framed/scan.png) | ![Framed + optional boundary](../../data/raw-scanner-v2/raw-boundary-warpdoc-v2/incomplete-0001/boundary/scan.png) | ![DocRes (alternative)](../../data/raw-scanner-v2/raw-models-warpdoc-v2/incomplete-0001/docres/scan.png) |

### warpdoc: perspective-0000

![Original input preview](warpdoc-perspective-0000-input.png)

| v1 | Balanced | Framed | Framed + optional boundary | DocRes (alternative) |
|---|---|---|---|---|
| ![v1](../../data/raw-scanner-v2/raw-models-warpdoc-v2/perspective-0000/v1/scan.png) | ![Balanced](../../data/raw-scanner-v2/raw-production-warpdoc-v2/perspective-0000/balanced/scan.png) | ![Framed](../../data/raw-scanner-v2/raw-production-warpdoc-v2/perspective-0000/framed/scan.png) | ![Framed + optional boundary](../../data/raw-scanner-v2/raw-boundary-warpdoc-v2/perspective-0000/boundary/scan.png) | ![DocRes (alternative)](../../data/raw-scanner-v2/raw-models-warpdoc-v2/perspective-0000/docres/scan.png) |

### warpdoc: perspective-0001

![Original input preview](warpdoc-perspective-0001-input.png)

| v1 | Balanced | Framed | Framed + optional boundary | DocRes (alternative) |
|---|---|---|---|---|
| ![v1](../../data/raw-scanner-v2/raw-models-warpdoc-v2/perspective-0001/v1/scan.png) | ![Balanced](../../data/raw-scanner-v2/raw-production-warpdoc-v2/perspective-0001/balanced/scan.png) | ![Framed](../../data/raw-scanner-v2/raw-production-warpdoc-v2/perspective-0001/framed/scan.png) | ![Framed + optional boundary](../../data/raw-scanner-v2/raw-boundary-warpdoc-v2/perspective-0001/boundary/scan.png) | ![DocRes (alternative)](../../data/raw-scanner-v2/raw-models-warpdoc-v2/perspective-0001/docres/scan.png) |

### warpdoc: random-0000

![Original input preview](warpdoc-random-0000-input.png)

| v1 | Balanced | Framed | Framed + optional boundary | DocRes (alternative) |
|---|---|---|---|---|
| ![v1](../../data/raw-scanner-v2/raw-models-warpdoc-v2/random-0000/v1/scan.png) | ![Balanced](../../data/raw-scanner-v2/raw-production-warpdoc-v2/random-0000/balanced/scan.png) | ![Framed](../../data/raw-scanner-v2/raw-production-warpdoc-v2/random-0000/framed/scan.png) | ![Framed + optional boundary](../../data/raw-scanner-v2/raw-boundary-warpdoc-v2/random-0000/boundary/scan.png) | ![DocRes (alternative)](../../data/raw-scanner-v2/raw-models-warpdoc-v2/random-0000/docres/scan.png) |

### warpdoc: random-0001

![Original input preview](warpdoc-random-0001-input.png)

| v1 | Balanced | Framed | Framed + optional boundary | DocRes (alternative) |
|---|---|---|---|---|
| ![v1](../../data/raw-scanner-v2/raw-models-warpdoc-v2/random-0001/v1/scan.png) | ![Balanced](../../data/raw-scanner-v2/raw-production-warpdoc-v2/random-0001/balanced/scan.png) | ![Framed](../../data/raw-scanner-v2/raw-production-warpdoc-v2/random-0001/framed/scan.png) | ![Framed + optional boundary](../../data/raw-scanner-v2/raw-boundary-warpdoc-v2/random-0001/boundary/scan.png) | ![DocRes (alternative)](../../data/raw-scanner-v2/raw-models-warpdoc-v2/random-0001/docres/scan.png) |

### warpdoc: rotate-0000

![Original input preview](warpdoc-rotate-0000-input.png)

| v1 | Balanced | Framed | Framed + optional boundary | DocRes (alternative) |
|---|---|---|---|---|
| ![v1](../../data/raw-scanner-v2/raw-models-warpdoc-v2/rotate-0000/v1/scan.png) | ![Balanced](../../data/raw-scanner-v2/raw-production-warpdoc-v2/rotate-0000/balanced/scan.png) | ![Framed](../../data/raw-scanner-v2/raw-production-warpdoc-v2/rotate-0000/framed/scan.png) | ![Framed + optional boundary](../../data/raw-scanner-v2/raw-boundary-warpdoc-v2/rotate-0000/boundary/scan.png) | **Rejected**: Predicted grid has folded, mirrored or degenerate cells |

### warpdoc: rotate-0001

![Original input preview](warpdoc-rotate-0001-input.png)

| v1 | Balanced | Framed | Framed + optional boundary | DocRes (alternative) |
|---|---|---|---|---|
| **Rejected**: Predicted grid has folded, mirrored or degenerate cells | **Rejected**: Predicted grid has folded, mirrored or degenerate cells | ![Framed](../../data/raw-scanner-v2/raw-production-warpdoc-v2/rotate-0001/framed/scan.png) | ![Framed + optional boundary](../../data/raw-scanner-v2/raw-boundary-warpdoc-v2/rotate-0001/boundary/scan.png) | **Rejected**: Predicted grid has folded, mirrored or degenerate cells |

