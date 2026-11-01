# Physical-bending training experiment

Both 50,000-update trials completed training and evaluation on all 126 native development captures. Physical-bend training measured 8.750 pixels median and 26.958 pixels p95 mapping error in native source-photo coordinates. The matched flat-render control measured 8.990 and 27.156 pixels. Both exceed the required errors of less than 1 pixel median and 2 pixels p95.

The trials use the same fresh `AppearanceInvariantMap` network. Their difference is the geometry of the training re-renderings. They are two training regimes within one architecture.

## Matched training views

Both arms use the expanded training corpus of 2,111 captures: 1,337 Doc3D and 774 UVDoc. The fixed 126-capture development split is excluded from training. The native-frame manifest has SHA-256 `24d17eb7f91e2f7fc3500551670b21705062931f742eb02315fef44278107286`.

For each training composition, a seeded draw selects an unchanged natural view with probability 0.5. Otherwise, the page content is sampled from its training photograph and rendered on a new sheet:

- `flat-render` uses a planar sheet.
- `physical-bend` uses a piecewise-developable sheet with curls or parallel creases. Within each planar strip, material distances are preserved exactly. The model does not represent intersecting creases or hidden page content.

The two arms share the sampled camera, page dimensions, background, source content, scalar brightness draws and composition schedule. The camera frames the bounds of both sheets before selecting the arm. Projected output-lattice coordinates and intrinsic page proportions provide the training targets. Tests check the projection against the perspective-correct rasterizer and verify source-pixel lookup.

Geometry annotations and sampled cameras are used only to construct training views. Inference receives the RGB photograph alone. The network predicts the page mapping and aspect ratio; the scanner resamples the original photograph and applies its illumination correction. It uses neither a predicted-boundary refit nor a frozen coarse mapping.

## Rendering limitations

The re-renderings retain lighting and shadows already present in the source RGB. Scalar brightness changes do not reconstruct the illumination of the new shape. For example, an original fold shadow can remain on the flat control. This photometric mismatch may affect training.

Source lookup interpolates the recorded material-to-photo chart between annotation nodes. Tests verify the lookup against that chart; they do not establish its accuracy between the original annotation samples. The renderer rejects projections that reverse strip orientation, crop the target page or leave more than four rendered pixels without source support.

The retained natural views and matched flat arm help separate the effect of added bending from re-rendering effects. They do not establish that these synthetic views match the distribution of unseen photographs.

## Fixed-eight training control

Each arm completed 2,500 updates on the same eight frozen training compositions, with four geometry groups and two RGB views per group. Both started from parameter fingerprint `20e3faeea21ad8e5accce0e0e212fdca3bdddd8a021ce50165b7c362546d14d6`.

| Training regime | Median mapping error, 640-pixel analysis frame | p95 mapping error, same frame |
| --- | ---: | ---: |
| Flat re-rendering | 0.551567 px | 1.265298 px |
| Physical bending | 0.554011 px | 1.244514 px |

The fixed seeded mixture contained seven natural compositions and one re-rendered composition. Across the 10,000 geometry groups presented, 8,750 were natural and 1,250 were re-rendered. These measurements describe fitting on training examples. They provide no development-set accuracy or generalization result.

The initial integration test rendered 64 matched compositions drawn from 16 Doc3D and 16 UVDoc training captures without a rendering failure. Three GPU optimizer steps had finite losses and gradients.

The complete training-corpus audit then rendered one flat and one bent view for every training capture: 4,222 re-renderings with zero reported failures under the support policy described above. Rendering took 0.406771 seconds median and 0.917569 seconds p95 per view. The audit report is `oneshotscan-physical-rebend-full2111-audit-v1/report.json`, SHA-256 `a094e181f5530a73deef88e0d49476de6af2f27d54df2fe3ba775e5e2d7387db`.

A clean checkout containing the implementation and its tests passed 2,297 CPU tests, with 87 skips, and 38 focused CUDA tests. The working-tree suite had passed 2,340 tests before the final CUDA test was added. These checks cover software behavior and training support; scanner accuracy requires the native evaluation.

## Native evaluation protocol

The full-corpus comparison prescribes 50,000 updates per arm, with two geometry groups and four RGB views per update, seed 10931 and 640-pixel analysis frames. Both networks train from scratch with the same architecture and initialization. The final prescribed checkpoint is evaluated on every capture in the fixed 126-capture native development protocol. Rejected captures and unsupported mapping points retain their penalties. The required errors remain below 1 pixel median and 2 pixels p95 in native source-photo coordinates.

The comparison must retain the same three examples used throughout the architecture gallery: `08_00010_1`, `08_00018_1` and `10_00041_1`, including any rejection. These repeatedly used development captures cannot establish unseen-data generalization.


## Completed native results

| Training regime | Captures accepted / total | Median, native source pixels | p95, native source pixels | Median / p95, 320-equivalent pixels |
| --- | ---: | ---: | ---: | ---: |
| Flat-render control | 126 / 126 | 8.990479 | 27.156032 | 2.026509 / 6.035472 |
| Physical-bend training | 126 / 126 | 8.750013 | 26.957551 | 1.976214 / 5.934218 |

Each arm saw all 2,111 training captures, 100,000 geometry groups and 200,000 RGB views. Both presented 49,816 natural groups and 50,184 re-rendered groups. The recorded training identities differ only in `physical_geometry_regime`. Evaluation used the prescribed final checkpoint without development-set checkpoint selection.

The paired analysis verifies identical input pixels and scoring labels across all 252 saved capture-error files. Each arm contributes 2,698,542 dense mapping points. Unsupported points retain the 2,202.907170-pixel source-diagonal penalty even though no capture was rejected. Original-pixel resampling replay is exact for both arms.

Physical bending improved 52.654% of point errors, worsened 47.229% and left 0.116% unchanged. The median signed pointwise change was −0.230154 native pixels; its p95 was +5.975828 pixels. Capture-level medians improved on 72 of 126 captures, and capture-level p95 errors improved on 65. The differences between the pooled median and p95 scores were −0.240467 and −0.198481 pixels, respectively. These are different summaries of the paired errors.

This single-seed comparison shows a small aggregate improvement for the added bends. It does not establish statistical significance or unseen-data generalization. The fixed development set has been used repeatedly during this project.

The physical-bend arm measured 12.282 / 36.232 pixels median / p95 in fold regions and 8.074 / 31.629 pixels in page margins. Its relative aspect error was 0.024258 median and 0.094924 p95. Warm CUDA geometry timing was 968.551 ms median and 1,252.996 ms p95 across all 126 captures. The final resumed training segments took 15,937.098 seconds for the flat control and 8,736.931 seconds for the bend arm. Those segment times exclude training before the saved resume points. Each segment used at most 325,230,592 allocated CUDA bytes; peak process RAM was approximately 22.4 GB.

The [shared native examples](examples/physical-bending-native-v1/gallery.md) show the same curled portrait, deep fold and landscape cases as the architecture comparison, with the original photographs in the first row. Saved images are copied without resizing. Both models retain visibly curved text or table lines, background strips and white unsupported patches in these examples. Text orientation also remains unresolved on these cases.

The report hashes, checkpoint hashes, resume records, region scores, material-line scores and gallery provenance are recorded in [physical-bending-results.json](physical-bending-results.json).
