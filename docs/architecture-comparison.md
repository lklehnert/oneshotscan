# Geometry architecture comparison

The accuracy target is a median mapping error below 1 pixel and p95 below 2
pixels in the original source photograph. Numerical comparisons use all 126 fixed
native-resolution development captures, including failures and unsupported
points. The development split has been used repeatedly for model selection;
these measurements cannot establish unseen-data generalization.

Quality takes priority over mobile optimization during these experiments. Each
scanner receives ordinary RGB and estimates its page extent from that image. Source-pixel
resampling produces the scan. Geometry annotations supply training targets and
post-inference scores; the scanner cannot use them as capture inputs.

A later [training-input audit](native-information-audit.md) found three Doc3D
entries with recorded black-background fractions at or above 0.5 in the shared
2,111-capture training corpus. One also appears in the legacy eight-capture
fixture. Those historical corpora fail the current nonblack-background
requirement. The new guard leaves 1,334 Doc3D and 774 UVDoc captures eligible for
training, without changing validation captures, split assignments or the
measurements below.

## Image-local meta-adaptation diagnostic

The [meta-adaptation pilot](meta-adaptation-experiment.md) trains through an
unlabeled parameter update for each photograph. It uses the conventional C1
architecture in both arms. On eight training captures, dense mapping errors
after the update were 1.065 pixels median and 3.377 pixels p95 in the prepared
640-pixel analysis frame. The joint-trained model without adaptation measured
0.452 and 1.876 pixels. The predefined capacity gate failed.

A follow-up on four new transformed views per training photograph also failed
its diagnostic comparison. These experiments stopped before full-corpus
training or scanner integration. They add no native scanner row or gallery;
the complete scanner comparisons below retain their existing protocols.

## Training-content retrieval and C4 learning constraints

The [content-retrieval scanner](content-and-cyclic-experiments.md) automatically
selects printed-page content from a training-only feature library. It rejected
all 126 native captures, giving median and p95 mapping errors of 2,202.907 source
pixels with all rejection penalties retained. It also rejected four of six
preselected known training photographs. These results expose limitations in the
current retrieval and registration pipeline; they do not isolate unfamiliar
content as the cause of its native-development failure.

The paired exact quarter-turn-equivariant C4 network and conventional C1
control also completed all 126 native captures. Their dense mapping errors were
11.842 / 26.857 and 12.033 / 27.955 pixels median / p95, respectively. Both
returned every scan with exact source-pixel replay and failed the target. They
trained from scratch with nearly equal parameter counts and identical data
draws on the same GPU. This experiment constrains network weights while retaining
a dense backward-map output; C1 is its control. The separate eight-capture
training-fit scores remain outside the qualifying scanner protocol.

The [native comparison](examples/content-cyclic-native-v1/gallery.md) keeps raw
photographs first, marks retrieval rejections and retains visible geometric and
reading-orientation errors in both learned rows. Its
[diagnostics](examples/content-cyclic-native-v1/diagnostics.md) link source
sampling, illumination fields, corrected scans and bit-exact raw arrays.

## Earlier completed connection and symmetry trials

The [mapping-connection experiment](mapping-connection-experiment.md) predicts
changes in mapping derivatives and three source-position anchors. It measured
14.272 pixels median and 44.512 pixels p95 on all 126 native captures. Its
coordinate control measured 10.894 and 26.833 pixels. Both returned all 126
scans with exact source-pixel replay, and both fail the accuracy target.
The models share initial image features and a training schedule; their heads,
objectives and parameter counts differ. The coordinate arm is a control within
this experiment.

The [native gallery](examples/mapping-connection-native-v1/gallery.md) keeps the
raw photographs first, with cases in columns and configurations in rows.
[Diagnostic links](examples/mapping-connection-native-v1/diagnostics.md) expose
sampling locations, illumination fields and corrected scans. Annotation-assisted
component replacements identify remaining errors in both the learned field and
its placement anchors. They do not establish scanner accuracy.

The separate [single-object symmetry screen](symmetry-cue-experiment.md) tests a
weight-free cue on all 126 captures. Fine-scale aggregate preference is weak;
the screen supplies no complete geometry or aspect-ratio estimate.

## Fresh heuristic and learned formulations

The fully heuristic scanner uses RGB contrast, connected curved traces and an
estimated physical sheet. Its complete native trial accepted 116 of 126
captures, with 7.920 pixels median mapping error and 2,202.907 pixels p95 including
failure penalties. All ten rejections triggered the projected-cell foldover or
degeneracy guard. The common curled-page scan retains visible curvature and
background slivers; the deep-fold case is rejected.

[The fresh-method report](fresh-geometry-approaches.md) describes this result,
conditional flow matching over geometry, and a learned candidate-distortion
score. Both learned formulations completed 25,000 steps from random weights. The
distortion score inherits the new classical initialization and contains no
retired coarse checkpoint. The candidate-distortion scanner accepted 116
captures and rejected ten; its median mapping error was 7.916 native pixels and
p95 was 2,202.907 pixels. The conditional-flow report accepted 126 captures, but
both aggregate error quantiles equal the 2,202.907-pixel failure penalty. Neither
result meets the accuracy target. Exact measurements and validation receipts
are recorded in [fresh-method-results.json](fresh-method-results.json).

A further weight-free scanner uses image-domain harmonic coordinates and an RGB
contrast outline. Its complete native trial accepted 117 captures and rejected
nine, with 7.490 pixels median error and 2,202.907 pixels p95. The
[image-domain report](image-domain-and-function-program-results.md) includes this
trial, the same three gallery cases and separate capacity controls for two new
ML representations.

The [independent state-space and physical-surface experiments](state-space-and-cylinder-experiments.md)
completed the same 126-capture protocol. The from-scratch state-space model achieved
7.014 pixels median error and 21.764 pixels p95. The weight-free surface fit with scored
content chains achieved 6.914 pixels median and 49.093 pixels p95; its boundary-only control
achieved 7.234 pixels median and 46.231 pixels p95. All three returned 126 scans, with
unsupported points included in the scores. These configurations use neither the earlier
frozen coarse mapper nor its geometric fitting stage.

The [printed-conic isotropy scanner](conic-isotropy-experiment.md) uses no learned
weights. Its complete trial returned 126 scans with 10.316 pixels median error
and 52.428 pixels p95. The matched boundary-only control measured 10.141 and
51.893 pixels. Unsupported regions retain their penalties. The detector found
no rings in 70 captures; the deep-fold example has large unsupported holes
despite a lower conic-fitting residual. Both configurations fail the accuracy
target and retain incorrect text orientations in the common examples.

The [ink-coding trial](ink-coding-experiment.md) optimizes a fixed compressed-length objective without learned weights. Its complete native trial measured 11.230 pixels median error and 56.756 pixels p95, compared with 10.144 and 51.707 pixels for its boundary-only control. Both returned 126 scans with unsupported-point penalties. The coding objective decreased on 124 captures, while only 30 had a lower per-capture mapping-error median. The saved deep-fold scan contains large unsupported holes. Both configurations fail the native accuracy target.

## Architecture and checkpoint identity

The [checkpoint and output audit](architecture-identity-audit.json) covers the
22 completed learned rows and the same three gallery captures. The heuristic rows below have no model weights and are outside that weight audit. It found 22 distinct
weight sets and 19 distinct fingerprints of module classes and parameter shapes.
Those fingerprints describe the models loaded by the current inference code;
they do not establish how independently the models were trained.

Six models contain an exact copy of the global-context U-Net checkpoint as
`coarse`: rectified-RGB residual prediction, local source-correspondence heatmaps,
horizontal-content fitting, horizontal-content learned refinement, arbitrary
straight-content fitting and arbitrary straight-content learned refinement. These are refinements of a shared
mapper. The paired continuation control and RGB-content-supervised control also
share an initialization and network structure, with different final weights.
They are loss ablations rather than separate architecture families.

The audit compares saved mappings before and after the common geometric fitting
step in native photograph coordinates. For example, horizontal-content fitting
changes the global-context model's raw map by p95 values of 0.967, 2.457 and
0.688 pixels on the three examples. Unoriented learned refinement changes it by
1.680, 2.614 and 1.114 pixels. In contrast, the spatial query model differs from
the global-context model by 6.999, 32.996 and 6.367 pixels. The different families
produce different mappings, while several refinements remain close to their
shared coarse prediction.

These are pairwise prediction differences on three examples, not errors against
ground truth or full-split accuracy measurements. The audit verifies checkpoint
and report hashes, identical input pixels, and saved-map support. Unsupported
points are excluded from these pairwise distances with their coverage reported.
The 126-capture accuracy table below continues to include failure penalties.

Reproduce the audit with:

```bash
PYTHONPATH=src python scripts/audit_architectures.py \
  --gallery docs/examples/architecture-comparison-v14/gallery.json \
  --output architecture-audit.json
```

The output path must be new. The audit reads existing predictions and requires
the trained model artifacts referenced by the gallery.

## Completed native comparisons

The independent [RGB-to-3D-sheet model](camera-sheet-experiment.md) completed
25,000 updates from random weights on all 2,111 training captures. Its full native
trial returned 126 scans, with 7.051 pixels median error and 22.755 pixels p95.
The complete predicted sheet supplies the boundary and aspect ratio. It uses no
earlier coarse mapper or subsequent boundary fit.

The gallery also includes the completed conditional-flow, candidate-distortion,
deformation-patch, image-domain, whitespace and stroke-width scanners. Rejected
examples appear as rejections. The triangulated-sheet row is a three-case probe;
it has no complete 126-capture result and contributes no full-split accuracy claim.
Where an original trial saved no cue-density image, the gallery omits that link.

| Model | Accepted / 126 | Source median (px) | Source p95 (px) |
| --- | --- | --- | --- |
| Spatial image-to-paper query model, longer native-detail training | 124 | 6.369 | 22.372 |
| Recurrent paper-to-photo map | 111 | 6.708 | 2202.907 |
| Recurrent map with spatial initialization and neighborhood features | 119 | 5.966 | 2202.907 |
| Direct spatial paper-to-photo U-Net | 125 | 5.685 | 22.770 |
| Image-aligned photo-to-paper U-Net with classical inversion | 104 | 7.417 | 2202.907 |
| Global-context spatial U-Net | 125 | 5.290 | 21.495 |
| Paper-space cross-attention with aligned refinement | 125 | 5.446 | 21.103 |
| U-Net with crease-defined region slopes | 125 | 6.364 | 24.020 |
| Global-context U-Net, paired continuation control | 125 | 5.363 | 21.387 |
| Global-context U-Net with paired RGB-content supervision | 125 | 5.414 | 21.681 |
| Rectified-RGB residual U-Net | 125 | 5.180 | 21.414 |
| Integrated derivative-map U-Net | 49 | 2202.907 | 2202.907 |
| Local source-correspondence heatmaps | 125 | 5.265 | 21.519 |
| Horizontal-content detector with geometric integration | 125 | 5.254 | 21.493 |
| Learned refinement conditioned on horizontal content | 125 | 5.234 | 21.426 |
| Unoriented straight-content detector with geometric fitting | 125 | 5.460 | 21.677 |
| Learned refinement conditioned on unoriented straight content | 125 | 5.255 | 21.370 |
| Dilated spatial model with surface supervision | 125 | 6.071 | 23.697 |
| Joint forward and inverse coordinate prediction | 0 | 2202.907 | 2202.907 |
| Independently trained projective-normalized U-Net | 122 | 5.998 | 38.577 |
| Independent spatial source-correspondence prediction | 125 | 5.147 | 21.578 |
| Global-context U-Net with projective and hinge augmentation | 125 | 5.718 | 24.300 |
| Heuristic contrast, curved traces and physical ribbon | 116 | 7.920 | 2202.907 |
| Independent selective state-space model | 126 | 7.014 | 21.764 |
| Weight-free physical surface with content chains | 126 | 6.914 | 49.093 |
| Weight-free physical surface: boundary control | 126 | 7.234 | 46.231 |
| Printed-conic isotropy | 126 | 10.316 | 52.428 |
| Printed-conic boundary-only control | 126 | 10.141 | 51.893 |
| RGB-inferred 3D sheet and camera | 126 | 7.051 | 22.755 |
| Conditional RGB geometry flow matching | 126 | 2202.907 | 2202.907 |
| Learned candidate-distortion energy | 116 | 7.916 | 2202.907 |
| Categorical deformation patches | 126 | 12.535 | 39.584 |
| RGB color-quadric reconstruction (non-ML) | 118 | 10.250 | 2202.907 |
| Zero-height geodesic control (non-ML) | 126 | 9.326 | 43.483 |
| Hard joint categorical source sites | 126 | 22.109 | 53.820 |
| Independent categorical sites, same weights | 126 | 22.065 | 54.499 |
| Independent source-region graph | 126 | 11.273 | 29.623 |
| RGB mapping connection | 126 | 14.272 | 44.512 |
| Mapping experiment: coordinate control | 126 | 10.894 | 26.833 |
| Weight-free image-domain harmonic coordinates | 117 | 7.490 | 2202.907 |
| Weight-free whitespace geometry | 126 | 13.626 | 88.493 |
| Whitespace scanner: boundary-only control | 126 | 11.013 | 101.326 |
| Weight-free stroke-width geometry | 113 | 47.577 | 2202.907 |
| Stroke-width scanner: boundary-only control | 113 | 10.826 | 2202.907 |
| Weight-free ink-coding optimization | 126 | 11.230 | 56.756 |
| Ink-coding scanner: boundary-only control | 126 | 10.144 | 51.707 |
| Appearance experiment: natural control | 126 | 8.203 | 26.663 |
| Appearance experiment: independent textures | 126 | 8.223 | 25.394 |
| Appearance experiment: paired invariance | 126 | 8.187 | 25.623 |

The recurrent context model has 1,057,065 parameters. It adds local neighborhood
features around the current coordinate estimate and initializes the map from
spatial image features. Its 8,000-step training run saw 31,975 page compositions:
20,100 UVDoc and 11,875 Doc3D. All 1,231 available training sample IDs appeared.
The run took 5,058.6 seconds on the RTX 3070 and allocated a peak of 1,579,169,280
CUDA bytes.

Seven rejected captures exceed 5% of the development set. Their source-image
diagonal penalties therefore determine this model's all-capture p95. Horizontal
and vertical material-line curvature p95 values are 3.603 and 3.708 pixels in a
separate 1000-pixel-long-edge frame, conditional on the 119 accepted scans.
Source-pixel resampling replays exactly for each accepted scan. The run fails
the native accuracy target and does not replace the selected scanner.

The [comparison receipt](architecture-comparison-results.json) records exact
values, source report hashes, protocols and rejection counts. Each report
identifies its implementation snapshot. The recurrent context run used the
then-current boundary handling and two-triangle orientation loss. Later code
changes do not alter that completed experiment's results.

## Matched appearance interventions

The [appearance experiment](appearance-invariance-experiment.md) completed three
50,000-update conditions on all 2,111 training captures. They use the same fresh
model, initialization and geometric training schedule. Changing printed content
and adding prediction agreement produced distinct parameter sets, but all three
conditions remain above 8 pixels median and 25 pixels p95 in the full native
protocol. The agreement objective gave no clear aggregate improvement over
independent texture changes alone.

Every condition returned 126 scans. Unsupported mapping points retain their
penalties. The curled-portrait and deep-fold examples remain visibly warped;
their paired-condition median errors are 23.571 and 15.525 native pixels.
Natural and texture report recovery reused the original saved error arrays
without rerunning inference. Their missing total timings remain unavailable.
The [experiment results](appearance-invariance-results.json) retain report
hashes, region scores and pairwise predicted-grid differences for the common
cases. Those differences measure disagreement between predictions and do not
measure accuracy against ground truth.

## Visual comparison on the same three captures

The columns show a curled portrait page, a deep fold and a landscape page.
Every configuration receives identical raw input pixels. The rows show
geometry-only scans, with illumination correction disabled. Select an image to
open its native-resolution PNG; only its browser display is scaled to fit the
table.

Across the base and supplemental galleries, 59 measured configurations are
shown. Of these, 58 have full 126-capture reports; the triangulated-sheet row
remains a three-case probe. The three
appearance conditions share one architecture and initialization. Rejected
captures show their failure reason in place of a scan. The derivative-map and
joint-inverse models reject all three cases.

Each result retains its report's implementation snapshot. The early five rows
were rendered later with the recorded checkpoints and a shared evaluator.
Full-set numerical results retain their original evaluation snapshots. Pending
rows have no completed native comparison and provide no quality evidence.

| Architecture | 08_00010_1<br>Curled portrait page | 08_00018_1<br>Deep fold | 10_00041_1<br>Landscape page |
| --- | --- | --- | --- |
| Raw input | <a href="examples/architecture-comparison-v19/08_00010_1-input.png"><img src="examples/architecture-comparison-v19/08_00010_1-input.png" width="240" alt="08_00010_1 raw input"></a> | <a href="examples/architecture-comparison-v19/08_00018_1-input.png"><img src="examples/architecture-comparison-v19/08_00018_1-input.png" width="240" alt="08_00018_1 raw input"></a> | <a href="examples/architecture-comparison-v19/10_00041_1-input.png"><img src="examples/architecture-comparison-v19/10_00041_1-input.png" width="240" alt="10_00041_1 raw input"></a> |
| Spatial image-to-paper query model | <a href="examples/architecture-comparison-v19/spatial_query_native-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/spatial_query_native-08_00010_1-scan.png" width="240" alt="Spatial image-to-paper query model: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/spatial_query_native-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/spatial_query_native-08_00018_1-scan.png" width="240" alt="Spatial image-to-paper query model: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/spatial_query_native-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/spatial_query_native-10_00041_1-scan.png" width="240" alt="Spatial image-to-paper query model: 10_00041_1 rectified scan"></a> |
| Recurrent paper-to-photo map | <a href="examples/architecture-comparison-v19/recurrent_native-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/recurrent_native-08_00010_1-scan.png" width="240" alt="Recurrent paper-to-photo map: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/recurrent_native-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/recurrent_native-08_00018_1-scan.png" width="240" alt="Recurrent paper-to-photo map: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/recurrent_native-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/recurrent_native-10_00041_1-scan.png" width="240" alt="Recurrent paper-to-photo map: 10_00041_1 rectified scan"></a> |
| Recurrent map with spatial initialization and neighborhood features | <a href="examples/architecture-comparison-v19/spatial_neighborhood_recurrent_native-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/spatial_neighborhood_recurrent_native-08_00010_1-scan.png" width="240" alt="Recurrent map with spatial initialization and neighborhood features: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/spatial_neighborhood_recurrent_native-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/spatial_neighborhood_recurrent_native-08_00018_1-scan.png" width="240" alt="Recurrent map with spatial initialization and neighborhood features: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/spatial_neighborhood_recurrent_native-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/spatial_neighborhood_recurrent_native-10_00041_1-scan.png" width="240" alt="Recurrent map with spatial initialization and neighborhood features: 10_00041_1 rectified scan"></a> |
| Direct paper-to-photo U-Net | <a href="examples/architecture-comparison-v19/direct_unet_native-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/direct_unet_native-08_00010_1-scan.png" width="240" alt="Direct paper-to-photo U-Net: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/direct_unet_native-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/direct_unet_native-08_00018_1-scan.png" width="240" alt="Direct paper-to-photo U-Net: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/direct_unet_native-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/direct_unet_native-10_00041_1-scan.png" width="240" alt="Direct paper-to-photo U-Net: 10_00041_1 rectified scan"></a> |
| Image-aligned photo-to-paper U-Net with classical inversion | <a href="examples/architecture-comparison-v19/direct_forward_unet_native-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/direct_forward_unet_native-08_00010_1-scan.png" width="240" alt="Image-aligned photo-to-paper U-Net with classical inversion: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/direct_forward_unet_native-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/direct_forward_unet_native-08_00018_1-scan.png" width="240" alt="Image-aligned photo-to-paper U-Net with classical inversion: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/direct_forward_unet_native-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/direct_forward_unet_native-10_00041_1-scan.png" width="240" alt="Image-aligned photo-to-paper U-Net with classical inversion: 10_00041_1 rectified scan"></a> |
| Global-context spatial U-Net | <a href="examples/architecture-comparison-v19/global_context_unet-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/global_context_unet-08_00010_1-scan.png" width="240" alt="Global-context spatial U-Net: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/global_context_unet-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/global_context_unet-08_00018_1-scan.png" width="240" alt="Global-context spatial U-Net: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/global_context_unet-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/global_context_unet-10_00041_1-scan.png" width="240" alt="Global-context spatial U-Net: 10_00041_1 rectified scan"></a> |
| Paper-space cross-attention with aligned refinement | <a href="examples/architecture-comparison-v19/paper_attention-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/paper_attention-08_00010_1-scan.png" width="240" alt="Paper-space cross-attention with aligned refinement: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/paper_attention-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/paper_attention-08_00018_1-scan.png" width="240" alt="Paper-space cross-attention with aligned refinement: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/paper_attention-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/paper_attention-10_00041_1-scan.png" width="240" alt="Paper-space cross-attention with aligned refinement: 10_00041_1 rectified scan"></a> |
| Global-context U-Net without positional inputs | Native evaluation pending | Native evaluation pending | Native evaluation pending |
| U-Net with crease-defined region slopes | <a href="examples/architecture-comparison-v19/fold_regions-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/fold_regions-08_00010_1-scan.png" width="240" alt="U-Net with crease-defined region slopes: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/fold_regions-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/fold_regions-08_00018_1-scan.png" width="240" alt="U-Net with crease-defined region slopes: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/fold_regions-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/fold_regions-10_00041_1-scan.png" width="240" alt="U-Net with crease-defined region slopes: 10_00041_1 rectified scan"></a> |
| Global-context U-Net, paired continuation control | <a href="examples/architecture-comparison-v19/content_control-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/content_control-08_00010_1-scan.png" width="240" alt="Global-context U-Net, paired continuation control: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/content_control-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/content_control-08_00018_1-scan.png" width="240" alt="Global-context U-Net, paired continuation control: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/content_control-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/content_control-10_00041_1-scan.png" width="240" alt="Global-context U-Net, paired continuation control: 10_00041_1 rectified scan"></a> |
| Global-context U-Net with paired RGB-content supervision | <a href="examples/architecture-comparison-v19/content_supervised-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/content_supervised-08_00010_1-scan.png" width="240" alt="Global-context U-Net with paired RGB-content supervision: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/content_supervised-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/content_supervised-08_00018_1-scan.png" width="240" alt="Global-context U-Net with paired RGB-content supervision: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/content_supervised-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/content_supervised-10_00041_1-scan.png" width="240" alt="Global-context U-Net with paired RGB-content supervision: 10_00041_1 rectified scan"></a> |
| Rectified-RGB residual U-Net | <a href="examples/architecture-comparison-v19/rectified_residual-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/rectified_residual-08_00010_1-scan.png" width="240" alt="Rectified-RGB residual U-Net: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/rectified_residual-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/rectified_residual-08_00018_1-scan.png" width="240" alt="Rectified-RGB residual U-Net: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/rectified_residual-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/rectified_residual-10_00041_1-scan.png" width="240" alt="Rectified-RGB residual U-Net: 10_00041_1 rectified scan"></a> |
| Integrated derivative-map U-Net | Rejected: The RGB point grid folds or overlaps at the page boundary | Rejected: The RGB point grid folds or overlaps at the page boundary | Rejected: The RGB point grid folds or overlaps at the page boundary |
| Local correspondence heatmaps around a coarse map | <a href="examples/architecture-comparison-v19/local_correspondence-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/local_correspondence-08_00010_1-scan.png" width="240" alt="Local correspondence heatmaps around a coarse map: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/local_correspondence-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/local_correspondence-08_00018_1-scan.png" width="240" alt="Local correspondence heatmaps around a coarse map: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/local_correspondence-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/local_correspondence-10_00041_1-scan.png" width="240" alt="Local correspondence heatmaps around a coarse map: 10_00041_1 rectified scan"></a> |
| Horizontal-content detector with geometric integration | <a href="examples/architecture-comparison-v19/line_field-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/line_field-08_00010_1-scan.png" width="240" alt="Horizontal-content detector with geometric integration: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/line_field-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/line_field-08_00018_1-scan.png" width="240" alt="Horizontal-content detector with geometric integration: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/line_field-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/line_field-10_00041_1-scan.png" width="240" alt="Horizontal-content detector with geometric integration: 10_00041_1 rectified scan"></a> |
| Learned refinement conditioned on horizontal content | <a href="examples/architecture-comparison-v19/line_followup-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/line_followup-08_00010_1-scan.png" width="240" alt="Learned refinement conditioned on horizontal content: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/line_followup-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/line_followup-08_00018_1-scan.png" width="240" alt="Learned refinement conditioned on horizontal content: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/line_followup-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/line_followup-10_00041_1-scan.png" width="240" alt="Learned refinement conditioned on horizontal content: 10_00041_1 rectified scan"></a> |
| Unoriented straight-content detector with geometric fitting | <a href="examples/architecture-comparison-v19/straight_field-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/straight_field-08_00010_1-scan.png" width="240" alt="Unoriented straight-content detector with geometric fitting: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/straight_field-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/straight_field-08_00018_1-scan.png" width="240" alt="Unoriented straight-content detector with geometric fitting: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/straight_field-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/straight_field-10_00041_1-scan.png" width="240" alt="Unoriented straight-content detector with geometric fitting: 10_00041_1 rectified scan"></a> |
| Learned refinement conditioned on unoriented straight content | <a href="examples/architecture-comparison-v19/straight_followup-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/straight_followup-08_00010_1-scan.png" width="240" alt="Learned refinement conditioned on unoriented straight content: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/straight_followup-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/straight_followup-08_00018_1-scan.png" width="240" alt="Learned refinement conditioned on unoriented straight content: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/straight_followup-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/straight_followup-10_00041_1-scan.png" width="240" alt="Learned refinement conditioned on unoriented straight content: 10_00041_1 rectified scan"></a> |
| Dilated spatial U-Net with three-dimensional surface supervision | <a href="examples/architecture-comparison-v19/dilated_surface-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/dilated_surface-08_00010_1-scan.png" width="240" alt="Dilated spatial U-Net with three-dimensional surface supervision: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/dilated_surface-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/dilated_surface-08_00018_1-scan.png" width="240" alt="Dilated spatial U-Net with three-dimensional surface supervision: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/dilated_surface-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/dilated_surface-10_00041_1-scan.png" width="240" alt="Dilated spatial U-Net with three-dimensional surface supervision: 10_00041_1 rectified scan"></a> |
| Joint forward and inverse coordinate prediction | Rejected: Learned grid and RGB boundary do not have monotone correspondence | Rejected: Learned grid and RGB boundary do not have monotone correspondence | Rejected: Learned grid and RGB boundary do not have monotone correspondence |
| Independently trained projective-normalized U-Net | <a href="examples/architecture-comparison-v19/projective_unet-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/projective_unet-08_00010_1-scan.png" width="240" alt="Independently trained projective-normalized U-Net: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/projective_unet-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/projective_unet-08_00018_1-scan.png" width="240" alt="Independently trained projective-normalized U-Net: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/projective_unet-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/projective_unet-10_00041_1-scan.png" width="240" alt="Independently trained projective-normalized U-Net: 10_00041_1 rectified scan"></a> |
| Independent spatial source-correspondence prediction | <a href="examples/architecture-comparison-v19/spatial_correspondence-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/spatial_correspondence-08_00010_1-scan.png" width="240" alt="Independent spatial source-correspondence prediction: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/spatial_correspondence-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/spatial_correspondence-08_00018_1-scan.png" width="240" alt="Independent spatial source-correspondence prediction: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/spatial_correspondence-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/spatial_correspondence-10_00041_1-scan.png" width="240" alt="Independent spatial source-correspondence prediction: 10_00041_1 rectified scan"></a> |
| Global-context U-Net with projective and hinge augmentation | <a href="examples/architecture-comparison-v19/context_hinge_augmentation-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/context_hinge_augmentation-08_00010_1-scan.png" width="240" alt="Global-context U-Net with projective and hinge augmentation: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/context_hinge_augmentation-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/context_hinge_augmentation-08_00018_1-scan.png" width="240" alt="Global-context U-Net with projective and hinge augmentation: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/context_hinge_augmentation-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/context_hinge_augmentation-10_00041_1-scan.png" width="240" alt="Global-context U-Net with projective and hinge augmentation: 10_00041_1 rectified scan"></a> |
| Heuristic contrast, curved traces and physical ribbon | <a href="examples/architecture-comparison-v19/heuristic_ribbon-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/heuristic_ribbon-08_00010_1-scan.png" width="240" alt="Heuristic contrast, curved traces and physical ribbon: 08_00010_1 rectified scan"></a> | Rejected: The fitted sheet has folded-over or degenerate image cells | <a href="examples/architecture-comparison-v19/heuristic_ribbon-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/heuristic_ribbon-10_00041_1-scan.png" width="240" alt="Heuristic contrast, curved traces and physical ribbon: 10_00041_1 rectified scan"></a> |
| Independent selective state-space model | <a href="examples/architecture-comparison-v19/cross_state-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/cross_state-08_00010_1-scan.png" width="240" alt="Independent selective state-space model: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/cross_state-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/cross_state-08_00018_1-scan.png" width="240" alt="Independent selective state-space model: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/cross_state-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/cross_state-10_00041_1-scan.png" width="240" alt="Independent selective state-space model: 10_00041_1 rectified scan"></a> |
| Weight-free physical surface with content chains | <a href="examples/architecture-comparison-v19/cylinder-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/cylinder-08_00010_1-scan.png" width="240" alt="Weight-free physical surface with content chains: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/cylinder-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/cylinder-08_00018_1-scan.png" width="240" alt="Weight-free physical surface with content chains: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/cylinder-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/cylinder-10_00041_1-scan.png" width="240" alt="Weight-free physical surface with content chains: 10_00041_1 rectified scan"></a> |
| Weight-free physical surface: boundary control | <a href="examples/architecture-comparison-v19/cylinder_boundary-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/cylinder_boundary-08_00010_1-scan.png" width="240" alt="Weight-free physical surface: boundary control: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/cylinder_boundary-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/cylinder_boundary-08_00018_1-scan.png" width="240" alt="Weight-free physical surface: boundary control: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/cylinder_boundary-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/cylinder_boundary-10_00041_1-scan.png" width="240" alt="Weight-free physical surface: boundary control: 10_00041_1 rectified scan"></a> |
| Weight-free printed-conic isotropy | <a href="examples/architecture-comparison-v19/conic_isotropy-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/conic_isotropy-08_00010_1-scan.png" width="240" alt="Weight-free printed-conic isotropy: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/conic_isotropy-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/conic_isotropy-08_00018_1-scan.png" width="240" alt="Weight-free printed-conic isotropy: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/conic_isotropy-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/conic_isotropy-10_00041_1-scan.png" width="240" alt="Weight-free printed-conic isotropy: 10_00041_1 rectified scan"></a> |
| Printed-conic scanner: boundary-only control | <a href="examples/architecture-comparison-v19/conic_boundary-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/conic_boundary-08_00010_1-scan.png" width="240" alt="Printed-conic scanner: boundary-only control: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/conic_boundary-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/conic_boundary-08_00018_1-scan.png" width="240" alt="Printed-conic scanner: boundary-only control: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/conic_boundary-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/conic_boundary-10_00041_1-scan.png" width="240" alt="Printed-conic scanner: boundary-only control: 10_00041_1 rectified scan"></a> |
| RGB-inferred 3D sheet and camera | <a href="examples/architecture-comparison-v19/camera_sheet-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/camera_sheet-08_00010_1-scan.png" width="240" alt="RGB-inferred 3D sheet and camera: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/camera_sheet-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/camera_sheet-08_00018_1-scan.png" width="240" alt="RGB-inferred 3D sheet and camera: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/camera_sheet-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/camera_sheet-10_00041_1-scan.png" width="240" alt="RGB-inferred 3D sheet and camera: 10_00041_1 rectified scan"></a> |
| Conditional RGB geometry flow matching | <a href="examples/architecture-comparison-v19/flow_matching-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/flow_matching-08_00010_1-scan.png" width="240" alt="Conditional RGB geometry flow matching: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/flow_matching-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/flow_matching-08_00018_1-scan.png" width="240" alt="Conditional RGB geometry flow matching: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/flow_matching-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/flow_matching-10_00041_1-scan.png" width="240" alt="Conditional RGB geometry flow matching: 10_00041_1 rectified scan"></a> |
| Learned candidate-distortion energy | <a href="examples/architecture-comparison-v19/distortion_energy-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/distortion_energy-08_00010_1-scan.png" width="240" alt="Learned candidate-distortion energy: 08_00010_1 rectified scan"></a> | Rejected: The fitted sheet has folded-over or degenerate image cells | <a href="examples/architecture-comparison-v19/distortion_energy-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/distortion_energy-10_00041_1-scan.png" width="240" alt="Learned candidate-distortion energy: 10_00041_1 rectified scan"></a> |
| Categorical deformation patches | <a href="examples/architecture-comparison-v19/deformation_tokens-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/deformation_tokens-08_00010_1-scan.png" width="240" alt="Categorical deformation patches: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/deformation_tokens-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/deformation_tokens-08_00018_1-scan.png" width="240" alt="Categorical deformation patches: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/deformation_tokens-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/deformation_tokens-10_00041_1-scan.png" width="240" alt="Categorical deformation patches: 10_00041_1 rectified scan"></a> |
| Weight-free image-domain harmonic coordinates | <a href="examples/architecture-comparison-v19/image_domain-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/image_domain-08_00010_1-scan.png" width="240" alt="Weight-free image-domain harmonic coordinates: 08_00010_1 rectified scan"></a> | Rejected: The source-domain mesh contains a collapsed or folded face | <a href="examples/architecture-comparison-v19/image_domain-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/image_domain-10_00041_1-scan.png" width="240" alt="Weight-free image-domain harmonic coordinates: 10_00041_1 rectified scan"></a> |
| Weight-free whitespace geometry | <a href="examples/architecture-comparison-v19/whitespace-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/whitespace-08_00010_1-scan.png" width="240" alt="Weight-free whitespace geometry: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/whitespace-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/whitespace-08_00018_1-scan.png" width="240" alt="Weight-free whitespace geometry: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/whitespace-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/whitespace-10_00041_1-scan.png" width="240" alt="Weight-free whitespace geometry: 10_00041_1 rectified scan"></a> |
| Whitespace scanner: boundary-only control | <a href="examples/architecture-comparison-v19/whitespace_boundary-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/whitespace_boundary-08_00010_1-scan.png" width="240" alt="Whitespace scanner: boundary-only control: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/whitespace_boundary-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/whitespace_boundary-08_00018_1-scan.png" width="240" alt="Whitespace scanner: boundary-only control: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/whitespace_boundary-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/whitespace_boundary-10_00041_1-scan.png" width="240" alt="Whitespace scanner: boundary-only control: 10_00041_1 rectified scan"></a> |
| Weight-free stroke-width geometry | <a href="examples/architecture-comparison-v19/stroke_width-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/stroke_width-08_00010_1-scan.png" width="240" alt="Weight-free stroke-width geometry: 08_00010_1 rectified scan"></a> | Rejected: Contrast boundary chart contains a foldover | <a href="examples/architecture-comparison-v19/stroke_width-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/stroke_width-10_00041_1-scan.png" width="240" alt="Weight-free stroke-width geometry: 10_00041_1 rectified scan"></a> |
| Stroke-width scanner: boundary-only control | <a href="examples/architecture-comparison-v19/stroke_boundary-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/stroke_boundary-08_00010_1-scan.png" width="240" alt="Stroke-width scanner: boundary-only control: 08_00010_1 rectified scan"></a> | Rejected: Contrast boundary chart contains a foldover | <a href="examples/architecture-comparison-v19/stroke_boundary-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/stroke_boundary-10_00041_1-scan.png" width="240" alt="Stroke-width scanner: boundary-only control: 10_00041_1 rectified scan"></a> |
| Weight-free triangulated sheet: three-case probe | <a href="examples/architecture-comparison-v19/heuristic_mesh_probe-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/heuristic_mesh_probe-08_00010_1-scan.png" width="240" alt="Weight-free triangulated sheet: three-case probe: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/heuristic_mesh_probe-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/heuristic_mesh_probe-08_00018_1-scan.png" width="240" alt="Weight-free triangulated sheet: three-case probe: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/heuristic_mesh_probe-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/heuristic_mesh_probe-10_00041_1-scan.png" width="240" alt="Weight-free triangulated sheet: three-case probe: 10_00041_1 rectified scan"></a> |
| Weight-free ink-coding optimization | <a href="examples/architecture-comparison-v19/ink_coding-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/ink_coding-08_00010_1-scan.png" width="240" alt="Weight-free ink-coding optimization: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/ink_coding-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/ink_coding-08_00018_1-scan.png" width="240" alt="Weight-free ink-coding optimization: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/ink_coding-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/ink_coding-10_00041_1-scan.png" width="240" alt="Weight-free ink-coding optimization: 10_00041_1 rectified scan"></a> |
| Ink-coding scanner: boundary-only control | <a href="examples/architecture-comparison-v19/ink_coding_boundary-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/ink_coding_boundary-08_00010_1-scan.png" width="240" alt="Ink-coding scanner: boundary-only control: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/ink_coding_boundary-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/ink_coding_boundary-08_00018_1-scan.png" width="240" alt="Ink-coding scanner: boundary-only control: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/ink_coding_boundary-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/ink_coding_boundary-10_00041_1-scan.png" width="240" alt="Ink-coding scanner: boundary-only control: 10_00041_1 rectified scan"></a> |
| RGB kernel operator | <a href="examples/architecture-comparison-v19/rgb_kernel-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/rgb_kernel-08_00010_1-scan.png" width="240" alt="RGB kernel operator: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/rgb_kernel-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/rgb_kernel-08_00018_1-scan.png" width="240" alt="RGB kernel operator: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/rgb_kernel-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/rgb_kernel-10_00041_1-scan.png" width="240" alt="RGB kernel operator: 10_00041_1 rectified scan"></a> |
| Appearance experiment: natural control | <a href="examples/architecture-comparison-v19/appearance_natural-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/appearance_natural-08_00010_1-scan.png" width="240" alt="Appearance experiment: natural control: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/appearance_natural-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/appearance_natural-08_00018_1-scan.png" width="240" alt="Appearance experiment: natural control: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/appearance_natural-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/appearance_natural-10_00041_1-scan.png" width="240" alt="Appearance experiment: natural control: 10_00041_1 rectified scan"></a> |
| Appearance experiment: independent textures | <a href="examples/architecture-comparison-v19/appearance_texture-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/appearance_texture-08_00010_1-scan.png" width="240" alt="Appearance experiment: independent textures: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/appearance_texture-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/appearance_texture-08_00018_1-scan.png" width="240" alt="Appearance experiment: independent textures: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/appearance_texture-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/appearance_texture-10_00041_1-scan.png" width="240" alt="Appearance experiment: independent textures: 10_00041_1 rectified scan"></a> |
| Appearance experiment: paired invariance | <a href="examples/architecture-comparison-v19/appearance_paired-08_00010_1-scan.png"><img src="examples/architecture-comparison-v19/appearance_paired-08_00010_1-scan.png" width="240" alt="Appearance experiment: paired invariance: 08_00010_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/appearance_paired-08_00018_1-scan.png"><img src="examples/architecture-comparison-v19/appearance_paired-08_00018_1-scan.png" width="240" alt="Appearance experiment: paired invariance: 08_00018_1 rectified scan"></a> | <a href="examples/architecture-comparison-v19/appearance_paired-10_00041_1-scan.png"><img src="examples/architecture-comparison-v19/appearance_paired-10_00041_1-scan.png" width="240" alt="Appearance experiment: paired invariance: 10_00041_1 rectified scan"></a> |

## Direct spatial U-Net experiment

`DenseBackwardUNet` predicts a paper-to-photo sampling field and relative shape
from the isolated RGB foreground and predicted mask. It preserves spatial
features through U-Net skip connections. The initial pixel-unshuffle operation
retains the values in each 2 × 2 input block as channels before learned
convolutions. Residual blocks use group normalization, and dilated bottleneck
blocks provide broader spatial context.

This experiment removes the learned coordinate-query decoder, Fourier
positional encoding and globally pooled image vector. It therefore tests a
substantially different representation from the query baseline. A fixed paper
lattice samples the predicted field by interpolation. The model predicts
coordinates and relative shape; the existing geometric resampler supplies RGB.

The 512-pixel configuration has 6,357,285 parameters. Its 12,000-step run on the
verified mixed Doc3D/UVDoc corpus selected step 12,000. It saw 47,962 page
compositions: 30,161 UVDoc and 17,801 Doc3D. All 1,231 available training IDs
appeared. Training took 6,208.3 seconds on the RTX 3070 and allocated a peak of
1,229,294,592 CUDA bytes.

Complete native evaluation accepted 125 of 126 captures, with a source-pixel
median of 5.685 and p95 of 22.770, including the rejection penalty. This improves
the query model's median, while its p95 is slightly higher. The model fails both
accuracy thresholds. The selected scanner checkpoints remain unchanged.
Evaluation examples for `08_00010_1` and `08_00018_1` are saved under
`artifacts/oneshotscan-native-direct-unet512-eval-v1/examples`.

The training entry point is shared:

```bash
python -m oneshotscan.geometry.map_training \
  --architecture unet --dense-channels 32 \
  --manifest /path/to/verified-native-detail/manifest.json \
  --boundary /path/to/boundary.pt \
  --native-rgb-root /path/to/uvdoc/rgb \
  --output /path/to/new-experiment \
  --input-size 512 --batch-size 4 --steps 12000 \
  --learning-rate 0.0005 --topology-weight 0.5
```

`--architecture recurrent` selects the recurrent alternative. Its encoder width,
image-vector dimension, spatial features, neighborhood features and update count
are configurable. The shared trainer records configuration, sources, checkpoint
recovery state and native-unit validation results. Evaluator scripts accept
`--grid-backend unet` with an explicit checkpoint to assess the direct model
through the complete geometric resampling path.

The current topology loss checks the Jacobian at all four corners of each
bilinear cell. Two triangle-area checks alone can miss a cell with a locally
reversed corner. Native raw-grid selection uses the four-corner check as well.
This training safeguard supplements the scanner's existing overlap, page
coverage and source-mask checks.

## Image-aligned paper-coordinate U-Net

`DenseForwardUNet` predicts normalized paper coordinates and relative shape at
each image location. Its spatial features stay aligned with the foreground
through the encoder and decoder. A learned upsampling head returns the field at
the 512 × 512 input resolution. This formulation has 6,361,620 parameters and
shares the direct backward model's spatial backbone.

A classical least-squares fit inverts the predicted image-to-paper observations
into a paper-to-photo sampling map. It uses up to 8,192 deterministic foreground
samples and up to 1,024 foreground-edge samples. Predictions outside the paper
coordinate domain are excluded and counted in diagnostics. The fit retains the
scanner's page-coverage, overlap and source-mask checks. Saved examples include
the actual image locations and their predicted paper coordinates.

Training combines dense image-aligned UV labels with supervision at known
material locations. The local Jacobian of the reference map converts UV
residuals into approximate source displacements for the training loss.
Annotations are used only for supervision and scoring. Qualification still
requires measuring the inverted map in native source pixels across all 126
captures, including failures.

The forward U-Net completed 12,000 steps from initialization with the same
512-pixel inputs, batch size four and training corpus as the backward U-Net.
Its selected checkpoint is step 11,000. Training saw 47,962 page compositions
and took 6,378.2 seconds, with 1,298,940,416 peak allocated CUDA bytes.

Complete native evaluation accepts 104 of 126 captures. Source-pixel mapping
error is 7.417 at the median. The 22 rejection penalties determine the p95 of
2202.907 source pixels. Accepted scans replay source-pixel resampling exactly.
The image-aligned formulation performs worse than the backward U-Net in this
experiment. Neither meets the accuracy target, and the selected scanner remains
unchanged. The forward model uses `--architecture unet-forward`; full pipeline
evaluation uses `--grid-backend unet-forward`.

## Training-fit diagnostic

A separate audit evaluates a fixed, source-balanced subset of 128 training
captures and all 126 validation captures in the prepared 640 × 640 image frame.
It freezes augmentation per capture and retains the original training and
validation texture families. Predicted RGB boundaries are the only boundary
inputs. Annotations supply post-inference scores.

For the 64 UVDoc training captures, raw-map median and p95 errors are 2.513 and
8.064 cache pixels. Validation median and p95 errors are 2.568 and 9.301 cache
pixels. None of these UVDoc maps is rejected. Twenty of the 64 sampled Doc3D
training maps fold or overlap and receive full-image diagonal penalties. These
measurements show substantial errors on training examples as well as validation
examples. They motivate examining representation, optimization, supervision and
generalization. Cached-frame diagnostic scores cannot qualify the native-photo
accuracy target.

## Explicit source-location prediction

The spatial-correspondence model assigns each canonical paper point a probability
distribution over source-image feature cells. A spatial encoder retains local
image features, and attention supplies image-wide context. The distribution's
expected location initializes each sampling coordinate. Two spatially conditioned
residual updates refine the coordinates and relative surface. Bilinear
source-cell cross-entropy supplements the continuous coordinate and surface
losses. The scanner samples document pixels from the original photograph.

A fixed eight-page training-fit test compares this architecture with the direct
U-Net. It uses four Doc3D and four UVDoc training samples, predicted RGB boundaries,
128 × 128 model inputs and 750 optimization steps per model. Both models predict
an 89 × 61 map. Scores below measure raw coordinate errors in the prepared
640 × 640 image frame.

| Architecture | Parameters | Training median (cache px) | Training p95 (cache px) |
| --- | --- | --- | --- |
| Direct U-Net control | 3,578,717 | 0.210 | 0.732 |
| Spatial correspondence | 1,647,657 | 0.397 | 0.904 |

The U-Net has lower p95 error on these eight training samples. Neither result
assesses generalization or qualifies the native-photo accuracy target. This
diagnostic uses no validation captures and does not run the scanner's full-page
boundary and coverage checks. The [training-fit receipt](spatial-correspondence-learnability.json)
records the selected samples, input hashes and exact measurements.

The full-corpus spatial-correspondence model has 2,450,665 parameters and was
trained from scratch for 25,000 steps. The run selected step 24,000 after seeing
99,953 page compositions: 63,298 Doc3D and 36,655 UVDoc, covering all 2,111
training sample IDs. Its checkpoint contains no embedded coarse mapper.

The native evaluation accepted 125 of 126 captures. With the rejected capture
included, source-photo mapping error is 5.147 pixels at the median and 21.578
pixels at p95. Source-pixel resampling replays exactly on accepted captures.
These results miss the accuracy target; the selected scanner assets remain
unchanged.

## Dilated spatial model with surface supervision

This model uses dilated residual blocks and a multiscale dilation pyramid at
one-eighth input resolution. Separate heads predict paper-to-photo coordinates
and relative three-dimensional surface shape. Training adds surface-position
and normal supervision to the coordinate and topology losses. The model has
2,354,149 parameters and receives RGB with its predicted foreground mask.

The 25,000-step run selected step 13,000. It saw 99,953 page compositions:
63,298 Doc3D and 36,655 UVDoc, covering all 2,111 training IDs. The completed
native evaluation accepted 125 of 126 captures. Including the rejected capture,
the source-photo mapping median is 6.071 pixels and p95 is 23.697 pixels.
Fold-region errors are 8.504 pixels at the median and 58.019 pixels at p95;
page-margin errors are 4.481 and 19.896 pixels. These results fail both accuracy
thresholds and do not improve on the global-context model's 5.290-pixel median
and 21.495-pixel p95.

The comparison table includes this model's scans for the same three captures.
Source-pixel resampling replays exactly for every accepted scan. The selected
scanner checkpoints remain unchanged.

## Global and local mapping errors

An annotation-assisted audit of the global-context U-Net measures how much error
remains after correcting global position and perspective. It fits a translation,
an affine transform or a homography to reference correspondences on a 13 × 9
lattice, then scores each aligned prediction on a 177 × 121 lattice. Results pool
all scoring points across the 126 native captures and use original source-photo
pixels.

| Diagnostic alignment | Median | p95 | Fold-region p95 |
|---|---:|---:|---:|
| None: raw predicted coordinates | 5.287 px | 20.297 px | 33.834 px |
| Annotation-fitted translation | 4.078 px | 14.546 px | 24.151 px |
| Annotation-fitted affine transform | 3.236 px | 11.511 px | 20.492 px |
| Annotation-fitted homography | 2.892 px | 10.331 px | 17.722 px |

The scanner has no access to the reference correspondences used for these fits.
Aligned scores are diagnostic and cannot qualify the scanner for the native-photo
accuracy target. The audit scores raw grid predictions before the scanner's
boundary recovery and resampling; all 126 raw grids pass the local orientation
check.

The residual 10.331 px p95 after homography alignment, including 17.722 px in fold
regions, indicates that reaching the target also requires better nonrigid
correction. The numerical summary, input hashes and complete-report checksum are
recorded in [the diagnostic receipt](architecture-error-modes.json).

## Fixed-input optimization control

The global-context U-Net was optimized for 500 steps on two fixed training
compositions: one Doc3D page and one UVDoc page. Each used its predicted RGB
boundary and a prepared 640 × 640 photograph. No validation sample was used in
this control, and its weights were not selected for the scanner.

Both objectives started from the same checkpoint, with a pooled mapping median
of 2.577 pixels and p95 of 11.584 pixels. Their final errors were:

| Training objective | Median, prepared-photo pixels | p95, prepared-photo pixels |
| --- | ---: | ---: |
| Existing mapping objective | 0.118 | 0.259 |
| Point-coordinate mean squared error | 0.112 | 0.280 |

All predicted grid cells retained positive orientation. These measurements show
that both objectives can fit these two training maps. They do not measure
performance on unseen pages or qualify the native-photo target. The
[control receipt](geometry-training-fit.json) records the case IDs, input hashes,
per-case errors and complete-report checksum.

A second control used eight fixed training captures, split equally between
Doc3D and UVDoc. Both objectives started from identical random weights and ran
for 2,500 steps with the same inputs and optimizer schedule. Inputs were
512-pixel resizes of the prepared 640 × 640 RGB compositions, with boundaries
predicted from RGB. The [eight-capture receipt](geometry-training-fit-eight.json)
records the inputs, hashes and complete report.

| Training objective | Median, prepared-photo pixels | p95, prepared-photo pixels |
| --- | ---: | ---: |
| Existing mapping objective | 0.174 | 0.542 |
| Point-coordinate mean squared error | 0.194 | 0.561 |

These scores show that the network can fit this small training set to subpixel
accuracy. They do not measure native-photo or held-out accuracy, establish the
cause of the full-corpus errors, or qualify the scanner for the target.

## Global spatial context experiment

The direct-map backbone now supports spatial self-attention, optional
two-dimensional position embeddings and optional image-coordinate input
channels. Attention retains an output token for every bottleneck location. It
can connect distant page regions without pooling the image into one vector. At
512-pixel input resolution, the attention stage operates on a 16 × 16 spatial
field. The switches allow matched experiments with and without explicit
positions and global context.

The [DocTr paper](https://arxiv.org/abs/2110.12942) and
[official repository](https://github.com/fh2019ustc/DocTr) describe global
attention for predicting geometric displacement fields. This supplies an
architectural motivation for the experiment; our implementation and training
remain separate. No external pretrained weights are used.

The 48-channel model completed 25,000 training steps with four attention blocks,
learned XY position embeddings and image-coordinate channels on the expanded
Doc3D/UVDoc corpus. It has 21,543,605 parameters and selected step 21,000. Training
saw 99,953 page compositions: 63,298 Doc3D and 36,655 UVDoc. All 2,111 training
sample IDs appeared. Recorded training time across resumed invocations was
14,357.7 seconds, with a peak allocated CUDA memory of 2,026,580,480 bytes.

Full native evaluation accepted 125 of 126 captures. Mapping error, including
the rejection penalty, is 5.290 source pixels at the median and 21.495 at p95.
Accepted scans reproduce the recorded source-pixel resampling exactly. The
model fails both accuracy thresholds, and the default scanner remains
unchanged. Its larger network, longer training and broader corpus differ from
the direct U-Net baseline, so this comparison cannot attribute the improvement
to attention alone.


## Paper-space cross-attention and aligned refinement

`PaperAttentionMap` keeps a spatial image representation and predicts a
paper-to-photo sampling map. At 512-pixel input resolution, 16 × 16 paper tokens
read all 16 × 16 image tokens through four cross-attention layers. Each paper
token also exchanges information with the other paper tokens. A learned MLP
encodes normalized paper coordinates; this model uses no Fourier bands or
ROI-sampled coordinate queries.

The model first predicts a coarse source-coordinate map. Three refinement
stages increase its resolution to 32 × 32, 64 × 64 and 128 × 128. At each stage,
the decoder samples spatial image features at the currently predicted source
locations. This aligns image detail with the estimated paper geometry before
predicting the next correction. The training loss supervises all four stages.
The final field is interpolated onto the 89 × 61 material lattice used by the
geometric resampler. The predicted coordinates remain unclipped so training and
inference guards can detect invalid geometry.

This experiment tests whether explicit alignment between paper locations and
image features helps beyond a U-Net whose skip features remain image-aligned.
It has 10,467,860 parameters. Its 512-pixel CUDA optimizer preflight, with batch
size four, allocated a peak of 1,293,577,728 bytes and produced finite gradients
for every parameter. These checks establish numerical behavior only.

The completed 25,000-step run selected step 20,000. It saw 99,953 page
compositions, including 63,298 Doc3D and 36,655 UVDoc compositions, and all 2,111
training IDs. Total training time across resumed invocations was 15,106.7 seconds;
peak allocated CUDA memory was 1,433,119,232 bytes.

The full native evaluation accepts 125 of 126 captures. Its source-photo mapping
median is 5.446 pixels and p95 is 21.103 pixels, including the rejected capture's
penalty. Source-pixel resampling replays exactly on accepted scans. This model
fails the accuracy target and leaves the selected scanner checkpoints unchanged.

## Position-free control

A second global-context U-Net removes both learned XY position embeddings and
image-coordinate input channels. It keeps the 48-channel backbone, four attention
blocks, expanded corpus, seed, 512-pixel input and 25,000-step budget of the
completed global-context experiment. This tests the two explicit positional
inputs together; it cannot separate their individual effects. Training and full
native evaluation are pending. The runs use different CIP GPU models, so their
wall-clock durations are not a matched hardware comparison.

## Crease-defined regions

`FoldRegionMap` adds learned straight crease lines and piecewise-affine
corrections to the global-context U-Net's smooth sampling field. Its crease head
reads spatial features from the entire isolated foreground and predicts 12 line
locations, their presence probabilities and five correction amplitudes per line.
Those amplitudes adjust the two sampling coordinates and three relative surface
coordinates. This configuration has 21,765,141 parameters.

Each line contributes a ReLU hinge: its value is continuous on the crease, while
its one-sided derivatives can differ. Twelve lines can divide the paper into at
most 79 regions. The additive hinge coefficients couple those regions; this is
an approximation to independently predicted regional grids. Curved folds and
creased segments remain limitations of the straight-line representation.

A separate Gaussian field around the predicted lines receives auxiliary
supervision from changes in the training surface normals. Degenerate surface
locations have no fold label. The auxiliary loss has weight 0.2. Fold annotations
are excluded from inference inputs, and the Gaussian detection width does not
soften the geometric hinge.

The current rectifier receives a 177 × 121 lattice sampled from this continuous
field. Interpolation across its cells can still blur a crease that falls between
samples. The experiment tests the learned crease representation with that
remaining resampling limitation. The expanded-corpus run completed 25,000 steps
and selected step 24,000. It saw 99,953 page compositions and all 2,111 training
sample IDs. Peak allocated CUDA memory was 2,036,127,232 bytes.

Full native evaluation accepted 125 of 126 captures, with a source-pixel median
of 6.364 and p95 of 24.020, including the rejected capture. In regions where
adjacent surface normals turn by at least 10 degrees, the median is 9.682 pixels
and p95 is 60.754 pixels. This configuration does not improve on the completed
global-context baseline. The three shared examples are included above. The
straight-line crease model and its lattice interpolation remain inadequate for
the accuracy target.

## Paired RGB-content supervision

Two 6,000-step continuations start from the same trained global-context U-Net.
They share the expanded corpus, seed 743, predicted boundary, 512-pixel input,
batch size four and learning rate 0.00005. The control retains the coordinate
and topology objectives. The second run adds a loss with weight 20 on paired
warps of the training RGB at 256 pixels, comparing multiscale intensities and
image gradients. Reference geometry supplies the training warp and its support.
The scanner's inference inputs remain ordinary RGB and the RGB-predicted mask.

Each run sees 23,989 page compositions across its 6,000-step budget and selects
the checkpoint from step 2,000. Complete native evaluation accepts 125 captures
in each run.
The control's source-pixel median and p95 are 5.363 and 21.387; the content-loss
run scores 5.414 and 21.681. This matched trial provides no aggregate mapping
improvement from the added content loss. Material-line curvature changes are
small and use a separate 1000-pixel-long-edge frame. The receipt retains those
line scores and the fold, margin and interior errors. Neither run meets the
native accuracy target.

## Integrated derivative-map experiment

`DifferentialBackwardMap` predicts coordinate anchors and local derivatives of
the paper-to-photo sampling map from spatial RGB features. A differentiable
screened least-squares integration combines the derivatives with the anchors.
The derivatives can change abruptly across a crease while the integrated map
remains continuous. The final 177 × 121 lattice still feeds the classical
source-pixel resampler.

The implementation tests exact reconstruction of a sharp piecewise-linear fold,
stationarity of the least-squares solution for inconsistent derivatives and
backpropagation through the encoder and derivative heads. Warm starts preserve
the learned coordinate function at shared lattice locations when the output
resolution changes. These are implementation checks.

Complete native evaluation accepts 49 of 126 captures and rejects 77. Rejection
penalties determine both the median and p95 mapping errors: each is 2202.907
source pixels. Recorded source-pixel resampling replays exactly for accepted
scans. All three shared gallery cases are rejected for folded or overlapping
boundary cells. This configuration fails the accuracy target and leaves the
selected scanner unchanged.

## Rectified-RGB residual geometry

`RectifiedResidualMap` uses the trained global-context U-Net as a frozen coarse
map. It samples the isolated RGB foreground into that map's paper frame. A
second U-Net receives the sampled RGB, its support, the coarse sampling and
relative-surface coordinates, and local map derivatives. It predicts bounded
coordinate corrections on a 177 × 121 lattice. The final scan still samples the
original photograph through the corrected map; this model has no RGB output head.

The completed trial uses 27,912,410 parameters, including 6,368,805 trainable
parameters in the residual network. It trains for 12,000 steps on 47,978 mixed
Doc3D/UVDoc compositions and sees all 2,111 training sample IDs. Model selection
chooses step 8,000. Training takes 7,284.3 seconds and allocates a peak of
1,362,396,160 CUDA bytes. These counts describe the trained configuration; the
earlier, smaller implementation preflight used 25,130,962 total parameters.

The full native evaluation accepts 125 captures and rejects one. Including that
failure, the source-photo mapping error is 5.180 pixels median and 21.414 pixels
p95. Horizontal material-line curvature is 1.490 pixels median and 3.541 pixels
p95; vertical curvature is 1.350 and 3.555 pixels. These line scores use a
1000-pixel output long edge and are conditional on accepted scans. Every accepted
scan passes exact source-pixel replay.

The checkpoint audit confirms that the coarse weights are identical to the
global-context U-Net's weights. On the three shared examples, the residual model
changes the raw coarse map by p95 distances of 1.590, 2.662 and 1.441 native
source pixels. This trial tests learned refinement of that mapper. It fails the
accuracy target and leaves the selected scanner unchanged. Its full-resolution
outputs appear in the comparison table above.

## Projective normalization before coordinate prediction

`ProjectiveBackwardMap` estimates a quadrilateral from the RGB-predicted mask
and samples the isolated foreground into a canonical view. Its bounds include
all external foreground contours, with 2.5% padding on each side. This retains
protruding folds and disconnected foreground components during normalization.
Transforms whose denominators approach or cross zero in the model's prediction
domain fall back to the original input frame.

A U-Net receives the canonical RGB and mask and predicts a 177 × 121 sampling
field with relative surface coordinates. Composing that field with the inverse
projective transform restores coordinates in the photograph. The final scan
samples the original pixels through this composed map. The network has no RGB
output head.

All 6,359,845 parameters start from an independent initialization. The model
shares the spatial U-Net building blocks used in earlier trials, but it has no
pretrained coarse mapper. This tests whether removing boundary-estimated
perspective before learning the remaining deformation improves coordinate
prediction. It differs from the rectified-RGB residual model, which depends on
a frozen learned coarse map.

The independently trained projective-normalized U-Net completed 25,000 steps on
the expanded Doc3D/UVDoc corpus, using 512-pixel inputs and batches of four. Its
6,359,845 parameters were trained on 99,953 page compositions: 63,298 from Doc3D
and 36,655 from UVDoc. The run included all 2,111 training sample IDs. Step 20,000
was selected using raw native-grid validation.

The complete native evaluation accepted 122 of 126 captures. Including the four
rejected captures in the scores, the source-photo mapping error was 5.998 pixels
at the median and 38.577 pixels at p95. Accepted scans reproduced the recorded
source-pixel resampling exactly. This experiment missed the accuracy target and
had higher aggregate errors than the global-context U-Net. The shared visual
table includes its outputs for the same curled, folded and landscape pages.

## Local source-correspondence heatmaps

`LocalCorrespondenceMap` replaces direct coordinate residuals with a distribution
over candidate source locations around each coarse prediction. Three stages
search 49 candidates per material location, using offsets spaced by 8, 4 and 2
input pixels. Gaussian target distributions supervise every queried location,
including those whose reference correspondence falls outside the search window.
The frozen global-context model supplies the coarse map. The final coordinates
feed the same source-pixel resampler and geometric validity checks.

The 8,000-step training trial used all 2,111 mixed Doc3D and UVDoc training
sample IDs. The complete native evaluation accepted 125 of 126 captures.
With the rejected capture retained in the scores, source-pixel mapping error
was 5.265 pixels at the median and 21.519 pixels at p95. Within the annotated
fold regions, the corresponding errors were 8.236 and 56.097 pixels. The
global-context coarse model scored 5.290 pixels at the median and 21.495 pixels
at p95. The three shared examples above show the remaining distortion. The
selected scanner checkpoints remain unchanged.

## Horizontal text flow and rules

`LineFieldMap` predicts a direction and confidence for content expected to run
horizontally on flat paper. Its input contains the coarsely rectified RGB
foreground and the coarse geometry. Training projects horizontal ink-band
proxies through the reference geometry to obtain direction targets. The proxies
have no manually labelled text baselines.

The geometric route integrates the predicted directions into a vertical paper
coordinate correction. It preserves the top and bottom endpoints and enforces
monotonicity. Horizontal coordinates remain those of the coarse model. A single
family of horizontal constraints leaves horizontal distortion and spacing
ambiguous, so this route depends on the coarse geometry for those quantities.

The horizontal detector's 8,000-step run selected step 1,000. It saw 15,993
training compositions: 10,134 Doc3D and 5,859 UVDoc. All 2,111 training IDs
appeared. The full native evaluation accepted 125 of 126 captures. Including the
rejected capture, the source-pixel median was 5.254 and p95 was 21.493. Fold-region
errors were 8.263 and 55.573 pixels. The coarse model alone scored 5.290 and
21.495 pixels, so this experiment leaves most geometric error unresolved.
The learned horizontal-content refinement accepted 125 of 126 captures. Its
source-pixel median was 5.234 and p95 was 21.426, including the rejected capture.
Fold-region median and p95 errors were 8.330 and 56.515 pixels. The 8,000-step
run selected step 5,000 and saw all 2,111 training IDs across 15,993 Doc3D/UVDoc
compositions. These results leave most of the coarse model's error unresolved.

The learned route, `--architecture line-followup`, gives the predicted directions
and confidence to a coordinate-residual U-Net alongside the coarse RGB and
geometry. The detector and coarse model remain frozen. Its zero-initialized
residual head initially reproduces the unadjusted coarse map, allowing the
experiment to measure whether the detected content helps the refinement.
The scanner samples original RGB pixels after predicting the final coordinates.

## Straight content at arbitrary orientations

`StraightFieldMap` predicts local unoriented tangents and confidence, represented
by cosine and sine of twice the tangent angle. This representation treats a
line and its reversed direction identically. Training uses oriented ink-band
proxies from the known flat training texture, projected through the reference
geometry. The proxies lack semantic straightness annotations; curved graphics
can be mistaken for intrinsically straight content.

The geometric route traces the predicted tangent field inside the foreground.
It alternates between fitting a straight line to each trace and fitting a
regularized two-dimensional paper-coordinate warp to the trace constraints.
The perimeter stays fixed, and unsupported areas retain the coarse map.
Displacement and positive-Jacobian checks limit invalid corrections. With
insufficient confident traces, the method retains its coarse prediction.
Straightness alone leaves absolute geometry ambiguous.

The learned route, `--architecture straight-followup`, supplies both tangent
channels and confidence to the same residual architecture used for horizontal
content. It has 16 input channels: 13 coarse RGB/geometry channels and three
predicted cue channels. The horizontal variant has 15. Checkpoints record the
detector type, and the scanner rejects a checkpoint paired with the wrong
backend. Both variants predict sampling coordinates and have no RGB output head.

Tests cover direction reversal, rotated straight content, curved traces in two
directions, fixed page boundaries, inverse-map round trips and missing cues.
Learned-route tests verify cue channels, encoder gradients, frozen detector
weights and strict checkpoint loading.

The arbitrary-direction detector and geometric fitter accepted 125 of 126
captures, with a source-pixel median of 5.460 and p95 of 21.677. Fold-region
errors were 8.329 and 55.871 pixels. Its 8,000-step run saw the same training
composition counts and selected step 8,000. This configuration did not improve
the coarse model's aggregate mapping accuracy.

The learned arbitrary-direction follow-up accepted 125 of 126 captures, with
a source-pixel median of 5.255 and p95 of 21.370. Fold-region errors were
8.330 and 56.680 pixels. Its 8,000-step run selected step 3,000 and used
31,503,173 parameters. This result remains above the accuracy target.

## Connected-curve fitting diagnostic

A matched audit compares four fitters using identical curves traced from the
RGB-predicted tangent field. Each curve represents content assumed to be straight
in paper coordinates; its photographed shape can bend or have sharp corners.
The piecewise-affine fitters use a triangulated mesh with independent affine
transforms on adjacent triangles. Positions agree along shared edges, while
local derivatives can change abruptly. The resulting coordinates are used
directly, without a subsequent global spline fit.

| Fitter | Source median (px) | Source p95 (px) |
| --- | --- | --- |
| Learned coarse mapping | 5.285 | 20.293 |
| Smooth warp with fixed perimeter | 5.449 | 20.442 |
| Piecewise-affine mesh with fixed perimeter | 5.567 | 21.282 |
| Piecewise-affine mesh with sliding perimeter | 5.631 | 21.564 |

All four methods were scored on the same 126 native captures and rejected none.
These diagnostic scores measure raw maps before the scanner fits the full-page
boundary. They cannot be compared directly with the completed pipeline table.
Geometry annotations supply scores only; the fitters receive RGB-predicted curves.

The mesh fitters did not improve aggregate accuracy in this comparison. Every
fitter shares the same trace associations, so the experiment does not separate
association errors from errors in the fitting objective. The tracer's 30-degree
turn limit can interrupt sharply kinked content. Straightness constraints also
leave absolute position and distances along a line undetermined. These remain
limitations of this implementation when interpreting its negative result.

## Joint forward and inverse coordinate prediction

This experiment predicts photo-to-paper and paper-to-photo coordinate fields
from shared spatial features. During training, both fields receive coordinate
supervision and a cycle-consistency loss. Inference uses three safeguarded Newton
steps to refine source coordinates against the predicted photo-to-paper field.
The image is resampled geometrically from those coordinates.

The 8,008,237-parameter model completed 25,000 training steps on the expanded
Doc3D/UVDoc corpus. It saw 99,953 compositions and all 2,111 training sample IDs.
The selected checkpoint is step 1,000. Its raw-grid validation already fails,
and the complete scanner rejects all 126 native captures because the learned
grid and RGB boundary lack monotone correspondence. With those failures retained,
both median and p95 mapping errors equal the 2202.907-pixel source-image diagonal.
This training run diverged and produced no usable scans. It cannot support a
quality claim for the joint formulation.

## Ideal straight-cue diagnostic

An annotation-assisted audit supplies the horizontal and unoriented geometric
fitters with direction, confidence and support derived from reference geometry
and flat-texture proxies. The coarse mapping and foreground boundary are still
predicted from ordinary RGB. Reference cues are used only in this diagnostic.

The audit scores a 177 × 121 material lattice across all 126 native captures.
Unsupported cue regions retain the coarse mapping, and failed captures receive
source-image diagonal penalties. All three methods produce raw maps for all
126 captures in this audit.

| Raw-map diagnostic | Median, native source pixels | p95, native source pixels |
| --- | ---: | ---: |
| Learned coarse mapping | 5.285 | 20.293 |
| Annotation-derived horizontal cues with geometric fitting | 5.166 | 20.130 |
| Annotation-derived unoriented cues with geometric fitting | 5.400 | 20.452 |

These scores precede full-page boundary fitting and topology qualification.
They cannot qualify the ordinary-photo scanner. The small changes with
annotation-derived cues show a limitation of these particular geometric
fitters; they leave most of the coarse mapping error unresolved. Learned
follow-up networks and different fitting formulations need separate evaluation.
The [diagnostic receipt](straight-cue-limit-audit.json) records the exact
measurements, input hashes and full-report checksum.

## Broader Doc3D training corpus

An additional 1,280 matched Doc3D records were downloaded from the same pinned
release, with zero overlap with the first 640 downloaded records. Preparation
accepted 880 and rejected 400. The resulting mixed manifest contains 1,337
Doc3D and 774 UVDoc training samples. The 126 UVDoc validation captures, their
IDs, geometry groups, content hashes and resolved cache files are unchanged.

For every accepted new sample, cached RGB equals a direct 640-pixel resize of
its verified native RGB file. The preparation retains the existing predominantly
black-background filter and verifies UV, backward-map and world-coordinate
conventions. The integrity receipt records acquisition hashes and preparation
checks. This broader manifest is ready for subsequent training; the completed
backward U-Net used the earlier 1,231-sample training corpus.

## Training geometry diversity

A new full-corpus experiment trains the global-context U-Net from scratch with
additional source-image warps. Projective transforms vary the viewing geometry;
piecewise-linear shear introduces a change in slope across a hinge. The warps
transform RGB, foreground masks and correspondence labels together, while
retaining the complete page within the image. They also remap per-pixel material
coordinates and their validity masks. Stored paper-space 3D coordinates remain
unchanged. These are image-plane augmentations and do not add new physical
paper shapes or newly captured lighting conditions.

The opt-in policy applies with probability 0.75 during training. Validation and
ordinary scanner inference retain their existing inputs. The run uses the
expanded 2,111-capture Doc3D/UVDoc training set, 512 × 512 model inputs and
25,000 optimizer steps. Training saw 99,895 page compositions. The complete
native evaluation accepted 125 of 126 captures and measured 5.718 pixels median
mapping error and 24.300 pixels p95, including the rejected capture. The
unaugmented global-context run measured 5.290 and 21.495 pixels, respectively.
A two-step CUDA preflight on four Doc3D and four UVDoc training captures produced
finite losses and used 2,005,139,968 bytes of peak allocated GPU memory. This
preflight checks implementation behavior and supplies no accuracy evidence.

## Correspondence-label integrity

The label-integrity audit checks whether the two annotation maps agree before
RGB composition or inference. It verifies every prepared file’s SHA-256 and
samples the image-to-paper UV field at the paper-to-image grid locations.
Only queries with complete bilinear annotation support contribute to the
cycle residuals; support fractions are reported separately.

A local Jacobian converts each UV residual to an approximate displacement in
the 640 × 640 prepared cache. The table summarizes each capture’s p95
displacement. These measurements check annotation consistency and do not
measure model error in native photographs.

| Source and split | Captures | Median per-capture p95 (cache px) | Maximum per-capture p95 (cache px) |
| --- | --- | --- | --- |
| Doc3D training | 1337 | 0.01946 | 0.05607 |
| UVDoc training | 774 | 0.02992 | 0.07406 |
| UVDoc development | 126 | 0.03601 | 0.06625 |

All 2,237 captures passed the audit’s validation checks. Some projected Doc3D
cells have reversed orientation. A separate training-only diagnostic applied
the current positive-orientation loss to the exact annotation coordinates for
32 Doc3D and 32 UVDoc captures. It produced nonzero penalties on 22 Doc3D
captures and one UVDoc capture, exposing a local conflict between that prior
and the recorded labels. The diagnostic uses annotation bounding boxes and
evaluates gradients at the target coordinates. It has not established the
contribution of this conflict to the measured RGB mapping errors.

Report paths, hashes, support statistics and diagnostic limitations are
recorded in [the comparison receipt](architecture-comparison-results.json).

## Invertible-coordinate fitting control

A coordinate-flow control composes 24 alternating affine transforms, each with
129 control knots. Each transform scales and shifts one coordinate using a
function of the other coordinate. These mathematical transforms have analytic
inverses and positive Jacobian determinants wherever they are differentiable.
The probe separately checks topology and source support on the sampled
177 × 121 bilinear lattice.

The experiment fits coefficients directly to four Doc3D and four UVDoc training
captures using annotation-derived bounding boxes. Every lattice point is retained.
Native-frame label errors use prepared coordinates resized to the original image
dimensions. This annotation-assisted experiment cannot qualify the RGB-only
scanner.

| Fitting control | Raw median (native px) | Raw p95 (native px) | Rejected sampled grids |
|---|---:|---:|---:|
| Identity in the annotation box | 21.362 | 53.530 | not scored |
| Flow, initial learning rate 0.03 | 28.549 | 174.527 | 8 / 8 |
| Flow, initial learning rate 0.001 | 0.728 | 11.259 | 4 / 8 |

Both flow runs use the same captures, representation, objective, seed and 4,000
optimization steps. A separate known-function control confirms instability at
learning rate 0.03: its p95 error is 234.331 on a 1,000-unit mathematical plane,
compared with 0.085 at learning rate 0.001. These mathematical units are separate
from the native-photo pixel units in the table.

At learning rate 0.001, the four UVDoc fits have per-capture p95 errors between
0.550 and 1.321 native pixels, with no topology rejection or unsupported points.
All four Doc3D fits fail the sampled-grid topology check; their p95 errors range
from 1.550 to 15.674 native pixels. Including the rejection penalties gives a
pooled median of 318.752 pixels and p95 of 633.568 pixels. An RGB predictor has
not been trained for this flow configuration.

Selection uses unique training capture IDs and distinct coordinate-label hashes.
Physical-mesh independence remains unresolved for the conservatively grouped
Doc3D records. Where the prepared manifest lacks native dimensions, the probe
reads an original image header only after its SHA-256 matches the sample's
recorded source identity. The fixed corpus manifest is unchanged.

[The machine-readable evidence](coupling-flow-capacity.json) includes both runs,
the known-function control, per-capture failures, source hashes and measured
resources. The implementation is in
[`coupling_flow.py`](../src/oneshotscan/geometry/coupling_flow.py) and
[`coupling_capacity.py`](../src/oneshotscan/evaluation/coupling_capacity.py).

## Spatial progressive rectifier

`ProgressiveMap` predicts a paper-to-photo sampling map from the isolated RGB
foreground and its predicted mask. Its encoder retains spatial feature planes at
one-eighth input resolution. Twelve recurrent updates sample these features at
the current coordinate estimates and predict coordinate and relative-surface
corrections. The model has its own initialization and uses neither a pretrained
coarse mapper nor a globally pooled image vector.

A learned convex combination of neighboring residuals supplies the finer output
coordinates. Adding the identity coordinates after this interpolation preserves
constant translations at the page edges. Training supervises every update and
recomputes intermediate activations during backpropagation to reduce memory use.
The scanner receives a 177 × 121 sampling lattice and resamples the original
photograph. Interpolation within these cells still limits how precisely a crease
between lattice points can be represented.

This experiment draws on spatial recurrent refinement and convex upsampling in
[DocScanner](https://arxiv.org/abs/2110.14968), with a separate implementation and
training run. The current configuration has 3,584,709 parameters, 512 × 512 inputs
and 96 hidden channels. A three-step CUDA optimizer check on two Doc3D and two
UVDoc training captures produced finite gradients and allocated 1,602,518,528
bytes of peak GPU memory on an RTX 2080. This check establishes numerical
behavior only. Training and the complete native evaluation remain in progress;
no accuracy result or gallery row is available yet.

## Training with material-line and coordinate-cycle labels

The trainer supports two additional losses for backward-map models. It samples
the reference photo-to-paper UV field at predicted photograph locations. The
line loss penalizes variation in the recovered paper ordinate along each
material row and in the paper abscissa along each column. These photographed
paths can bend or have sharp corners. The cycle loss compares the recovered UV
coordinates with their known paper locations, retaining the absolute position
information that straightness alone does not provide.

These forward UV fields are training annotations. Inference continues to use
ordinary RGB and a boundary predicted from RGB. Label residuals use locations
where the target and predicted sampling taps have valid annotations. An
additional penalty discourages predictions from leaving the supported region,
and the existing coordinate objective continues to supervise every material
point. Both additional weights default to zero. Their residual units are
normalized paper coordinates multiplied by 320; they cannot qualify the
native-source-pixel accuracy target.

A separate three-step optimizer check with both weights set to 0.5 used the
same source balance and allocated 1,603,205,120 peak CUDA bytes. At reference
coordinates, its four training captures had mean absolute coordinate-cycle
residuals between 0.0071 and 0.0587 in the paper-320 frame. This small diagnostic
checks label composition and gradients on those captures. A matched training
and full native comparison are still required.

## Implementation validation

An earlier CPU/export regression suite passed 1,071 tests and skipped 37
CUDA-only cases. Its validation receipt records the tested source hashes and
verifies that the implementation remained unchanged during the run. Separate
CUDA tests for the progressive mapper and label-consistency losses pass
deterministic-backward checks. An earlier CUDA run on the RTX 2080 passed 328
architecture, gradient, inference and audit tests.
That environment skips 12 export tests because ONNX is unavailable; the complete
CPU/export suite covers those tests. An earlier focused CUDA run passed 54 tests
covering the joint coordinate model, surface model and connected-curve fitters.
These tests validate implementation behavior separately from scanner accuracy. Tests for the direct
and cross-attention models exercise nonzero predictions, background masking,
foreground sensitivity, encoder and decoder
gradients, checkpoint loading, trainer recovery, native-coordinate restoration
and scanner integration. Cross-attention tests also check that paper queries
receive gradients from all spatial image tokens and that aligned feature lookup
matches bilinear sampling. Nonzero ONNX outputs match PyTorch within the tests'
3e-6 absolute and relative tolerances. A separate CUDA test verifies finite,
deterministic backpropagation through the cross-attention model.

Both direct formulations pass separate CUDA tests for finite, deterministic
backpropagation. Each also completes a 25-step numerical preflight on one Doc3D
and one UVDoc training sample at 512 pixels. Peak allocated CUDA memory was
686,062,592 bytes for the backward model and 736,001,024 bytes for the forward
model. These preflights measure implementation behavior and resource use; they
supply no held-out quality evidence. Logs, source hashes and the preflight paths
are recorded in the comparison receipt.

The crease-region tests check position continuity, different one-sided slopes,
fold supervision, background masking, checkpoint round trips and trainer recovery.
A separate deterministic CUDA test passes. A two-step synthetic optimizer check
at 512 pixels with batch size four allocated a peak of 1,992,960,512 CUDA bytes.
These checks establish implementation behavior and do not measure held-out
rectification quality.


## Relative-affine observations and their learned verification

The [relative-affine experiment](affine-relations-experiment.md) fits an integrable
photo-to-paper field from within-photo printed-shape registrations and RGB
boundaries. Its complete native trial accepted 120 of 126 captures, with 8.261
pixels median mapping error and 80.468 pixels p95. The matched boundary-only
control measured 7.694 and 82.189 pixels. Both reject the same six captures and
miss the accuracy target. Across accepted captures, relative-affine observations
improved the capture median in 28 cases, worsened it in 32 and left 60 unchanged.
The report includes actual cue locations, sampled points, raw float32 illumination
fields and corrected scans. The two learned observation verifiers also completed
training and native evaluation. The RGB-context variant measured 8.394 pixels
median and 89.036 pixels p95; its matched registration-only control measured
7.897 and 69.776 pixels. Both reject six captures. RGB context improved training
calibration classification scores but worsened both native error quantiles
relative to that control. All four configurations miss the accuracy target.

| Architecture | 08_00010_1<br>Curled portrait page | 08_00018_1<br>Deep fold | 10_00041_1<br>Landscape page |
| --- | --- | --- | --- |
| Raw input | <a href="examples/relative-affine-native-v2/08_00010_1-input.png"><img src="examples/relative-affine-native-v2/08_00010_1-input.png" width="240" alt="08_00010_1 raw input"></a> | <a href="examples/relative-affine-native-v2/08_00018_1-input.png"><img src="examples/relative-affine-native-v2/08_00018_1-input.png" width="240" alt="08_00018_1 raw input"></a> | <a href="examples/relative-affine-native-v2/10_00041_1-input.png"><img src="examples/relative-affine-native-v2/10_00041_1-input.png" width="240" alt="10_00041_1 raw input"></a> |
| Relative-affine integrable chart (non-ML) | <a href="examples/relative-affine-native-v2/relative_affine-08_00010_1-scan.png"><img src="examples/relative-affine-native-v2/relative_affine-08_00010_1-scan.png" width="240" alt="Relative-affine integrable chart (non-ML): 08_00010_1 rectified scan"></a> | Rejected: The boundary-only chart contains a local foldover | <a href="examples/relative-affine-native-v2/relative_affine-10_00041_1-scan.png"><img src="examples/relative-affine-native-v2/relative_affine-10_00041_1-scan.png" width="240" alt="Relative-affine integrable chart (non-ML): 10_00041_1 rectified scan"></a> |
| Relative-affine chart: boundary-only control | <a href="examples/relative-affine-native-v2/relative_affine_boundary-08_00010_1-scan.png"><img src="examples/relative-affine-native-v2/relative_affine_boundary-08_00010_1-scan.png" width="240" alt="Relative-affine chart: boundary-only control: 08_00010_1 rectified scan"></a> | Rejected: The boundary-only chart contains a local foldover | <a href="examples/relative-affine-native-v2/relative_affine_boundary-10_00041_1-scan.png"><img src="examples/relative-affine-native-v2/relative_affine_boundary-10_00041_1-scan.png" width="240" alt="Relative-affine chart: boundary-only control: 10_00041_1 rectified scan"></a> |
| Learned affine verifier: RGB context | <a href="examples/relative-affine-native-v2/affine_verifier_rgb-08_00010_1-scan.png"><img src="examples/relative-affine-native-v2/affine_verifier_rgb-08_00010_1-scan.png" width="240" alt="Learned affine verifier: RGB context: 08_00010_1 rectified scan"></a> | Rejected: The boundary-only chart contains a local foldover | <a href="examples/relative-affine-native-v2/affine_verifier_rgb-10_00041_1-scan.png"><img src="examples/relative-affine-native-v2/affine_verifier_rgb-10_00041_1-scan.png" width="240" alt="Learned affine verifier: RGB context: 10_00041_1 rectified scan"></a> |
| Learned affine verifier: registration-only control | <a href="examples/relative-affine-native-v2/affine_verifier_registration-08_00010_1-scan.png"><img src="examples/relative-affine-native-v2/affine_verifier_registration-08_00010_1-scan.png" width="240" alt="Learned affine verifier: registration-only control: 08_00010_1 rectified scan"></a> | Rejected: The boundary-only chart contains a local foldover | <a href="examples/relative-affine-native-v2/affine_verifier_registration-10_00041_1-scan.png"><img src="examples/relative-affine-native-v2/affine_verifier_registration-10_00041_1-scan.png" width="240" alt="Learned affine verifier: registration-only control: 10_00041_1 rectified scan"></a> |


## Matched physical-bending training

The [physical-bending experiment](physical-bending-experiment.md) completed both 50,000-update regimes on the expanded 2,111-capture training corpus. The same architecture, initialization, camera draws, source content, objective and training schedule were used in both arms. Their training identities differ only in the re-rendered sheet geometry.

All 126 native captures were accepted in each arm, with unsupported points retained in the scores. The flat-render control measured 8.990 / 27.156 pixels median / p95; physical-bend training measured 8.750 / 26.958 pixels. Both fail the native accuracy target. Original-pixel resampling replay was exact throughout. This one-seed comparison uses the repeatedly examined development set.

The table below adds two measured configurations of the same architecture. It preserves the three shared cases and the raw-input row. Full-resolution images retain their original pixels; the displayed widths only control page layout. The examples retain curved text or table lines, background strips and unsupported patches.

| Architecture | 08_00010_1<br>Curled portrait page | 08_00018_1<br>Deep fold | 10_00041_1<br>Landscape page |
| --- | --- | --- | --- |
| Raw input | <a href="examples/physical-bending-native-v1/08_00010_1-input.png"><img src="examples/physical-bending-native-v1/08_00010_1-input.png" width="240" alt="08_00010_1 raw input"></a> | <a href="examples/physical-bending-native-v1/08_00018_1-input.png"><img src="examples/physical-bending-native-v1/08_00018_1-input.png" width="240" alt="08_00018_1 raw input"></a> | <a href="examples/physical-bending-native-v1/10_00041_1-input.png"><img src="examples/physical-bending-native-v1/10_00041_1-input.png" width="240" alt="10_00041_1 raw input"></a> |
| Flat-render training control | <a href="examples/physical-bending-native-v1/physical_flat-08_00010_1-scan.png"><img src="examples/physical-bending-native-v1/physical_flat-08_00010_1-scan.png" width="240" alt="Flat-render training control: 08_00010_1 rectified scan"></a> | <a href="examples/physical-bending-native-v1/physical_flat-08_00018_1-scan.png"><img src="examples/physical-bending-native-v1/physical_flat-08_00018_1-scan.png" width="240" alt="Flat-render training control: 08_00018_1 rectified scan"></a> | <a href="examples/physical-bending-native-v1/physical_flat-10_00041_1-scan.png"><img src="examples/physical-bending-native-v1/physical_flat-10_00041_1-scan.png" width="240" alt="Flat-render training control: 10_00041_1 rectified scan"></a> |
| Physical-bend training | <a href="examples/physical-bending-native-v1/physical_bend-08_00010_1-scan.png"><img src="examples/physical-bending-native-v1/physical_bend-08_00010_1-scan.png" width="240" alt="Physical-bend training: 08_00010_1 rectified scan"></a> | <a href="examples/physical-bending-native-v1/physical_bend-08_00018_1-scan.png"><img src="examples/physical-bending-native-v1/physical_bend-08_00018_1-scan.png" width="240" alt="Physical-bend training: 08_00018_1 rectified scan"></a> | <a href="examples/physical-bending-native-v1/physical_bend-10_00041_1-scan.png"><img src="examples/physical-bending-native-v1/physical_bend-10_00041_1-scan.png" width="240" alt="Physical-bend training: 10_00041_1 rectified scan"></a> |


## Print-lattice phase and its matched boundary control

Both weight-free configurations accepted all 126 native captures and measured
10.1446 pixels median mapping error and 52.0774 pixels p95 in original source-photo
coordinates, including unsupported-point penalties. No phase correction activated:
all 126 captures lacked a pair of periodic print carriers that passed the detector's
checks. Per-capture mapping-error summaries match the boundary control exactly.
The rows below therefore show the same boundary-derived geometry.

The saved deep-fold scan, `08_00018_1`, contains large white gaps and warped content. Invalid pixels occupy 30.76% of its output. The scoring lattice marks 7,144 of 21,417 points unsupported. This capture has a native median error of 81.9734 pixels and p95 equal to the 2,202.9072-pixel failure penalty. The [support audit](print-lattice-visible-support-audit.json) records these measurements from the saved validity mask.

The categorical-address training control and these native measurements are
recorded in [address-and-print-lattice-experiments.md](address-and-print-lattice-experiments.md).
The following table retains the same three native inputs and uses the saved
geometry-only scans without resizing or further inference.

| Architecture | 08_00010_1<br>Curled portrait page | 08_00018_1<br>Deep fold | 10_00041_1<br>Landscape page |
| --- | --- | --- | --- |
| Raw input | <a href="examples/print-lattice-native-v1/08_00010_1-input.png"><img src="examples/print-lattice-native-v1/08_00010_1-input.png" width="240" alt="08_00010_1 raw input"></a> | <a href="examples/print-lattice-native-v1/08_00018_1-input.png"><img src="examples/print-lattice-native-v1/08_00018_1-input.png" width="240" alt="08_00018_1 raw input"></a> | <a href="examples/print-lattice-native-v1/10_00041_1-input.png"><img src="examples/print-lattice-native-v1/10_00041_1-input.png" width="240" alt="10_00041_1 raw input"></a> |
| Print-lattice boundary control | <a href="examples/print-lattice-native-v1/print_lattice_boundary-08_00010_1-scan.png"><img src="examples/print-lattice-native-v1/print_lattice_boundary-08_00010_1-scan.png" width="240" alt="Print-lattice boundary control: 08_00010_1 rectified scan"></a> | <a href="examples/print-lattice-native-v1/print_lattice_boundary-08_00018_1-scan.png"><img src="examples/print-lattice-native-v1/print_lattice_boundary-08_00018_1-scan.png" width="240" alt="Print-lattice boundary control: 08_00018_1 rectified scan"></a> | <a href="examples/print-lattice-native-v1/print_lattice_boundary-10_00041_1-scan.png"><img src="examples/print-lattice-native-v1/print_lattice_boundary-10_00041_1-scan.png" width="240" alt="Print-lattice boundary control: 10_00041_1 rectified scan"></a> |
| Print-lattice phase; no corrections activated | <a href="examples/print-lattice-native-v1/print_lattice-08_00010_1-scan.png"><img src="examples/print-lattice-native-v1/print_lattice-08_00010_1-scan.png" width="240" alt="Print-lattice phase; no corrections activated: 08_00010_1 rectified scan"></a> | <a href="examples/print-lattice-native-v1/print_lattice-08_00018_1-scan.png"><img src="examples/print-lattice-native-v1/print_lattice-08_00018_1-scan.png" width="240" alt="Print-lattice phase; no corrections activated: 08_00018_1 rectified scan"></a> | <a href="examples/print-lattice-native-v1/print_lattice-10_00041_1-scan.png"><img src="examples/print-lattice-native-v1/print_lattice-10_00041_1-scan.png" width="240" alt="Print-lattice phase; no corrections activated: 10_00041_1 rectified scan"></a> |

## Masked photographic pretraining

Masked-image pretraining increased full-split mapping error from 15.849 pixels
median and 38.323 pixels p95 for the fresh transformer to 16.675 pixels median
and 54.853 pixels p95. Both geometry arms completed 50,000 updates on the same
2,111 training captures; the pretrained arm received another 25,000 updates of
masked RGB reconstruction. Evaluation used the final prescribed checkpoints on
all 126 native captures, including unsupported-point penalties.

The strict paired audit verified the input pixels, annotations and scoring
protocols. Pretraining lowered error at 46.56% of the 2,698,542 scoring points
and increased it at 53.31%. This result applies to the tested model and training
regime. Both models fail the required native accuracy and page-coverage targets.

The same three cases below retain background and bent text. The pretrained
curled-portrait and landscape outputs also contain white gaps; their p95 errors
reach the unsupported-point penalty. Each image links to its native-resolution
file. The [study report](masked-page-pretraining.md) and
[machine-readable evidence](masked-page-pretraining-results.json) retain the
complete native results, regional errors, source hashes and paired audit.

| Architecture | 08_00010_1<br>Curled portrait page | 08_00018_1<br>Deep fold | 10_00041_1<br>Landscape page |
| --- | --- | --- | --- |
| Raw input | <a href="examples/masked-page-native-v1/08_00010_1-input.png"><img src="examples/masked-page-native-v1/08_00010_1-input.png" width="240" alt="08_00010_1 raw input"></a> | <a href="examples/masked-page-native-v1/08_00018_1-input.png"><img src="examples/masked-page-native-v1/08_00018_1-input.png" width="240" alt="08_00018_1 raw input"></a> | <a href="examples/masked-page-native-v1/10_00041_1-input.png"><img src="examples/masked-page-native-v1/10_00041_1-input.png" width="240" alt="10_00041_1 raw input"></a> |
| Fresh photographic transformer | <a href="examples/masked-page-native-v1/masked_page_fresh-08_00010_1-scan.png"><img src="examples/masked-page-native-v1/masked_page_fresh-08_00010_1-scan.png" width="240" alt="Fresh photographic transformer: 08_00010_1 rectified scan"></a> | <a href="examples/masked-page-native-v1/masked_page_fresh-08_00018_1-scan.png"><img src="examples/masked-page-native-v1/masked_page_fresh-08_00018_1-scan.png" width="240" alt="Fresh photographic transformer: 08_00018_1 rectified scan"></a> | <a href="examples/masked-page-native-v1/masked_page_fresh-10_00041_1-scan.png"><img src="examples/masked-page-native-v1/masked_page_fresh-10_00041_1-scan.png" width="240" alt="Fresh photographic transformer: 10_00041_1 rectified scan"></a> |
| Masked-image-pretrained photographic transformer | <a href="examples/masked-page-native-v1/masked_page_pretrained-08_00010_1-scan.png"><img src="examples/masked-page-native-v1/masked_page_pretrained-08_00010_1-scan.png" width="240" alt="Masked-image-pretrained photographic transformer: 08_00010_1 rectified scan"></a> | <a href="examples/masked-page-native-v1/masked_page_pretrained-08_00018_1-scan.png"><img src="examples/masked-page-native-v1/masked_page_pretrained-08_00018_1-scan.png" width="240" alt="Masked-image-pretrained photographic transformer: 08_00018_1 rectified scan"></a> | <a href="examples/masked-page-native-v1/masked_page_pretrained-10_00041_1-scan.png"><img src="examples/masked-page-native-v1/masked_page_pretrained-10_00041_1-scan.png" width="240" alt="Masked-image-pretrained photographic transformer: 10_00041_1 rectified scan"></a> |

## Color reconstruction and categorical geometry

The [color and categorical study](chromatic-and-joint-experiments.md)
adds four complete native126 configurations. Both non-ML configurations use
contrast-derived boundaries. The categorical configurations use the same learned
weights and differ in their selection of source positions. All four fail the
native accuracy target.

| Architecture | 08_00010_1<br>Curled portrait page | 08_00018_1<br>Deep fold | 10_00041_1<br>Landscape page |
| --- | --- | --- | --- |
| Raw input | <a href="examples/chromatic-and-joint-native-v1/08_00010_1-input.png"><img src="examples/chromatic-and-joint-native-v1/08_00010_1-input.png" width="240" alt="08_00010_1 raw input"></a> | <a href="examples/chromatic-and-joint-native-v1/08_00018_1-input.png"><img src="examples/chromatic-and-joint-native-v1/08_00018_1-input.png" width="240" alt="08_00018_1 raw input"></a> | <a href="examples/chromatic-and-joint-native-v1/10_00041_1-input.png"><img src="examples/chromatic-and-joint-native-v1/10_00041_1-input.png" width="240" alt="10_00041_1 raw input"></a> |
| RGB color-quadric reconstruction, non-ML | Rejected: The fitted colors leave the supported normal hemisphere | Rejected: The fitted colors leave the supported normal hemisphere | <a href="examples/chromatic-and-joint-native-v1/chromatic_quadric-10_00041_1-scan.png"><img src="examples/chromatic-and-joint-native-v1/chromatic_quadric-10_00041_1-scan.png" width="240" alt="RGB color-quadric reconstruction, non-ML: 10_00041_1 rectified scan"></a> |
| Zero-height geodesic control, non-ML | <a href="examples/chromatic-and-joint-native-v1/chromatic_no_color-08_00010_1-scan.png"><img src="examples/chromatic-and-joint-native-v1/chromatic_no_color-08_00010_1-scan.png" width="240" alt="Zero-height geodesic control, non-ML: 08_00010_1 rectified scan"></a> | <a href="examples/chromatic-and-joint-native-v1/chromatic_no_color-08_00018_1-scan.png"><img src="examples/chromatic-and-joint-native-v1/chromatic_no_color-08_00018_1-scan.png" width="240" alt="Zero-height geodesic control, non-ML: 08_00018_1 rectified scan"></a> | <a href="examples/chromatic-and-joint-native-v1/chromatic_no_color-10_00041_1-scan.png"><img src="examples/chromatic-and-joint-native-v1/chromatic_no_color-10_00041_1-scan.png" width="240" alt="Zero-height geodesic control, non-ML: 10_00041_1 rectified scan"></a> |
| Hard joint categorical source sites | <a href="examples/chromatic-and-joint-native-v1/joint_categorical-08_00010_1-scan.png"><img src="examples/chromatic-and-joint-native-v1/joint_categorical-08_00010_1-scan.png" width="240" alt="Hard joint categorical source sites: 08_00010_1 rectified scan"></a> | <a href="examples/chromatic-and-joint-native-v1/joint_categorical-08_00018_1-scan.png"><img src="examples/chromatic-and-joint-native-v1/joint_categorical-08_00018_1-scan.png" width="240" alt="Hard joint categorical source sites: 08_00018_1 rectified scan"></a> | <a href="examples/chromatic-and-joint-native-v1/joint_categorical-10_00041_1-scan.png"><img src="examples/chromatic-and-joint-native-v1/joint_categorical-10_00041_1-scan.png" width="240" alt="Hard joint categorical source sites: 10_00041_1 rectified scan"></a> |
| Independent categorical sites, same weights | <a href="examples/chromatic-and-joint-native-v1/unary_categorical-08_00010_1-scan.png"><img src="examples/chromatic-and-joint-native-v1/unary_categorical-08_00010_1-scan.png" width="240" alt="Independent categorical sites, same weights: 08_00010_1 rectified scan"></a> | <a href="examples/chromatic-and-joint-native-v1/unary_categorical-08_00018_1-scan.png"><img src="examples/chromatic-and-joint-native-v1/unary_categorical-08_00018_1-scan.png" width="240" alt="Independent categorical sites, same weights: 08_00018_1 rectified scan"></a> | <a href="examples/chromatic-and-joint-native-v1/unary_categorical-10_00041_1-scan.png"><img src="examples/chromatic-and-joint-native-v1/unary_categorical-10_00041_1-scan.png" width="240" alt="Independent categorical sites, same weights: 10_00041_1 rectified scan"></a> |

The [source and illumination diagnostics](examples/chromatic-and-joint-native-v1/diagnostics.md)
include full-resolution sampled-point and cue overlays, bit-exact raw float32
illumination fields, and corrected scans. The color method rejects both portrait
examples. The separate annotation-assisted candidate audit is described in the
study and does not qualify as scanner accuracy.

The [chart-orientation and elastic-equilibrium study](chart-gauge-and-equilibrium.md)
reports completed annotation diagnostics on target conventions and a proposed
boundary-load decoder. It includes longer solves and a finer-mesh control. These
experiments did not run a complete RGB scanner and therefore add no scanner row
to this comparison.

## Source-region graph and optical-defocus investigations

The [source-region graph trial](source-region-graph-experiment.md) replaces the
image encoder and paper-coordinate decoder with message passing on RGB-selected
source nodes. After 50,000 from-scratch updates on all 2,111 training captures,
it scored 11.273 px median and 29.623 px p95 across all 126 native development
captures. All captures were accepted, and 32 unsupported points received the
source-diagonal penalty. The linked experiment shows the same three native
inputs, actual graph nodes, rectification, illumination field and corrected scan.
Its separate annotation-transfer and eight-training-capture controls use
different inputs or coordinate frames from the native scanner protocol.

| Architecture | 08_00010_1: curled portrait | 08_00018_1: deep fold | 10_00041_1: landscape |
| --- | --- | --- | --- |
| Raw input | [![Curled portrait input](examples/source-region-graph-native-v1/08_00010_1-input.png)](examples/source-region-graph-native-v1/08_00010_1-input.png) | [![Deep-fold input](examples/source-region-graph-native-v1/08_00018_1-input.png)](examples/source-region-graph-native-v1/08_00018_1-input.png) | [![Landscape input](examples/source-region-graph-native-v1/10_00041_1-input.png)](examples/source-region-graph-native-v1/10_00041_1-input.png) |
| Independent source-region graph | [![Curled portrait graph scan](examples/source-region-graph-native-v1/source_region_graph-08_00010_1-scan.png)](examples/source-region-graph-native-v1/source_region_graph-08_00010_1-scan.png) | [![Deep-fold graph scan](examples/source-region-graph-native-v1/source_region_graph-08_00018_1-scan.png)](examples/source-region-graph-native-v1/source_region_graph-08_00018_1-scan.png) | [![Landscape graph scan](examples/source-region-graph-native-v1/source_region_graph-10_00041_1-scan.png)](examples/source-region-graph-native-v1/source_region_graph-10_00041_1-scan.png) |

The [chromatic-defocus screen](chromatic-defocus-experiment.md) tests spectral
edge widths as a non-ML depth cue. It processed all 126 native captures, with
annotation-assisted spatial calibration possible on 72. Both spectral feature
sets had negative pooled R² against a constant-depth control. A reference audit
also exposed the limits imposed by digitally composed print. This diagnostic
produced no rectification map; its shared-case table shows the raw inputs and
actual RGB-selected measurement locations.
