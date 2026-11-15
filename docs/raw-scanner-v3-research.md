# Raw-scanner v3 research: no replacement promoted

**The reported WarpDoc `fold-0001` problem is not solved by this round.** The
tested production v2 was pushed to `master` as
`39c8b4bb06902ba5427d4d38645a974f35a882b0`. The experiments below are practical
additional training/geometry investigations, not a better-default release.
Production geometry and original-texture sampling remain unchanged.

See the **[fold-0001 comparison](examples/raw-scanner-v3/fold-0001.md)**,
[machine-readable evidence](data/raw-scanner-v3/manifest.json), and unchanged
[v2 instructions](raw-scanner-v2.md).

## What was actually tried

* **Error decomposition:** on consumed UVDoc50, label-fitted affine/homography
  *oracles* reduce v2 balanced's median 4.687623 →2.587904/2.309559 source px.
  They require labels: not deployable gains. Native-to-coarse interpolation is
  only0.203310 median px, so resolution alone does not explain the larger error.
  This is not an annotation-noise measurement.
* **Head/full fine-tuning:** both fresh2,000-update runs completed on validated
  RTX2080s. The full network greatly improves development but regresses the
  separate consumed regression set. Neither was promoted.
* **Observed ink-line geometry:** a distinct whole-line cross-fit estimates
  interior coordinate corrections, not RGB. All64 valid balanced maps remained
  exactly unchanged, retaining the65th rejection. Framed `fold-0001` also stayed
  unchanged. Confidence failure is not a fix.
* **Native89×61 residual learning:** freeze the published model; train a bounded
  159,194-parameter RGB-conditioned displacement model. Globally selected
  update1,000 slightly improves development but regresses UVDoc50/the named case.
* **Perspective augmentation plus geometry teacher:** analytic homographies,
  consistent targets, stronger appearance variation and a frozen published-model
  preservation loss. Development improves substantially, regression is much
  worse, and WarpDoc gains extra rejections. The teacher is not ground truth.
* **Different inference approach:** predict MBD corners, normalize perspective,
  estimate local UVDoc geometry and compose maps to original coordinates.
  Active on58/65 cases, this also regresses. No threshold was retuned after
  scoring or per-capture arm selector introduced.
* **Another architecture:** official DocTr++ provenance was checked without
  executing its loader or uploading photos. No eligible official weights were
  established; owner comments confirm no direct release. Its custom
  noncommercial/share-alike license is not MIT. This is availability evidence,
  not a quality comparison.

## Training and comparison discipline

Doc3D's official gated download returned401; the user currently cannot provide
access. No gate/login/mirror/license bypass was attempted. A bounded HTTPS-range
download from the author's public UVDoc-final archive instead obtained **512
training +64 development shapes**, 1,152 RGB/grid files and394,549,490 charged
bytes. Additional-training splits separate sessions/shapes/numbered texture
families; sessions12/13 remain locked/unacquired. The initialization was already
pretrained on UVDoc-final, including development: **not an independent holdout**.
No training corpus or weights are redistributed here.

Each candidate has one global development checkpoint, including step zero and
earliest ties. No checkpoint, arm or chart rotation is chosen separately against
a regression reference. All50 UVDoc +3 native +12 WarpDoc captures and both v2
controls remain. Predictions freeze before the separate scoring action. Source
hashes/protocols stay fixed; interrupted partial evidence is preserved.

Dense scores use a **fixed native material chart**: UVDoc45×31 nodes, source px.
Native3 uses89×61 nodes with substantial chart/pose disagreement; its full results
remain separate, not silently aligned to historical target-minimized C4 tables.
No new reference-dependent C4 scoring is used.

| UVDoc50 arm | Median source px | p95 source px |
|---|---:|---:|
| v2 balanced | 4.687623 | 13.153307 |
| v2 framed | 4.770169 | 15.214752 |
| head fast | 7.050877 | 16.898232 |
| head balanced | 5.835999 | 14.007252 |
| head framed | 5.932049 | 15.748950 |
| full fast | 5.981835 | 26.852714 |
| full balanced | 5.724633 | 27.332530 |
| full framed | 5.852077 | 43.848761 |
| residual fast | 6.661975 | 16.544312 |
| residual balanced | 6.486911 | 15.196412 |
| residual framed | 6.580296 | 16.994689 |
| robust fast | 16.222952 | 145.040639 |
| robust balanced | 16.216857 | 138.432431 |
| robust framed | 16.706686 | 158.565280 |
| projective fast | 7.670001 | 33.749907 |
| projective balanced | 8.023121 | 32.134743 |

These negatives do not prove the approaches impossible. Forgetting, domain
specialization, missing physical supervision and outline/pose errors are
hypotheses, not established causes. Picking different arms per reference photo
would hide this failure rather than provide an inference algorithm.

## Specifically fold-0001

This named case is development, not independent confirmation. Both v2 columns
and every fixed new arm are exposed in the comparison. WarpDoc has no measured
dense grid; mutual-SIFT matches are sparse/noisy and can contain repeated-text
mismatches. The proxy fits an affine gauge on184 calibration matches and scores
all184 held-out matches. Fixed3×3 tile membership comes only from v2 framed.
The upper-left tile has **zero** held-out matches, upper-middle only4: aggregates
cannot certify away the reported local deformation.

Head-framed improves typical proxy error but worsens the maximum and regresses
broadly. Other controls give no convincing improvement over v2 framed either.
No candidate is promoted on this partial proxy. All12 WarpDoc cases remain;
three have no held-out matches and undefined errors, not perfect zero.

## Texture, evidence and reproduction

Final images sample **untouched EXIF-oriented original RGB once**, not resized,
cropped, augmented or normalized analysis texture. No generated text, whitening,
relighting, denoising or invisible-pixel recovery. `valid.png` is photo-bounds
support, not segmentation/confidence/visibility/accuracy. Positive cell
Jacobians are local guards, not global-overlap proof.

Independent regression audits reproduced **149+92+88+75 =404 exact original-RGB/
support pairs**, artifact hashes, dense errors and per-capture/pooled/fold-tile
statistics. This is numerical replay, **not visual certification**: image-viewing
tools failed in this environment. No image inspection/visible repair is asserted.
The targeted suite passed 100 tests; the export suite separately passed 6.
A further 73 production-geometry/published-evidence tests passed, including
every exported hash and recomputation of every published per-case/pooled score.
The offline wheel build passed: 355 entries, four vendor licenses and no model
weights, research backends, corpus or numerical archives. This is not a
full-repository-suite claim.

The public bundle includes all65 coordinate maps/error arrays per comparison,
training-selection/config/interval reports, audit receipts and all new arms'
`fold-0001` scans. It omits weights, corpora, source photos and other previews;
full local archives remain under ignored `artifacts/raw-v3-*`. Original freeze
manifests also hash the omitted previews; not every local file is published.

Full reproduction requires the documented public inputs/pinned weights:

* [Acquisition/training protocol](raw-scanner-v3-protocol.md)
* [Head/full](../research/raw_v3_learning/README.md)
* [Line-bundle](../research/raw_v3_physical/README.md)
* [Native residual](../research/raw_v3_residual/README.md)
* [Augmentation/teacher](../research/raw_v3_robust/README.md)
* [Projective normalization](../research/raw_v3_projective/README.md)
* [DocTr++ provenance/licensing](../research/doctr_plus/README.md)

Re-export to a **new** directory using `PYTHONPATH=src:. python
scripts/export_raw_v3_evidence.py --output NEW_DIRECTORY`. The exporter checks
completed audit/score/freeze receipts and copied-map hashes, enforces128MiB and
refuses weights/overwrites. Stronger physical/multitask supervision or measured
real-fold examples are more defensible next hypotheses than another
reference-tuned tweak to this photo; they are not implemented successes here.
