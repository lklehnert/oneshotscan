# Isolated DocGeoNet geometry research

Hao Feng et al., **Geometric Representation Learning for Document Image
Rectification**, ECCV 2022. Official `fh2019ustc/DocGeoNet`, commit
`ead1d371b3c6eefdc054b4d6e633e561c83ef80e`. The exact upstream `LICENSE.md`
permits non-commercial use only, with attribution and same-license share-alike;
commercial use requires the author's written permission. This research tree is
not production code or generally MIT-licensed.

The README directly links public ungated author Space `HaoFeng2019/DocGeoNet`,
revision `2718a794285c56d122abb1b72eb42480e5336ae0`, supplying the single
95196536-byte geometry checkpoint, SHA256
`27d7a379a92b4fe5bb347d26ef37da7c9cffbfefb09fcd8705bc9beae26e6146`.
Its model-card MIT label does not override upstream terms. Reuse the existing
hash-identical segmentation checkpoint. All primary receipts are archived in
`artifacts/raw-v4-docgeonet/`.

Unlike GeoTr, 128-dimensional world-coordinate features and a miniature U-Net
text-feature branch feed a 192-dimensional backward-map transformer. The
three-channel auxiliary head predicts world coordinates, not restored RGB.
All checkpoint state is loaded strictly; auxiliary outputs are discarded but
features required for geometry remain. Only coordinates and predicted page
probabilities leave the adapter. No illumination/RGB restoration is acquired.

Vendoring changes: relative imports; device-local position allocations; explicit
`meshgrid(indexing="ij")`; formatting; omit unused imports, unrelated U-Net/Sobel
architectures and demo entrypoints. Used neural operations/parameter names remain
unchanged. The author Space differs from GitHub only in line endings and two
removed hardcoded CUDA calls. Segmentation source is byte-identical to the
previously reviewed original DocTr source.

The protocol declares 256-analysis, published 255/.99 normalization, native
resize/blur and a **45x31 endpoint-mesh representation approximation**, not the
full native published renderer. The separate source-only chart arm compares
normalized UV fields; odd quarter-turns deliberately exchange endpoint knot
counts to31x45. Independent analytic asymmetric-field tests cover all four
directions, inverses and positive orientation. No reference selects a rotation.

Old GeoTr/coarse/v3/v4 sources and archives remain permanently frozen. This is
not an independent benchmark: earlier comparator results and feedback were used.
