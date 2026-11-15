# Original DocTr / GeoTr geometry-only research

Hao Feng et al.'s [original DocTr](https://github.com/fh2019ustc/DocTr), pinned to
`044648919b6b28f2cb1b288db6d8fd97749db537`. **Non-commercial research only**:
see the preserved [upstream LICENSE](LICENSE.md). The author's Space MIT card
does not replace upstream non-commercial/attribution/same-license terms.
The Facebook positional-encoding notice remains in the vendored source.

The predictor has no RGB decoder, filename input or access to references.
It exposes backward source-pixel coordinates; raw scans use the shared original
RGB-once renderer. No production package, CLI, wheel or existing source is edited.
Checkpoint acquisition and immutable evidence live in `artifacts/raw-v4-geotr`.

Portability modifications: relative imports; device-local positional tensors;
explicit ij meshgrid; remove unused torchvision import/main demonstration;
format source for readability. Preserve all neural operations/strict parameter
keys. Safe loading never executes the upstream partial-state loaders.

See [the frozen protocol](../../docs/raw-v4-geotr-protocol.md) for coordinate
normalization, native resize/blur and disclosed289x289 field approximation,
the separately reported predicted-UVDoc chart-registration arm, failures,
all65 prediction-before-reference discipline and sparse WarpDoc limitations.
