# Data and capture contracts

## Allowed training sources and split isolation

Training and validation are restricted to Doc3D and UVDoc. The trainer accepts
source declarations `doc3d`, `uvdoc` and `uvdoc-raw`; other declarations are rejected.
The selected run used **UVDoc only**. Numerical fixtures in unit tests do not
supply optimizer training. The old independent synthetic-strip training recipes
are historical and disabled.

Version-1 manifests retain sample identity and source geometry separately:

```json
{
  "schema_version": 1,
  "samples": [
    {
      "id": "00_00000_1",
      "geometry_id": "uvdoc-raw-00-00000",
      "path": "samples/00_00000_1.npz",
      "split": "train",
      "source_dataset": "uvdoc-raw"
    }
  ]
}
```

Paths must remain inside the dataset root. IDs are unique. Geometry identity is
shared across camera, texture, crop and marker-rendering variants. A geometry
cannot cross splits. Checkpoints record training/validation geometry sets and a
manifest SHA-256. Source declarations enforce the stated policy; they cannot
identify deliberately mislabeled external data.

The selected development split contains 774 training captures from sessions
00..07 and 126 validation captures from sessions 08 and 10. Variants preserve
that membership. An earlier 108-capture test from sessions 12/13 failed under
freeze v1; those data remain consumed test evidence. They were not presented as
unseen again. The final independent test uses 50 benchmark geometries from
sessions 09/11, disjoint from all 1,008 raw capture identities.

`docunet`, `warpdoc`, `warpdoc-r` and `uvdoc-benchmark` declarations are test-only.
The benchmark adapter additionally requires explicit frozen-test opt-in and
checks its geometry set against the pre-test freeze.

## UVDoc raw data and annotation conventions

The [official dataset repository](https://github.com/tanguymagne/UVDoc-Dataset)
provides the raw-capture archive and benchmark links. This project downloaded
selected `uv`, `rgb`, `grid2d`, `grid3d` and `sample_metadata` members, using bounded
HTTPS ranges with ETag, size and ZIP CRC checks. Unneeded depth/UV-map/texture
members were excluded. Download receipts record transferred bytes and failures.

The [capture instructions](https://raw.githubusercontent.com/tanguymagne/UVDoc-Dataset/main/capture/README.md)
use UV ink, UV/regular lights and RGB-D cameras. Marker and regular-light captures
are separate exposures. Their geometry is useful real-capture supervision;
stationary paired capture does not validate simultaneous one-shot phone hardware.

The nominal annotation array is 89 × 61. The author's
[annotation code](https://github.com/tanguymagne/UVDoc-Dataset/blob/main/capture/annotation/kp_annotation.py)
moves the final outer annotation row/column to the page contour. Those final
boundary coordinates must not be treated as regular dot centers. The selected
9 × 7 lattice takes rows `4,14,...,84` and columns `3,12,...,57`; the restored dense
interior rectangle has 81 × 55 nodes. This is not full-page coverage.

Imported coordinates are zero-based `(x, y)` pixel centers. MATLAB v7.3 HDF5
storage reverses the numeric axes; the adapter explicitly converts them to
`(rows, cols, xy)`. Source overlays and local fluorescent contrast were checked
on development captures. Native raw images are portrait 1920 × 1080, while stored
camera metadata uses the landscape convention. Do not apply that intrinsic matrix
directly to portrait pixels. Stored 3D grids are centered/aligned coordinates,
not raw camera-frame points. The demonstrated 2D path does not use those grids
for inference.

Required NPZ fields include `schema_version`, `grid_shape`, `image`, `source_rgb`,
`xy`, `visible` and JSON `metadata`. `image` is the marker-bearing detector plane;
`source_rgb` is the document plane to resample. Dense annotations and native PNGs
are stored separately. Finite in-frame label coordinates do not establish real
visibility under fingers, glare or severe shadows. No physical occlusion-recall
claim is derived from that assumption.

## Selected marker-channel derivation

`virtual_uv.py` fits a median 32 × 32 dot tile from 1,024 patches in sixteen
training UV captures. The appearance artifact records those training identities
and hashes. It contains no benchmark fitting.

`prepare_virtual_development(..., hierarchical_anchors=True)` renders fine dots
and larger 9 × 7 anchor dots on UVDoc geometry, then overlays four coded
references. It preserves the original source-RGB arrays and geometry labels.
Training-only photometric augmentation changes exposure, blur and noise. The
selected detector was trained from scratch on these 774 derived captures.

The final benchmark uses the same frozen renderer and training-only appearance.
Original `img` PNGs are copied byte-for-byte. Benchmark geometry is used to render
the auxiliary marker exposure and to score predictions; its coordinates are
never inference inputs. This derived-marker track has extra information and a
different input distribution from the official unmarked RGB benchmark.

The benchmark's `grid2d` coordinates are already adjusted for its native crop.
The importer must not subtract another crop offset. `seg` supplies the rendering
visibility mask. Metadata maps each sample ID to a canonical geometry of the form
`09_00000_1_0_0`: session, capture, camera, horizontal flip, vertical flip. The `1`
is the camera, not a flip flag. Only canonical no-flip cases are imported.

## Registered input and reference requirements

The measured profile expects native-scale crops from the UVDoc camera convention.
`uvdoc-canvas` centers them in a 1920 × 1080 canvas with boundary-median padding;
it performs no crop rescaling. Arbitrary camera distance, zoom, rotation, marker
color or NIR response requires separate calibration and validation.

Marker and source RGB must have registered dimensions and unchanged page pose.
Dimension equality does not prove registration. Separate cameras need geometric
registration at folds and depth discontinuities. A conventional phone RGB image
without the marker measurement is not a valid input for this detector.

The selected runtime decodes four exact ArUco references from image pixels. It
requires at least two independent code IDs and supporting surrounding dots for
an absolute lattice origin. No-code, one-code and blank-image validation cases
must remain rejected. The generic `infer` API also supports externally supplied
anchor JSON with row-major `indices` and corresponding image `xy`; coordinates
must be identified independently of the detector being checked.

## Doc3D and separate projected-grid support

The [Doc3D repository](https://github.com/cvlab-stonybrook/doc3D-dataset) describes
100,000 synthetic images and geometric/appearance fields. Its linked
[distribution](https://huggingface.co/datasets/StonyBrook-CVLab/doc3D-dataset)
required access-condition acceptance during this work; no gated files or OBJ
meshes were obtained. The selected model has no Doc3D pretraining.

The repository has generic mesh/rasterization and grid-import APIs, not a complete
Doc3D marker-rendering ingestion pipeline. Raw Doc3D RGB is not already an image
of this marker pattern. Mesh identities must remain disjoint across splits when
legitimately obtained assets are adapted.

Projected-grid reconstruction additionally needs undistorted camera/projector
intrinsics, world-to-device extrinsics and identified projector pixel rays, all
in consistent units. Projector indices are not material coordinates. Complete
reliable depth is required by the current projected pipeline. See
[the architecture](architecture.md#separate-metric-3d-apis).

## Licenses and external benchmarks

The capture pipeline's [MIT license](https://raw.githubusercontent.com/tanguymagne/UVDoc-Dataset/main/LICENSE)
applies to its code. Source textures and benchmark images require their own
rights review; this project does not relabel all assets as MIT. Original dataset
images and textures are excluded from the local research artifact archive.

[DocUNet](https://www3.cs.stonybrook.edu/~cvl/docunet.html) and
[WarpDoc](https://sg-vilab.github.io/event/warpdoc/) do not establish this marker
channel for their published photographs. No detector result is claimed by feeding
those unmarked photographs as if markers were present. A distinct “WarpDoc-R”
release/subset was not verified from the consulted primary page. No external
benchmark or operator capture entered training.
