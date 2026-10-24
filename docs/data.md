# Data and capture contracts

Checked source passages and the local instruction audit are recorded in
[Primary-source and project-instruction evidence](research-evidence.md).

## Samples and split provenance

`flatscan generate` writes a version-1 manifest and compressed NPZ samples.
An entry has this form:

```json
{
  "schema_version": 1,
  "samples": [
    {
      "id": "capture-001",
      "geometry_id": "sheet-shape-001",
      "path": "samples/capture-001.npz",
      "split": "train",
      "source_dataset": "operator-capture"
    }
  ]
}
```

Paths are relative to the manifest directory and must remain inside it. A
geometry ID must identify the physical or synthetic shape, shared across all
textures, backgrounds, and capture variants of that shape. Sample IDs are
unique. Reusing a geometry across splits is rejected. Checkpoint metadata records
training geometry IDs and a manifest hash; evaluation checks split provenance.

`docunet`, `warpdoc`, `warpdoc-r`, and `uvdoc-benchmark` source names are test-only
in the manifest validator. This prevents accidental training when data is
correctly labeled; it cannot detect a mislabeled external dataset.

Required NPZ fields are `schema_version`, `grid_shape`, `image`, `source_rgb`,
`xy`, `visible`, and JSON `metadata`. The image planes are registered RGB;
`image` is the actual marker-bearing detector input and `source_rgb` is the RGB
plane to resample. Labels use `(rows * cols, 2)` pixel-center `(x, y)` coordinates
and a Boolean visibility vector. Metadata declares `mode`, `geometry_id`, and
`marker_input: true`. Optional fields preserve flat texture, dense material UV,
3D nodes, crease-link masks, and unshaded RGB.

The importer treats finite in-frame labels as visible. Real occlusions and
unusable contrast require annotation review and corrected visibility masks;
in-frame coordinates alone do not establish observability.

## Registered channels and anchors

A UV-ink or NIR system needs a marker measurement registered to original RGB.
The current image loader accepts three-channel images; replicate a calibrated
single-channel marker image across RGB if appropriate. A normal RGB photograph
without markers is not a valid detector input. Registration should be checked
at folds and depth discontinuities, where a simple image-plane homography
between separate cameras may be inadequate.

For a 9 × 7 grid, an illustrative anchor JSON is:

```json
{
  "indices": [0, 6, 56, 62],
  "xy": [[50, 60], [450, 65], [55, 450], [445, 455]]
}
```

These numbers show the schema only; they are not calibration or annotations
for any supplied image. Replace them with independently identified marker
centers in the original marker image. Anchor coordinates must not be copied
from the detector being checked. At least three noncollinear nominal and image
anchors must agree with positive-confidence predictions. Four corners are
useful, but their agreement cannot certify every interior assignment.

Optional crease JSON has `horizontal` Boolean links of shape
`(rows, cols - 1)` and `vertical` links of shape `(rows - 1, cols)`. A true link
removes bending stencils crossing that link. This is an externally supplied
geometric prior, not an output of the detector.

## Projector calibration

`infer --mode projected` additionally requires `--camera`, `--projector`, and
`--projector-grid`. Camera and projector JSON share this schema:

```json
{
  "intrinsics": [[500, 0, 255.5], [0, 500, 255.5], [0, 0, 1]],
  "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  "translation": [0, 0, 0],
  "image_hw": [512, 512]
}
```

This is an illustrative pinhole schema. Real intrinsics and extrinsics must
come from calibration. Extrinsics map world points as `X_camera = R X_world + t`.
Both devices share a world frame and translation units. Their optical centers
must have a usable baseline. Input images must already be undistorted; lens
calibration and undistortion are not supplied by this package.

Projector-grid JSON is a row-major array of `rows * cols` projector pixel-center
`[x, y]` pairs, identifying the emitted pattern. It is not the material UV grid.
Provide those files alongside the normal inference arguments:

```bash
flatscan infer \
    --checkpoint artifacts/projected-500/calibrated.pt \
    --mode projected \
    --image capture/markers.png --source capture/original-rgb.png \
    --anchors capture/projector-index-anchors.json \
    --camera capture/camera.json --projector capture/projector.json \
    --projector-grid capture/projector-grid.json \
    --width 1024 --output artifacts/projected-capture
```

Calibration units affect the default 0.005-unit ray-gap threshold. Synthetic
calibration uses meters. This command covers the illuminated grid patch, not
necessarily the full page. All projected nodes must pass depth validation.

## Doc3D

The [official repository](https://github.com/cvlab-stonybrook/doc3D-dataset)
describes approximately 100,000 synthetic images with geometric and appearance
fields. The [current distribution](https://huggingface.co/datasets/StonyBrook-CVLab/doc3D-dataset)
requires acceptance of access conditions for gated files. The repository
separately directs users to request OBJ meshes. These access steps have not
been completed here, and no Doc3D assets were downloaded.

The code has a generic mesh/rasterization API, not a complete Doc3D ingestion
pipeline. Raw Doc3D RGB does not contain this project's marker pattern. Use
legitimately obtained mesh/calibration assets to render identified markers and
registered labels before adding samples. Preserve original shape identity across
appearance variants. Verify asset-specific rights: dataset metadata or code
licenses do not automatically settle every source texture's rights.

The [official demonstration](https://raw.githubusercontent.com/cvlab-stonybrook/doc3D-dataset/master/demo.py)
uses dataset-specific backward-map conventions. A dense backward map is not
interchangeable with a list of photographed marker centers.

## UVDoc

The [UVDoc paper](https://arxiv.org/html/2302.02887) describes real captured
geometry combined with synthetic texture/background variation. The physical
printed grid has 89 × 61 nodes. The [capture pipeline](https://github.com/tanguymagne/UVDoc-Dataset)
and its [capture instructions](https://raw.githubusercontent.com/tanguymagne/UVDoc-Dataset/main/capture/README.md)
use UV-ink markers, UV illumination, RGB-D cameras, separate UV/regular captures,
and annotation steps. This is not evidence of simultaneous clean RGB and marker
capture with an ordinary phone. The pipeline's
[MIT license](https://raw.githubusercontent.com/tanguymagne/UVDoc-Dataset/main/LICENSE)
applies to that code; review dataset and texture rights separately.

Published textured RGB and benchmark images do not automatically expose the
physical UV dots. Detector finetuning requires actual registered marker images,
or newly rendered markers with defensible photometric assumptions. No UVDoc
finetuning or official benchmark evaluation has been performed in this project.

`flatscan import-grid` can import an actual registered marker/source pair with
MAT grid annotations. Select the array key, grid orientation, coordinate order,
reference dimensions, and coordinate convention explicitly:

- `zero-center`: zero-based pixel centers.
- `one-center`: one-based pixel centers.
- `pixel-edge`: absolute edge coordinates, shifted by half a pixel.
- `normalized-endpoints`: 0 and 1 map to first and last centers.
- `normalized-edges`: 0 and 1 map to outer image edges.

The CLI supports channel-first arrays and grid transposition. MATLAB v7.3 files
require the `mat` extra. Overlay imported labels on the marker image before
training; the importer cannot infer these conventions safely.

An 89 × 61 grid can be reduced to 9 × 7 by taking every 11th row and 10th column.
Physical boundary offsets and irregular material spacing are not supplied by
the current importer: it records a regular-grid assumption in metadata. Extend
the nominal-coordinate contract before claiming physical accuracy on a grid
that does not meet that assumption.

## Test-only image benchmarks

[DocUNet](https://www3.cs.stonybrook.edu/~cvl/docunet.html) provides real photographs
and reference scans. [WarpDoc](https://sg-vilab.github.io/event/warpdoc/) describes
1,020 images with varied folds, materials, and layouts, with digital references.
Neither source establishes registered marker measurements for these images.
A marker-dependent detector cannot be evaluated by feeding their unmarked RGB
as though dots were present. Such comparisons need a separate acquisition
protocol or an explicitly privileged geometry-only track.

The supplied name “WarpDoc-R” was not verified as a distinct release or subset
on the consulted primary project page. Specify its publication, file list, and
fold/crumple labeling before reporting subset results. No benchmark result for
that name is claimed here.
