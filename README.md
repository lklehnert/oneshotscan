# oneshotscan

oneshotscan is being rebuilt to scan an ordinary, unmarked RGB photograph using
its camera intrinsics. The capture interface accepts only the photograph and a
3 × 3 pinhole calibration matrix expressed in that photograph’s pixel coordinates.
Paper proportions and orientation are predicted automatically. Absolute physical
paper dimensions cannot be recovered from these inputs alone.

## Current implementation

The requested pipeline has five learned stages:

1. Predict the page boundary from the photograph.
2. Predict width-to-height ratio from the boundary and calibration.
3. Predict a material-coordinate point grid from the page RGB.
4. Estimate present illumination with spherical harmonics.
5. Correct illumination using the predicted geometry and lighting.

Between stages 3 and 4, classical interpolation constructs a backward map and
resamples the original photograph. The geometry stage generates no document
content. Paper-mask-aware filtering excludes pixels outside the predicted page.

Stages 1–3 are connected in `GeometryScanner.scan(photo, intrinsics)`. Stages 4
and 5 are under implementation. The existing paper-aware lighting U-Net remains
available separately; it does not yet consume spherical-harmonic predictions.

| Component | Current evidence |
| --- | --- |
| Boundary | 114,737 parameters; selected validation IoU 0.9942 on UVDoc RGB compositions |
| Aspect ratio | 13,377 parameters; p95 relative error 23.08% with projected-label boundaries on held-out UVDoc surfaces |
| RGB grid reference | Published UVDoc weights; 8,003,463 parameters and 18.30 billion Conv/Linear MACs per page |
| Geometric integration | Four held-out RGB compositions produced complete predicted-page maps; this check used a fixed aspect ratio |

These measurements cover different development protocols. They do not establish
end-to-end accuracy on ordinary phone captures. The aspect model’s error and the
reference grid model’s computational cost still need improvement.

The deployment target is single-digit seconds on a mid-range phone, including
GPU acceleration where available. Device-independent operation counts guide the
architecture work. Phone latency and GPU-delegate compatibility remain unmeasured.

## Python geometry API

Install the package with its PyTorch dependency:

```bash
python3 -m pip install -e '.[train]'
```

With the development model assets installed in their recorded project locations:

```python
import numpy as np
from oneshotscan.data import read_rgb
from oneshotscan.scanner import GeometryScanner

photo = read_rgb("photo.png")
intrinsics = np.load("intrinsics.npy")
scanner = GeometryScanner()
result = scanner.scan(photo, intrinsics)
scan_rgb = result["restoration"].result.image
```

Model installation and execution-device selection are scanner configuration;
individual captures require no page-size, orientation, marker or reference-image
argument. Intrinsics must describe the supplied image after any rotation, crop or
resize. Pages cut off by the camera frame are rejected.

## Data and historical results

Training is restricted to Doc3D and UVDoc. Current boundary and aspect training
uses UVDoc geometries with geometry-disjoint validation sessions and disjoint
texture families. The published grid reference was trained by its authors on
Doc3D and UVDoc. A project-trained Doc3D subset is still blocked by the dataset’s
access conditions; an authorized local copy is required. Future subset preparation
must exclude or replace pure-black backgrounds.

The earlier gallery and its numerical results used an additional marker channel.
They are retained in the [historical marker-assisted report](docs/historical-marker-readme.md)
and cannot establish RGB-only scanning quality. New RGB-only gallery images must
show the actual predicted grid and separate rectification, raw illumination field
and corrected output columns.

Primary model source: [UVDoc](https://github.com/tanguymagne/UVDoc).
Dataset sources: [UVDoc-Dataset](https://github.com/tanguymagne/UVDoc-Dataset) and
[Doc3D](https://huggingface.co/datasets/StonyBrook-CVLab/doc3D-dataset).
