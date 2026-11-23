"""A small, replayable geometry-only scanner; no learned RGB output or gains.

The published UVDoc model is the geometric prior, not a new trained model.
Rendering uses the original pixels and is independent of torch.
"""

import hashlib
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from oneshotscan.data.io import write_json, write_rgb
from oneshotscan.geometry.resample import as_float_image, bilinear_samples


def analysis_crop(photo, mode):
    """Experimental contrast-based analysis ROI; never a perspective warp.

    The published network expects a page-filling image. A small sheet on a large
    background is a different input distribution. Reuse the project's classical
    complete-contour detector to remove only excess background, retaining 5%
    context. Failure to find a suitable contour leaves the full frame intact.
    """
    if mode not in {"auto", "none"}:
        raise ValueError("Crop mode must be auto or none")
    h, w = photo.shape[:2]
    full = (0, 0, w, h)
    if mode == "none" or min(h, w) < 64:
        return full, "disabled or small image"
    from oneshotscan.geometry.heuristic_evidence import _page_contour

    scale = min(1.0, 640 / max(h, w))
    small = cv2.resize(
        np.rint(photo * 255).astype(np.uint8), (round(w * scale), round(h * scale))
    )
    try:
        contour, diagnostics = _page_contour(small)
    except ValueError:
        return full, "no complete high-contrast contour; full-frame analysis"
    if diagnostics["boundary_contrast_luma"] < 8:
        return full, "weak contour; full-frame analysis"
    # Match the actual resize's pixel centers, not a rounded common scale.
    points = (contour + 0.5) * [w / small.shape[1], h / small.shape[0]] - 0.5
    minimum, maximum = points.min(0), points.max(0)
    pad = 0.05 * float(np.max(maximum - minimum))
    left, top = np.maximum(0, np.floor(minimum - pad)).astype(int)
    right, bottom = np.minimum([w, h], np.ceil(maximum + pad) + 1).astype(int)
    return (
        int(left),
        int(top),
        int(right),
        int(bottom),
    ), "contrast contour plus 5% context"


def check_grid(xy):
    """Check the Jacobian at all four corners of every bilinear cell."""
    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim != 3 or xy.shape[-1] != 2 or min(xy.shape[:2]) < 2:
        raise ValueError("Expected a rows x columns x 2 backward grid")
    if not np.isfinite(xy).all():
        raise ValueError("Backward grid contains nonfinite coordinates")
    top = xy[:-1, 1:] - xy[:-1, :-1]
    bottom = xy[1:, 1:] - xy[1:, :-1]
    left = xy[1:, :-1] - xy[:-1, :-1]
    right = xy[1:, 1:] - xy[:-1, 1:]

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    determinants = np.stack(
        [cross(top, left), cross(top, right), cross(bottom, left), cross(bottom, right)]
    )
    if np.any(determinants <= 1e-8):
        raise ValueError("Predicted grid has folded, mirrored or degenerate cells")
    return {"minimum_cell_jacobian": float(determinants.min())}


def sample_grid(xy, uv, *, alignment="endpoints", output_hw=None):
    """Evaluate grid coordinates with an explicit material-domain convention.

    UVDoc uses endpoint nodes. DocRes uses image-pixel-center map cells and
    OpenCV's half-pixel resize; output_hw makes that resize exact at output
    centers. Without output_hw, u/v denote continuous page-cell boundaries.
    """
    xy = np.asarray(xy)
    uv = np.asarray(uv, dtype=np.float64)
    output_wh = None if output_hw is None else output_hw[::-1]
    locations = _grid_locations(uv, xy.shape[:2][::-1], alignment, output_wh)
    return bilinear_samples(xy, locations)[0]


def _grid_locations(uv, grid_wh, alignment, output_wh):
    """Convert either a single axis or both x/y axes to grid pixel centers."""
    grid_wh = np.asarray(grid_wh)
    if alignment == "endpoints":
        return uv * (grid_wh - 1)

    if alignment == "opencv":
        if output_wh is not None:
            output_wh = np.asarray(output_wh)
            uv = (uv * (output_wh - 1) + 0.5) / output_wh
        return uv * grid_wh - 0.5

    raise ValueError("Grid alignment must be endpoints or opencv")


def render_raw(
    photo, xy, output_hw, *, tile_rows=128, alignment="endpoints", device="cpu"
):
    """One bilinear source sampling pass, bounded working memory, no RGB edits.

    Unsupported pixels are white and explicitly false in the returned mask.
    This mask describes photo bounds, NOT page segmentation or occlusion.
    CUDA is opt-in and never falls back silently to the CPU reference.
    """
    if device not in {"cpu", "cuda"}:
        raise ValueError("Render device must be cpu or cuda")

    photo = as_float_image(photo)
    if photo.ndim != 3 or photo.shape[-1] != 3:
        raise ValueError("Raw rendering requires RGB pixels")

    check_grid(xy)
    height, width = output_hw
    if (
        not isinstance(height, (int, np.integer))
        or not isinstance(width, (int, np.integer))
        or min(height, width) < 2
        or max(height, width) > 8192
        or not isinstance(tile_rows, (int, np.integer))
        or tile_rows < 1
    ):
        raise ValueError(
            "Output sides must be integers in [2, 8192]; positive tile rows"
        )

    if device == "cuda":
        from oneshotscan.pipeline.raw_render_cuda import render_cuda_tiles

        xy = np.asarray(xy)
        if xy.dtype.kind not in "iuf" or xy.dtype.itemsize > 8:
            raise ValueError(
                "CUDA requires a real grid with at most 64-bit coordinates"
            )

        u = _grid_locations(np.linspace(0, 1, width), xy.shape[1], alignment, width)
        v = _grid_locations(
            np.arange(height) / (height - 1), xy.shape[0], alignment, height
        )
        return render_cuda_tiles(photo, xy, u, v, tile_rows=tile_rows)

    image = np.empty((height, width, 3), dtype=np.float32)
    valid = np.empty((height, width), dtype=bool)
    for start in range(0, height, tile_rows):
        stop = min(start + tile_rows, height)
        u, v = np.meshgrid(
            np.linspace(0, 1, width), np.arange(start, stop) / (height - 1)
        )
        source_xy = sample_grid(
            xy, np.stack([u, v], axis=-1), alignment=alignment, output_hw=output_hw
        )
        pixels, supported = bilinear_samples(photo, source_xy)
        pixels[~supported] = 1
        image[start:stop] = pixels
        valid[start:stop] = supported
    return image, valid


def output_size(xy, long_edge=2400, aspect_ratio=None):
    """Choose a canvas, not a metric reconstruction of unknown paper dimensions.

    Without a supplied width/height ratio use median projected grid arc lengths.
    This is a transparent foreshortening-biased estimate, not an A4 assumption.
    """
    if not isinstance(long_edge, int) or not 32 <= long_edge <= 8192:
        raise ValueError("Long edge must be an integer in [32, 8192]")
    if aspect_ratio is None:
        horizontal = np.linalg.norm(np.diff(xy, axis=1), axis=-1).sum(axis=1)
        vertical = np.linalg.norm(np.diff(xy, axis=0), axis=-1).sum(axis=0)
        aspect_ratio = float(np.median(horizontal) / np.median(vertical))
    if not np.isfinite(aspect_ratio) or not 0.1 <= aspect_ratio <= 10:
        raise ValueError("Width/height ratio must be finite and in [0.1, 10]")
    if aspect_ratio <= 1:
        return long_edge, max(2, round((long_edge - 1) * aspect_ratio) + 1)
    return max(2, round((long_edge - 1) / aspect_ratio) + 1), long_edge


def source_digest(photo):
    """Hash decoded, EXIF-oriented normalized RGB, including shape."""
    photo = np.ascontiguousarray(photo, dtype="<f4")
    return hashlib.sha256(str(photo.shape).encode() + photo.tobytes()).hexdigest()


class RawScanner:
    def __init__(
        self,
        checkpoint,
        *,
        device="cpu",
        geometry="uvdoc",
        mask_checkpoint=None,
        quality="fast",
        refine_boundary=False,
    ):
        if quality not in {"fast", "balanced", "framed"}:
            raise ValueError("Quality must be fast, balanced or framed")
        if geometry != "uvdoc" and (quality != "fast" or refine_boundary):
            raise ValueError("Consensus/framing/boundary options apply only to UVDoc")
        self.quality = quality
        self.refine_boundary = refine_boundary
        if geometry == "uvdoc":
            from oneshotscan.geometry.rgb_grid import RGBGridPredictor

            self.predictor = RGBGridPredictor(checkpoint, device=device)
            if quality != "fast":
                from oneshotscan.geometry.framed_grid import FramedGridPredictor

                foreground = None
                if quality == "framed":
                    from oneshotscan.geometry.docres import PaperMaskPredictor

                    if mask_checkpoint is None:
                        raise ValueError(
                            "Framed quality requires its pinned mask checkpoint"
                        )
                    foreground = PaperMaskPredictor(mask_checkpoint, device=device)
                self.predictor = FramedGridPredictor(
                    self.predictor,
                    foreground=foreground,
                    safe_fallback=True,
                )
        elif geometry == "docres":
            from oneshotscan.geometry.docres import DocResPredictor

            if mask_checkpoint is None:
                raise ValueError("DocRes requires its pinned mask checkpoint")
            self.predictor = DocResPredictor(checkpoint, mask_checkpoint, device=device)
        else:
            raise ValueError("Unknown geometry model")

    def scan(
        self,
        photo,
        *,
        long_edge=2400,
        aspect_ratio=None,
        rotate=0,
        crop="none",
        render_device="cpu",
    ):
        """Rotate the analysis frame CCW if requested, then map to source pixels.

        The output follows that requested reading orientation; it is NOT rotated
        back. No orientation is inferred from ground truth or OCR.
        """
        start = time.perf_counter()
        photo = as_float_image(photo)
        if getattr(self, "quality", "fast") == "framed" and crop != "none":
            raise ValueError(
                "Do not combine learned framing with experimental --crop auto"
            )
        if rotate not in {0, 90, 180, 270}:
            raise ValueError("Rotation must be 0, 90, 180 or 270 degrees CCW")
        turns = rotate // 90
        oriented = np.rot90(photo, turns).copy()
        box, crop_reason = analysis_crop(oriented, crop)
        left, top, right, bottom = box
        prediction = self.predictor.predict_frame(oriented[top:bottom, left:right])
        xy = prediction["xy"].copy() + [left, top]
        # Undo analysis-frame rotation in coordinates, not by resampling RGB.
        height, width = photo.shape[:2]
        if turns == 1:
            xy = np.stack([width - 1 - xy[..., 1], xy[..., 0]], axis=-1)
        elif turns == 2:
            xy = [width - 1, height - 1] - xy
        elif turns == 3:
            xy = np.stack([xy[..., 1], height - 1 - xy[..., 0]], axis=-1)
        geometry = check_grid(xy)
        boundary_diagnostics = None
        if getattr(self, "refine_boundary", False):
            from oneshotscan.geometry.boundary_refinement import refine_boundary_grid

            refined = refine_boundary_grid(photo, xy)
            xy, boundary_diagnostics = refined.xy, refined.diagnostics
            geometry = check_grid(xy)
        size = output_size(xy, long_edge, aspect_ratio)
        alignment = prediction.get("grid_alignment", "endpoints")
        image, valid = render_raw(
            photo, xy, size, alignment=alignment, device=render_device
        )
        return {
            "image": image,
            "valid": valid,
            "xy": xy.astype(np.float64),
            "diagnostics": {
                "backend": getattr(self.predictor, "backend", "published-uvdoc-raw-v1"),
                "geometry": prediction.get("geometry_diagnostics", {}),
                "quality": getattr(self, "quality", "injected-predictor"),
                "boundary_refinement": boundary_diagnostics,
                "checkpoint_sha256": self.predictor.checkpoint_sha256,
                "source_sha256": source_digest(photo),
                "source_hw": list(photo.shape[:2]),
                "output_hw": list(size),
                "grid_alignment": alignment,
                "render_device": render_device,
                "analysis_rotation_ccw": rotate,
                "analysis_crop_xyxy_in_rotated_frame": list(box),
                "analysis_crop_mode": crop,
                "analysis_crop_reason": crop_reason,
                "aspect_source": "supplied" if aspect_ratio else "projected-grid-arcs",
                "photo_bounds_valid_fraction": float(valid.mean()),
                "illumination_correction": False,
                "generated_texture": False,
                "sampling": f"{alignment} bilinear coordinates; one original-RGB bilinear pass",
                "seconds": time.perf_counter() - start,
                **geometry,
            },
        }


def save_raw_scan(directory, result):
    """Keep the exact grid and validity mask alongside the lossless PNG."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    write_rgb(directory / "scan.png", result["image"])
    Image.fromarray(result["valid"].astype(np.uint8) * 255).save(
        directory / "valid.png"
    )
    np.savez_compressed(
        directory / "backward-map.npz",
        xy=result["xy"],
        output_hw=result["diagnostics"]["output_hw"],
        source_hw=result["diagnostics"]["source_hw"],
        grid_alignment=result["diagnostics"].get("grid_alignment", "endpoints"),
    )
    write_json(directory / "diagnostics.json", result["diagnostics"])
