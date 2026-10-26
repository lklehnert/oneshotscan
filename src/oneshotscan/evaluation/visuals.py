"""Draw predicted geometry after inference without changing scanner inputs."""

import numpy as np
from PIL import Image, ImageDraw


def prediction_overlay(image, boundary, grid):
    preview = Image.fromarray(np.rint(image * 255).clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(preview)

    for row in grid[::3]:
        draw.line([tuple(point) for point in row], fill=(230, 0, 180), width=1)

    for column in grid[:, ::3].transpose(1, 0, 2):
        draw.line([tuple(point) for point in column], fill=(230, 0, 180), width=1)

    contour = boundary[:: max(1, len(boundary) // 160)]
    draw.line(
        [tuple(point) for point in contour] + [tuple(contour[0])], fill=(0, 220, 40)
    )
    return preview


def query_overlay(image, boundary, image_queries, *, boundary_count=0):
    """Draw every evaluated image coordinate without connecting query points."""
    queries = np.asarray(image_queries)
    contour = np.asarray(boundary)

    if (
        queries.ndim != 2
        or queries.shape[1:] != (2,)
        or not len(queries)
        or not np.isfinite(queries).all()
        or contour.ndim != 2
        or contour.shape[1:] != (2,)
        or len(contour) < 3
        or not np.isfinite(contour).all()
        or type(boundary_count) is not int
        or not 0 <= boundary_count <= len(queries)
    ):
        raise ValueError("Query overlays require finite image points and valid counts")

    preview = Image.fromarray(np.rint(image * 255).clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(preview, "RGBA")
    radius = max(1, round(max(preview.size) / 1000))
    interior_count = len(queries) - boundary_count

    contour = contour[:: max(1, len(contour) // 160)]
    draw.line(
        [tuple(point) for point in contour] + [tuple(contour[0])],
        fill=(0, 220, 40, 230),
        width=max(1, radius),
    )

    for index, (x, y) in enumerate(queries):
        color = (35, 110, 255, 200) if index < interior_count else (255, 145, 20, 220)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)

    return preview


def roi_overlay(image, heatmap):
    """Show the learned ROI score at native resolution, scaled per photograph."""
    import cv2

    scores = np.asarray(heatmap)

    if (
        scores.shape != image.shape[:2]
        or not np.isfinite(scores).all()
        or (scores < 0).any()
        or not (scores > 0).any()
    ):
        raise ValueError("ROI overlays need finite nonnegative image-aligned scores")

    normalized = scores / scores.max()
    levels = np.rint(normalized * 255).astype(np.uint8)
    colors = cv2.applyColorMap(levels, cv2.COLORMAP_TURBO)[..., ::-1] / 255
    blended = image.copy()
    foreground = scores > 0
    blended[foreground] = 0.4 * image[foreground] + 0.6 * colors[foreground]
    return Image.fromarray(np.rint(blended * 255).clip(0, 255).astype(np.uint8))


def save_query_visualizations(directory, *, sampling=None):
    """Render persisted model queries, ROI and fitted lattice as separate views."""
    import hashlib
    import json
    from pathlib import Path

    directory = Path(directory)
    names = (
        "sampled-queries.png",
        "roi-heatmap.png",
        "regularized-grid.png",
        "sampling-visualization.json",
    )

    if any(
        (directory / name).exists() or (directory / name).is_symlink() for name in names
    ):
        raise FileExistsError("Sampling visualizations require new output files")

    with Image.open(directory / "input.png") as source:
        image = np.asarray(source.convert("RGB"), dtype=np.float32) / 255

    with np.load(directory / "predictions.npz", allow_pickle=False) as prediction:
        boundary = prediction["boundary_xy"]
        queries = prediction["image_query_xy"]
        uv = prediction["predicted_paper_uv"]
        grid = prediction["grid_xy"]
        heatmap = prediction["roi_heatmap_photo"]

    if uv.shape != queries.shape or not np.isfinite(uv).all():
        raise ValueError("Saved query locations and paper predictions must match")

    if sampling is None:
        path = directory / "sampling.json"
        sampling = json.loads(path.read_text()) if path.is_file() else {}

    boundary_count = sampling.get("boundary_queries", 0)
    populations_known = "boundary_queries" in sampling

    if "interior_queries" in sampling and (
        type(sampling["interior_queries"]) is not int
        or sampling["interior_queries"] != len(queries) - boundary_count
    ):
        raise ValueError("Sampling population counts must match the saved queries")

    views = {
        "sampled-queries.png": query_overlay(
            image, boundary, queries, boundary_count=boundary_count
        ),
        "roi-heatmap.png": roi_overlay(image, heatmap),
        "regularized-grid.png": prediction_overlay(image, boundary, grid),
    }

    for name, view in views.items():
        view.save(directory / name)

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    receipt = {
        "schema": "oneshotscan-sampled-query-visualization-v1",
        "source_input_sha256": digest(directory / "input.png"),
        "source_predictions_sha256": digest(directory / "predictions.npz"),
        "points_drawn": len(queries),
        "query_coordinates": "predictions.npz:image_query_xy",
        "paper_predictions": "predictions.npz:predicted_paper_uv",
        "sampling": sampling,
        "query_population_colors_known": populations_known,
        "colors": {
            "blue": (
                "stochastic ROI/uniform probability-mixture queries"
                if populations_known
                else "all saved model queries; population labels unavailable"
            ),
            "orange": "predicted-boundary anchors" if populations_known else None,
            "green": "predicted page boundary",
        },
        "roi_display": "learned scores divided by the per-photo maximum",
        "fitted_lattice_hw": list(grid.shape[:2]),
        "fitted_lattice_role": "classical backward-map regularization and resampling",
        "image_resizing_applied": False,
        "model_inference_rerun": False,
        "output_sha256": {name: digest(directory / name) for name in views},
    }
    (directory / names[-1]).write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
