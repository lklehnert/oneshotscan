#!/usr/bin/env python3
"""Compare baseline, detected-crease and oracle-crease scans on known geometry."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import runpy
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np

import synthetic_documents as documents


SEED = 58241
CHART_METRICS = ("chart_inverse_coverage", "chart_row_bend_rms_800", "chart_row_tilt_rms_800",
                 "chart_row_spacing_rms_800", "chart_column_drift_rms_800")
PHOTO = (680, 864)
REFERENCE_HW = (800, 595)
MIN_CONTOUR_IOU = .97
MAX_CONTOUR_EDGE_P95_FRACTION = .015
CASES = (
    ("flat", [], [], 0.0, False),
    ("rounded", [], [], 37.0, False),
    ("horizontal", [], [0.44], 0.0, False),
    ("horizontal-faint", [], [0.55], 7.0, True),
    ("vertical", [0.47], [], 0.0, False),
    ("vertical-faint", [0.53], [], 7.0, True),
    ("accordion", [], [0.30, 0.66], 0.0, False),
    ("accordion-faint", [], [0.34, 0.70], 8.0, True),
    ("cross", [0.46], [0.48], 0.0, False),
    ("cross-faint", [0.54], [0.52], 6.0, True),
)


def chart(folds_u, folds_v, rounding, rng):
    # The displacement is continuous, with independent derivatives on
    # either face of a crease. Different panel scales and shear keep this
    # family from reducing to a single affine warp.
    terms_u = [(a, np.array([rng.uniform(-65, 65), rng.uniform(45, 80)])
                * (-1 if i % 2 else 1)) for i, a in enumerate(folds_u)]
    terms_v = [(a, np.array([rng.uniform(45, 80), rng.uniform(55, 85)])
                * (-1 if i % 2 else 1)) for i, a in enumerate(folds_v)]
    angle = rng.uniform(-0.15, 0.15)
    ca, sa = np.cos(angle), np.sin(angle)
    perspective = rng.uniform(-38, 38)

    def hinge(t, a):
        return abs(t - a) - ((1 - t) * a + t * (1 - a))

    def backward(u, v):
        x = 515 * (u - 0.5) + perspective * (u - 0.5) * (v - 0.5)
        y = 695 * (v - 0.5) + 35 * (u - 0.5) * (v - 0.5)
        for a, amp in terms_u:
            bend = hinge(u, a) * (0.75 + 0.5 * v)
            x, y = x + amp[0] * bend, y + amp[1] * bend
        for a, amp in terms_v:
            bend = hinge(v, a) * (1.20 - 0.4 * u)
            x, y = x + amp[0] * bend, y + amp[1] * bend
        x += rounding * (np.sin(np.pi * v) - 0.45 * np.sin(np.pi * u))
        y += rounding * 0.7 * np.sin(np.pi * u)
        return PHOTO[0] / 2 + ca * x - sa * y, PHOTO[1] / 2 + sa * x + ca * y

    return backward


def photo(folds_u, folds_v, rounding, faint, rng, folder):
    backward = chart(folds_u, folds_v, rounding, rng)
    yy, xx = np.indices(PHOTO[::-1], dtype=np.float32)
    u, v = (xx - PHOTO[0] / 2) / 515 + 0.5, (yy - PHOTO[1] / 2) / 695 + 0.5
    for _ in range(10):
        x, y = backward(u, v)
        xa, ya = backward(u + 0.001, v)
        xb, yb = backward(u, v + 0.001)
        a, b, c, d = xa - x, xb - x, ya - y, yb - y
        determinant = a * d - b * c
        if not (determinant > 0).all():
            raise ValueError("Synthetic chart reverses direction")
        u -= np.clip(((x - xx) * d - (y - yy) * b) / determinant, -200, 200) * 0.001
        v -= np.clip(((y - yy) * a - (x - xx) * c) / determinant, -200, 200) * 0.001
    inside = (u >= 0) & (v >= 0) & (u <= 1) & (v <= 1)
    x, y = backward(u, v)
    if np.max(np.hypot(x[inside] - xx[inside], y[inside] - yy[inside])) > 0.03:
        raise ValueError("Synthetic inverse did not converge")

    flat = np.full(REFERENCE_HW, 231, dtype=np.uint8)
    words = ["The", "paper", "crosses", "its", "fold", "sample", "printed", "line",
             "edge", "and", "we", "compare", "these", "points", "inside"]
    cv2.putText(flat, "GEOMETRY SAMPLE", (45, 73), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 39, 2, cv2.LINE_AA)
    for row in range(116, 732, 22):
        text = " ".join(rng.choice(words, 15))
        while cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0][0] > 494:
            text = text.rsplit(" ", 1)[0]
        cv2.putText(flat, text, (45, row), cv2.FONT_HERSHEY_SIMPLEX, 0.48, 46, 1, cv2.LINE_AA)
    content = cv2.remap(flat, np.float32(u * (flat.shape[1] - 1)), np.float32(v * (flat.shape[0] - 1)),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    light = 1.0 + 0.085 * np.sin(2.6 * v + rng.uniform(-1, 1)) - 0.06 * u
    for axis, folds in ((u, folds_u), (v, folds_v)):
        for i, fold in enumerate(folds):
            amount = (0.035 if faint else 0.125) * (-1 if i % 2 else 1)
            light += amount * np.tanh((axis - fold) * 600)
            light -= (0.037 if faint else 0.075) * np.exp(-0.5 * ((axis - fold) / 0.003)**2)
    if not folds_u and not folds_v:
        # A visible shadow on a sheet with continuous geometry.
        light -= 0.09 * np.tanh(32 * (v - 0.53 + 0.075 * u))
    background = 100 + 11 * np.sin(xx / 37 + yy / 120) + rng.normal(0, 3.2, xx.shape)
    gray = np.where(inside, content * light, background).clip(0, 255).astype(np.uint8)
    rgb = np.stack((gray, np.where(inside, gray, gray * 0.95),
                    np.where(inside, gray, gray * 0.89)), axis=-1).astype(np.uint8)
    cv2.imwrite(str(folder / "photo.png"), cv2.GaussianBlur(rgb, (0, 0), 0.48))
    cv2.imwrite(str(folder / "reference.png"), flat)
    t = np.linspace(0, 1, 89)
    lines = [np.stack(backward(t, np.full_like(t, f)), axis=-1).tolist() for f in folds_v]
    lines += [np.stack(backward(np.full_like(t, f), t), axis=-1).tolist() for f in folds_u]
    if lines:
        (folder / "oracle.json").write_text(json.dumps(lines), encoding="utf-8")
    uv = np.meshgrid(np.linspace(0, 1, 151), np.linspace(0, 1, 201))
    truth = np.stack(backward(*uv), axis=-1)
    np.save(folder / "truth.npy", truth)
    return truth, uv


def scanner_fold_lines(folds):
    lines = []
    for fold in folds:
        points = np.float32(fold["xy"])
        # Preserve the measured shape to subpixel accuracy and respect the
        # scanner's cap on the number of vertices per polyline.
        tolerance = .1
        line = cv2.approxPolyDP(points, tolerance, False)
        while len(line) > 128:
            tolerance *= 2
            line = cv2.approxPolyDP(points, tolerance, False)
        lines.append(line[:, 0].tolist())
    return lines


def scan(args, folder, tag, lines=None):
    diagnostics = folder / tag
    command = [str(args.scanner), str(folder / "photo.png"),
               "--device", "cpu", "--threads", "1", "--long-edge", "900", "--raw-output",
               "--output", str(folder / f"{tag}.png"), "--artifacts", str(diagnostics)]
    if args.scanner_models is not None:
        command += ["--models", str(args.scanner_models)]
    if tag == "baseline" and getattr(args, "geometry_stages", False):
        command.append("--geometry-stages")
    if lines is not None:
        command += ["--fold-lines" if tag == "oracle" else "--detected-fold-lines", str(lines)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=240, check=False)
    (folder / f"{tag}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"Scanner exited {result.returncode}")


def sample_grid(grid, u, v):
    x, y = u * (grid.shape[1] - 1), v * (grid.shape[0] - 1)
    col = np.minimum(x.astype(int), grid.shape[1] - 2)
    row = np.minimum(y.astype(int), grid.shape[0] - 2)
    a, b = (x - col)[..., None], (y - row)[..., None]
    top = (1 - a) * grid[row, col] + a * grid[row, col + 1]
    bottom = (1 - a) * grid[row + 1, col] + a * grid[row + 1, col + 1]
    return (1 - b) * top + b * bottom


def fold_bend_error(residual, axes):
    # A centered second difference measures the local change in the map
    # across a crease. Translation, shear and other affine errors cancel.
    radius = .025
    parts = []
    for i, (a, b, offset) in enumerate(axes):
        normal = np.array([a, b])
        tangent = np.array([-b, a])
        center = offset * normal + np.linspace(-.71, .71, 201)[:, None] * tangent
        valid = (abs(center) <= .45 - radius).all(axis=1)
        for j, (c, d, shift) in enumerate(axes):
            if i != j:
                # Exclude probes whose stencil could cross another crease.
                valid &= abs(center @ [c, d] - shift) > radius
        points = center[valid] + .5
        if not len(points):
            continue
        sample = lambda step: sample_grid(residual, *(points + step * normal).T)
        bend = (sample(-radius) + sample(radius) - 2 * sample(0)) / 2
        parts.append(np.sum(bend**2, axis=1))
    return float(np.sqrt(np.mean(np.concatenate(parts)))) if parts else None


def invert_grid(grid, source, uv):
    """Locate photo points in the output chart, given initial chart coordinates."""
    step = .001
    for _ in range(8):
        point = sample_grid(grid, *uv.T)
        dx, dy = (source - point).T
        u, v = uv.T
        u0, u1 = np.maximum(u - step, 0), np.minimum(u + step, 1)
        v0, v1 = np.maximum(v - step, 0), np.minimum(v + step, 1)
        ax, ay = ((sample_grid(grid, u1, v) - sample_grid(grid, u0, v))
                  / (u1 - u0)[:, None]).T
        bx, by = ((sample_grid(grid, u, v1) - sample_grid(grid, u, v0))
                  / (v1 - v0)[:, None]).T
        det = ax * by - ay * bx
        safe = np.where(det > 1e-8, det, np.inf)
        uv = np.clip(uv + np.column_stack(((dx * by - dy * bx) / safe,
                                          (ax * dy - ay * dx) / safe)), 0., 1.)
    matched = np.linalg.norm(sample_grid(grid, *uv.T) - source, axis=1) <= 1.
    return uv, matched


def chart_row_error(grid, truth, reference_hw):
    """Measure row geometry and lateral drift of vertical material lines."""
    samples = np.linspace(.075, .925, 36)
    u, v = np.meshgrid(samples, samples)
    expected = sample_grid(truth, u, v).reshape(-1, 2)
    initial = np.column_stack((u.ravel(), v.ravel()))
    found, matched = invert_grid(grid, expected, initial)
    coverage = float(matched.mean())
    report = dict.fromkeys(CHART_METRICS)
    report["chart_inverse_coverage"] = coverage
    if coverage < .85:
        return report

    height, width = reference_hw
    scale = 800 / max(reference_hw)
    output = found.reshape(*u.shape, 2) * [width * scale, height * scale]
    valid_points = matched.reshape(u.shape)
    # Row-wise line fits cannot see a horizontal translation that varies
    # with height. Measure the horizontal scatter within each true column.
    drift_squared = []
    for column, valid in zip(output[..., 0].T, valid_points.T, strict=True):
        if valid.sum() >= .75 * len(samples):
            positions = column[valid]
            drift_squared.extend((positions - positions.mean())**2)
    if drift_squared:
        report["chart_column_drift_rms_800"] = float(np.sqrt(np.mean(drift_squared)))

    bend_squared, tilt_squared, spacing_squared = [], [], []
    for row, valid in zip(output, valid_points, strict=True):
        if valid.sum() < .75 * len(samples):
            continue
        positions = row[valid]
        centered = positions - positions.mean(axis=0)
        _, axes = np.linalg.eigh(centered.T @ centered)
        across, along = axes.T
        bend_squared.extend((centered @ across)**2)
        projected = centered @ along
        tilt_squared.extend((projected * along[1])**2)
        offsets = samples[valid] - samples[valid].mean()
        slope = (offsets @ projected) / (offsets @ offsets)
        spacing_squared.extend((projected - slope * offsets)**2)
    if bend_squared:
        report["chart_row_bend_rms_800"] = float(np.sqrt(np.mean(bend_squared)))
        report["chart_row_tilt_rms_800"] = float(np.sqrt(np.mean(tilt_squared)))
        report["chart_row_spacing_rms_800"] = float(np.sqrt(np.mean(spacing_squared)))
    return report


def fold_chart_error(grid, curves, normals):
    """Measure crease placement in the chart, given the crease in the photo."""
    stride_y, stride_x = np.maximum(1, np.array(grid.shape[:2]) // 40)
    coarse = grid[::stride_y, ::stride_x]
    sizes = np.array(grid.shape[1::-1]) - 1
    errors = []
    attempted = 0
    for curve, (a, b, _, _) in zip(curves, normals, strict=True):
        source = np.asarray(curve["xy"])[::5]
        reference = np.asarray(curve["uv"])[::5]
        inside = ((reference >= .05) & (reference <= .95)).all(axis=1)
        source, reference = source[inside], reference[inside]
        attempted += len(source)
        distance = np.sum((coarse.reshape(1, -1, 2) - source[:, None, :])**2, axis=-1)
        row, col = np.unravel_index(distance.argmin(axis=1), coarse.shape[:2])
        uv = np.column_stack((col * stride_x, row * stride_y)) / sizes
        uv, matched = invert_grid(grid, source, uv)
        errors.extend(((uv - reference) @ [a, b])[matched])
    return {
        "normal_rms": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        "matched": len(errors),
        "attempted": attempted,
    }


def evaluate(grid, truth, uv, folds_u, folds_v, grid_uv=None, *, fold_normals=(), paper=None):
    u, v = uv
    fit = sample_grid(grid, *(uv if grid_uv is None else grid_uv))
    residual = fit - truth
    error = np.linalg.norm(residual, axis=-1)
    central = (u >= 0.05) & (u <= 0.95) & (v >= 0.05) & (v <= 0.95)
    near = np.zeros_like(central)
    axes = [(1., 0., line - .5) for line in folds_u]
    axes += [(0., 1., line - .5) for line in folds_v]
    axes += [(a, b, offset) for a, b, offset, _ in fold_normals]
    for a, b, offset in axes:
        near |= abs(a * (u - .5) + b * (v - .5) - offset) <= .04
    border = (u == 0) | (u == 1) | (v == 0) | (v == 1)
    background = None
    if paper is not None:
        x, y = fit[border].astype(np.float32).T
        coverage = cv2.remap(np.float32(paper != 0), x[None], y[None],
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        background = float(np.mean(coverage < 0.1))
    rms = lambda mask: float(np.sqrt(np.mean(error[mask]**2)))
    return {
        "mean_px": float(np.mean(error[central])),
        "rms_px": rms(central),
        "near_fold_rms_px": rms(central & near) if (central & near).any() else None,
        "fold_bend_rms_px": fold_bend_error(residual, axes),
        "outer_border_rms_px": rms(border),
        "outer_background_fraction": background,
    }


def measure_fold_placement(folder, truth, uv, folds_u, folds_v):
    pipeline = json.loads((folder / "pipeline.json").read_text(encoding="utf-8"))
    grid = np.load(folder / "backward-map.npy", allow_pickle=False)
    receipt = pipeline["supplied_folds"]
    cols = sorted(index / (grid.shape[1] - 1) for index in receipt["grid_columns"])
    rows = sorted(index / (grid.shape[0] - 1) for index in receipt["grid_rows"])
    result = {"expected_columns": folds_u, "expected_rows": folds_v,
              "observed_columns": cols, "observed_rows": rows}
    if len(cols) != len(folds_u) or len(rows) != len(folds_v):
        return result
    # Give the existing map the true crease positions on the flat chart.
    # This diagnostic uses ground truth unavailable during a real scan.
    u, v = uv
    sample_u = np.interp(u, [0, *folds_u, 1], [0, *cols, 1])
    sample_v = np.interp(v, [0, *folds_v, 1], [0, *rows, 1])
    result["score_with_known_output_positions"] = evaluate(
        grid, truth, uv, folds_u, folds_v, (sample_u, sample_v))
    return result


def aspect_error(output_hw, reference_hw):
    # The normalized grid alone cannot reveal an anisotropic output raster.
    height, width = output_hw
    ref_height, ref_width = reference_hw
    return float(abs(np.log((width / height) / (ref_width / ref_height))))


def measure_runs(folder, status, truth, uv, folds_u, folds_v, fold_normals=(), paper=None,
                 fold_curves=(), *, reference_hw=None):
    def evaluate_grid(grid):
        score = evaluate(grid, truth, uv, folds_u, folds_v, fold_normals=fold_normals, paper=paper)
        if reference_hw is not None:
            score.update(chart_row_error(grid, truth, reference_hw))
        if fold_curves:
            score["fold_chart"] = fold_chart_error(grid, fold_curves, fold_normals)
        return score
    evaluations = {}
    for tag in ("baseline", "comparison", "detected", "oracle", "reviewed_reference"):
        if tag not in status:
            continue
        if status[tag] == "applied":
            grid = np.load(folder / tag / "backward-map.npy", allow_pickle=False)
            evaluations[tag] = evaluate_grid(grid)
            receipt = folder / tag / "pipeline.json"
            if reference_hw is not None and receipt.is_file():
                output_hw = json.loads(receipt.read_text(encoding="utf-8")).get("output_hw")
                if output_hw:
                    evaluations[tag]["aspect_log_error"] = aspect_error(output_hw, reference_hw)
        elif tag not in ("baseline", "comparison") and "baseline" in evaluations:
            evaluations[tag] = evaluations["baseline"]
    return evaluations


def nearest_on_edge(points, edge):
    """Return each point's distance to the edge and arc length of its projection."""
    segments = np.diff(edge, axis=0)
    offsets = points[:, None] - edge[None, :-1]
    squared_lengths = np.sum(segments**2, axis=1)
    fractions = np.einsum("ijk,jk->ij", offsets, segments) / np.maximum(squared_lengths, 1e-12)
    fractions = np.clip(fractions, 0., 1.)
    squared_distances = np.sum((offsets - fractions[..., None] * segments)**2, axis=-1)
    nearest = squared_distances.argmin(axis=1)
    indexes = np.arange(len(points))
    lengths = np.sqrt(squared_lengths)
    arc = np.r_[0., np.cumsum(lengths)]
    positions = arc[nearest] + fractions[indexes, nearest] * lengths[nearest]
    return squared_distances[indexes, nearest], positions, arc


def contour_quality(grid, truth, photo_hw, paper=None):
    t = np.linspace(0, 1, 125)
    zeros, ones = np.zeros_like(t), np.ones_like(t)
    sides = ((t, zeros), (ones, t), (t[::-1], ones), (zeros, t[::-1]))
    observed, expected = [
        np.array([sample_grid(field, u, v) for u, v in sides]) for field in (grid, truth)
    ]
    corners = expected[:, 0]
    same_orientation = min(range(4), key=lambda k: np.linalg.norm(
        observed[:, 0] - np.roll(corners, k, axis=0))) == 0
    distances = np.linalg.norm(observed[:, :, None] - expected[:, None, :], axis=-1)
    side_p95 = np.maximum(np.quantile(distances.min(axis=1), .95, axis=1),
                          np.quantile(distances.min(axis=2), .95, axis=1))

    def footprint(rim):
        mask = np.zeros(photo_hw, np.uint8)
        vertices = np.rint(rim.reshape(-1, 2) * 16).astype(np.int32)
        cv2.fillPoly(mask, [vertices], 1, shift=4)
        return mask

    actual = footprint(observed)
    reference = footprint(expected) if paper is None else paper != 0
    union = np.count_nonzero(actual | reference)
    iou = np.count_nonzero(actual & reference) / union if union else 0.
    accepted = bool(same_orientation and iou >= MIN_CONTOUR_IOU
                    and side_p95.max() <= MAX_CONTOUR_EDGE_P95_FRACTION * max(photo_hw))
    correspondence_rms = np.sqrt(np.mean(np.sum((observed - expected)**2, axis=-1), axis=1))
    shape_rms, along_rms = [], []
    for actual_edge, expected_edge in zip(observed, expected, strict=True):
        forward, positions, arc = nearest_on_edge(actual_edge, expected_edge)
        backward, _, _ = nearest_on_edge(expected_edge, actual_edge)
        shape_rms.append(float(np.sqrt((forward.mean() + backward.mean()) / 2)))
        along_rms.append(float(np.sqrt(np.mean((positions - arc)**2))))
    corner_error = np.linalg.norm(observed[:, 0] - corners, axis=1)
    return dict(accepted=accepted, iou=iou, same_orientation=same_orientation,
                edge_p95_px=side_p95.tolist(), edge_correspondence_rms_px=correspondence_rms.tolist(),
                edge_shape_rms_px=shape_rms, edge_along_rms_px=along_rms, corner_error_px=corner_error.tolist())


OPTIONAL_STAGES = {"row-alignment", "plane", "directions", "baselines", "render"}


def measure_geometry_stages(folder, truth, uv, folds_u, folds_v, fold_normals, photo_hw, paper,
                            *, reference_hw=None):
    maps = {stage: f"stage-{stage}.npy"
            for stage in ("localized", "text", "boundary", "surface", "row-alignment", "paragraph", "plane", "directions",
                          "baselines")}
    maps["final"] = "backward-map.npy"
    stages = {}
    for stage, filename in maps.items():
        path = folder / filename
        if stage in OPTIONAL_STAGES and not path.is_file():
            continue
        grid = np.load(path, allow_pickle=False)
        geometry = evaluate(grid, truth, uv, folds_u, folds_v, fold_normals=fold_normals, paper=paper)
        if reference_hw is not None:
            geometry.update(chart_row_error(grid, truth, reference_hw))
        stages[stage] = {
            "geometry": geometry,
            "contour": contour_quality(grid, truth, photo_hw, paper),
        }
    # Sample density is chosen after all grid updates. Compare both sizes on
    # the exact same final map and require its contour to pass independently.
    receipt = folder / "pipeline.json"
    if reference_hw is not None and receipt.is_file():
        sizes = json.loads(receipt.read_text(encoding="utf-8"))
        if "projected_hw" in sizes and "output_hw" in sizes:
            stages["final"]["geometry"]["aspect_log_error"] = aspect_error(
                sizes["projected_hw"], reference_hw)
            stages["render"] = {
                "geometry": {"aspect_log_error": aspect_error(sizes["output_hw"], reference_hw)},
                "contour": stages["final"]["contour"],
            }
    return stages


def summarize_geometry_stages(rows):
    transitions = (("localized", "text"), ("text", "boundary"), ("boundary", "surface"),
                   ("surface", "paragraph"), ("surface", "row-alignment"),
                   ("row-alignment", "paragraph"), ("paragraph", "plane"), ("plane", "directions"),
                   ("paragraph", "directions"),
                   ("directions", "baselines"), ("baselines", "final"), ("directions", "final"),
                   ("paragraph", "final"), ("final", "render"))
    result = {}
    for before, after in transitions:
        qualified_input = before in ("boundary", "surface", "paragraph", "final") or before in OPTIONAL_STAGES
        observed = [row for row in rows
                    if before in row["geometry_stages"] and after in row["geometry_stages"]]
        if not observed and {before, after} & OPTIONAL_STAGES:
            continue
        cases = [row for row in observed
                 if not qualified_input or row["geometry_stages"][before]["contour"]["accepted"]]
        metrics = {}
        for metric in ("rms_px", "near_fold_rms_px", "fold_bend_rms_px", "outer_border_rms_px",
                       *CHART_METRICS, "aspect_log_error"):
            pairs = [(row["geometry_stages"][before]["geometry"].get(metric),
                      row["geometry_stages"][after]["geometry"].get(metric)) for row in cases]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            if pairs:
                a, b = np.asarray(pairs).T
                metrics[metric] = {"pages": len(pairs), "before": float(a.mean()),
                                   "after": float(b.mean()), "delta": float((b - a).mean())}
        result[f"{before}_to_{after}"] = {"requires_qualified_input_contour": qualified_input,
                                          "pages": len(cases), "metrics": metrics}
    return result


def fold_input_review(folder, status, truth, photo_hw, paper):
    baseline = np.load(folder / "baseline" / "backward-map.npy", allow_pickle=False)
    contour = contour_quality(baseline, truth, photo_hw, paper)
    variants = {}
    for tag in ("detected", "oracle", "reviewed_reference"):
        if tag not in status:
            continue
        path = folder / tag / "before-supplied-folds.npy"
        if not contour["accepted"]:
            variants[tag] = "baseline contour failed"
        elif status[tag] in ("no proposal", "no actual crease"):
            variants[tag] = "qualified"
        elif not path.is_file():
            variants[tag] = "fold input unavailable"
        elif np.array_equal(baseline, np.load(path, allow_pickle=False)):
            variants[tag] = "qualified"
        else:
            variants[tag] = "fold input differs from baseline"
    return dict(baseline=contour, variants=variants)


def run_case(args, detector, entry, seed, generated=None):
    name, folds_u, folds_v, rounding, faint = entry
    folder = args.output / name
    fold_normals = ()
    fold_curves = ()
    paper = None
    if generated is None:
        folder.mkdir()
        truth, uv = photo(folds_u, folds_v, rounding, faint, np.random.default_rng(seed), folder)
    else:
        index, config = generated
        document = documents.render(seed, "test", index, config, grid_shape=(201, 151))
        documents.write_sample(folder, document)
        truth = document.backward
        uv = np.meshgrid(np.linspace(0, 1, 151), np.linspace(0, 1, 201))
        fold_normals = document.metadata["hinges"]
        fold_curves = document.folds
        paper = document.paper
        if document.folds:
            (folder / "oracle.json").write_text(json.dumps(scanner_fold_lines(document.folds)),
                                                encoding="utf-8")
    row = {"case": name, "actual_folds": len(folds_u) + len(folds_v) + len(fold_normals),
           "proposed_folds": 0, "status": {}, "scores": {}}
    if generated is not None:
        row["sample"] = document.metadata
    reference_hw = REFERENCE_HW if generated is None else document.reference.shape[:2]
    status = row["status"]
    try:
        scan(args, folder, "baseline")
        status["baseline"] = "applied"
    except (RuntimeError, subprocess.TimeoutExpired) as err:
        status["baseline"] = str(err)
    if getattr(args, "geometry_stages", False) and status["baseline"] == "applied":
        photo_hw = document.photo.shape[:2] if generated is not None else PHOTO[::-1]
        row["geometry_stages"] = measure_geometry_stages(
            folder / "baseline", truth, uv, folds_u, folds_v, fold_normals, photo_hw, paper,
            reference_hw=reference_hw)
    if args.comparison_scanner is not None:
        comparison = SimpleNamespace(scanner=args.comparison_scanner,
                                     scanner_models=args.comparison_models)
        try:
            scan(comparison, folder, "comparison")
            status["comparison"] = "applied"
        except (RuntimeError, subprocess.TimeoutExpired) as err:
            status["comparison"] = str(err)
    if detector is None or status["baseline"] != "applied":
        row["scores"] = measure_runs(folder, status, truth, uv, folds_u, folds_v,
                                     fold_normals, paper, fold_curves, reference_hw=reference_hw)
        return save_case(folder, row)
    if folds_u or folds_v or fold_normals:
        try:
            scan(args, folder, "oracle", folder / "oracle.json")
            status["oracle"] = "applied"
        except (RuntimeError, subprocess.TimeoutExpired) as err:
            status["oracle"] = str(err)
    else:
        status["oracle"] = "no actual crease"
    if args.review_reference:
        if (folder / "oracle.json").exists():
            scan_reviewed(args, folder, "reviewed_reference", folder / "oracle.json", row)
        else:
            status["reviewed_reference"] = "no actual crease"
    model = cv2.ml.RTrees_load(str(args.crease_model))
    gray = cv2.imread(str(folder / "photo.png"), cv2.IMREAD_GRAYSCALE)
    heat = np.uint8(detector["probability"](model, detector["resize"](gray)) * 255)
    heat_path = folder / "heatmap.png"
    cv2.imwrite(str(heat_path), heat)
    found_path = folder / "detected.json"
    try:
        detector["export_lines"](SimpleNamespace(artifacts=folder / "baseline", heatmap=heat_path,
                                                  output=found_path, threshold=args.threshold))
    except ValueError as err:
        if not str(err).startswith("The detector did not find"):
            raise
        status["detected"] = "no proposal"
    if found_path.exists():
        row["proposed_folds"] = len(json.loads(found_path.read_text(encoding="utf-8")))
        scan_reviewed(args, folder, "detected", found_path, row)
    row["scores"] = measure_runs(folder, status, truth, uv, folds_u, folds_v, fold_normals, paper,
                                 fold_curves, reference_hw=reference_hw)
    photo_hw = document.photo.shape[:2] if generated is not None else PHOTO[::-1]
    row["fold_input"] = fold_input_review(folder, status, truth, photo_hw, paper)
    if generated is None and status["oracle"] == "applied":
        row["fold_placement"] = measure_fold_placement(folder / "oracle", truth, uv, folds_u, folds_v)
    return save_case(folder, row)


def scan_reviewed(args, folder, tag, lines, row):
    try:
        scan(args, folder, tag, lines)
        pipeline = json.loads((folder / tag / "pipeline.json").read_text(encoding="utf-8"))
        review = pipeline["detected_fold_review"]
        row["detected_fold_review" if tag == "detected" else "reference_fold_review"] = review
        row["status"][tag] = review["outcome"]
    except (RuntimeError, subprocess.TimeoutExpired) as err:
        row["status"][tag] = str(err)


def save_case(folder, row):
    print(json.dumps(row), flush=True)
    (folder / "result.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    return row


def paired_metrics(rows, columns, variant="comparison"):
    pairs = [row for row in rows if {"baseline", variant} <= row["scores"].keys()]
    metrics = {}
    for metric in columns:
        matched = [(row["scores"]["baseline"].get(metric), row["scores"][variant].get(metric))
                   for row in pairs]
        matched = [(a, b) for a, b in matched if a is not None and b is not None]
        if matched:
            baseline, comparison = zip(*matched)
            delta = np.subtract(comparison, baseline)
            metrics[metric] = {"pages": len(matched), "baseline": float(np.mean(baseline)),
                               "comparison": float(np.mean(comparison)), "delta": float(np.mean(delta)),
                               "delta_median": float(np.median(delta)),
                               "delta_p90": float(np.quantile(delta, .9)),
                               "delta_max": float(np.max(delta))}
    return metrics


def scan_availability(rows):
    both = sum({"baseline", "comparison"} <= row["scores"].keys() for row in rows)
    baseline = sum("baseline" in row["scores"] for row in rows)
    candidate = sum("comparison" in row["scores"] for row in rows)
    return {"both": both, "baseline_only": baseline - both, "comparison_only": candidate - both,
            "neither": len(rows) - baseline - candidate + both}


def comparison_groups(rows):
    factors = ("fold_family", "camera", "paper_format", "layout", "background")
    groups = {factor: {} for factor in (*factors, "photo_long_edge_px")}
    for row in rows:
        info = row.get("sample", {})
        for factor in factors:
            if factor in info:
                groups[factor].setdefault(info[factor], []).append(row)
        if "photo_hw" in info:
            edge = max(info["photo_hw"])
            index = sum(edge >= boundary for boundary in (600, 900, 1200))
            label = ("<600", "600-899", "900-1199", ">=1200")[index]
            groups["photo_long_edge_px"].setdefault(label, []).append(row)
    return {factor: by_value for factor, by_value in groups.items() if by_value}


def write_report(directory, rows, threshold, seed=SEED, config=None):
    columns = ("mean_px", "rms_px", "near_fold_rms_px", "fold_bend_rms_px",
               "outer_border_rms_px", "outer_background_fraction", *CHART_METRICS, "aspect_log_error")
    summary = {"seed": seed, "threshold": threshold,
               "fallback": "baseline when a fold variant was not applied",
               "aggregate": {}, "cases": rows,
               "baseline_failures": sum("baseline" not in row["scores"] for row in rows)}
    if config is not None:
        summary["generator_version"] = documents.VERSION
        summary["configuration"] = config
    scored = [row for row in rows if "baseline" in row["scores"]]
    folded = [row for row in scored if row["actual_folds"]]
    unfolded = [row for row in scored if not row["actual_folds"]]
    summary["coverage"] = {
        "folded_pages": len(folded),
        "unfolded_pages": len(unfolded),
        "folded_pages_with_proposals": sum(row["proposed_folds"] > 0 for row in folded),
        "unfolded_pages_with_proposals": sum(row["proposed_folds"] > 0 for row in unfolded),
        "detected_applied_folded": sum(row["status"].get("detected") == "applied" for row in folded),
        "detected_applied_unfolded": sum(row["status"].get("detected") == "applied" for row in unfolded),
        "oracle_applied_folded": sum(row["status"].get("oracle") == "applied" for row in folded),
    }
    variants = ["baseline"]
    variants.extend(tag for tag in ("detected", "oracle") if any(tag in row["scores"] for row in scored))
    if any("reviewed_reference" in row["scores"] for row in scored):
        variants.append("reviewed_reference")
        summary["coverage"]["reviewed_reference_applied_folded"] = sum(
            row["status"].get("reviewed_reference") == "applied" for row in folded)
    for subset, cases in (("all", scored), ("folded", folded), ("unfolded", unfolded)):
        summary["aggregate"][subset] = {
            tag: {
                metric: float(np.mean([row["scores"][tag][metric] for row in cases
                                       if row["scores"][tag].get(metric) is not None]))
                for metric in columns[1:]
                if any(row["scores"][tag].get(metric) is not None for row in cases)
            } for tag in variants
        }
    if any("fold_input" in row for row in rows):
        summary["aggregate_scope"] = "end-to-end"
        controlled = {}
        for variant in variants[1:]:
            assessments = [(row, row.get("fold_input", {}).get("variants", {}).get(variant))
                           for row in rows]
            accepted = [row for row, outcome in assessments if outcome == "qualified"]
            controlled[variant] = {
                "coverage": {outcome: sum(value == outcome for _, value in assessments)
                             for outcome in sorted({value for _, value in assessments if value})},
                "folded": paired_metrics([r for r in accepted if r["actual_folds"]], columns, variant),
                "unfolded": paired_metrics([r for r in accepted if not r["actual_folds"]], columns,
                                           variant),
            }
        summary["contour_qualified_fold_variants"] = {
            "minimum_contour_iou": MIN_CONTOUR_IOU,
            "maximum_edge_p95_fraction_of_photo_long_edge": MAX_CONTOUR_EDGE_P95_FRACTION,
            "variants": controlled,
        }
    if any("comparison" in row["status"] for row in rows):
        availability = scan_availability(rows)
        comparison = {"paired_pages": availability["both"],
                      "comparison_failures": availability["baseline_only"] + availability["neither"],
                      "scan_availability": availability,
                      "aggregate": {subset: paired_metrics(cases, columns) for subset, cases in
                                    (("all", scored), ("folded", folded), ("unfolded", unfolded))}}
        groups = comparison_groups(rows)
        if groups:
            comparison["by_factor"] = {
                factor: {value: {"scan_availability": scan_availability(group),
                                 "metrics": paired_metrics(group, columns)}
                         for value, group in by_value.items()}
                for factor, by_value in groups.items()
            }
        summary["comparison"] = comparison
    stage_rows = [row for row in scored if "geometry_stages" in row]
    if stage_rows:
        summary["geometry_stages"] = {
            subset: summarize_geometry_stages(cases)
            for subset, cases in (
                ("all", stage_rows),
                ("folded", [row for row in stage_rows if row["actual_folds"]]),
                ("unfolded", [row for row in stage_rows if not row["actual_folds"]]),
            )
        }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (directory / "loss.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "variant", "status", "epe_px", "rmse_px", "fold_rmse_px",
                         "fold_bend_rmse_px", "border_rmse_px", "outer_background_fraction",
                         *CHART_METRICS, "aspect_log_error"])
        for row in rows:
            if "baseline" not in row["scores"]:
                writer.writerow([row["case"], "baseline", row["status"]["baseline"], *[""] * len(columns)])
            for tag, score in row["scores"].items():
                writer.writerow([row["case"], tag, row["status"].get(tag, "applied"),
                                 *(score.get(metric) for metric in columns)])
            if "comparison" in row["status"] and "comparison" not in row["scores"]:
                writer.writerow([row["case"], "comparison", row["status"]["comparison"], *[""] * len(columns)])
    report = dict(summary["aggregate"])
    if "contour_qualified_fold_variants" in summary:
        report = {"end_to_end": report,
                  "contour_qualified_fold_variants": summary["contour_qualified_fold_variants"]}
    if "comparison" in summary:
        report["comparison"] = summary["comparison"]
    if "geometry_stages" in summary:
        report["geometry_stages"] = summary["geometry_stages"]
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scanner", type=Path, required=True)
    parser.add_argument("--scanner-models", type=Path, help="override the scanner's embedded models")
    parser.add_argument("--crease-model", type=Path)
    parser.add_argument("--comparison-scanner", type=Path, help="compare another standard scan on each photo")
    parser.add_argument("--comparison-models", type=Path, help="override the comparison scanner's embedded models")
    parser.add_argument("--geometry-stages", action="store_true",
                        help="record and score the baseline scanner's intermediate geometry")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--case", action="append", choices=[row[0] for row in CASES])
    parser.add_argument("--generated", type=int, help="evaluate this many pages from the generated test split")
    parser.add_argument("--review-reference", action="store_true",
                        help="also review true crease lines through the same path as detected lines")
    parser.add_argument("--synthetic-config", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    for key in ("scanner", "scanner_models", "crease_model", "comparison_scanner", "comparison_models", "output"):
        path = getattr(args, key)
        if path is not None:
            setattr(args, key, path.resolve())
    if not 0 < args.threshold <= 1 or args.jobs < 1 or args.seed < 0:
        parser.error("Expected a positive job count, threshold in (0, 1], and nonnegative seed")
    if args.generated is not None and (args.generated < 1 or args.case):
        parser.error("Use a positive --generated count without --case")
    if args.synthetic_config is not None and args.generated is None:
        parser.error("--synthetic-config requires --generated")
    if args.review_reference and args.crease_model is None:
        parser.error("--review-reference requires --crease-model")
    if args.crease_model is None and args.comparison_scanner is None and not args.geometry_stages:
        parser.error("Provide --crease-model, --comparison-scanner, or --geometry-stages")
    if args.comparison_models is not None and args.comparison_scanner is None:
        parser.error("--comparison-models requires --comparison-scanner")
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    detector = None
    if args.crease_model is not None:
        detector = runpy.run_path(str(Path(__file__).with_name("crease-detector.py")))
    config = documents.configuration(args.synthetic_config) if args.generated else None
    if config is None:
        chosen = [(row, args.seed + i, None) for i, row in enumerate(CASES)
                  if not args.case or row[0] in args.case]
    else:
        chosen = [((f"test-{i:06d}", [], [], 0, False), args.seed, (i, config))
                  for i in range(args.generated)]
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = [executor.submit(run_case, args, detector, row, seed, generated)
                   for row, seed, generated in chosen]
        rows = [job.result() for job in futures]
    write_report(args.output, rows, args.threshold, args.seed, config)
    return int(not any(row["scores"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
