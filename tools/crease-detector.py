#!/usr/bin/env python3
"""Train and evaluate an experimental crease heatmap from document images."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import synthetic_documents as documents


LONG_EDGE = 384
TOLERANCE = 3
SEED = 24017
FOLD_HALF_WIDTH = 1


def training_example(document):
    gray = cv2.cvtColor(document.photo, cv2.COLOR_BGR2GRAY)
    image = resize(gray)
    h, w = image.shape
    scale = np.array([w / gray.shape[1], h / gray.shape[0]])
    paper = cv2.resize(document.paper, (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
    valid = cv2.erode(paper, np.ones((5, 5), np.uint8)).astype(bool)
    label = np.zeros_like(paper)
    for fold in document.folds:
        points = np.rint((np.asarray(fold["xy"]) + .5) * scale - .5).astype(np.int32)
        cv2.polylines(label, [points], False, 1, 2 * FOLD_HALF_WIDTH + 1)
    return image, label.astype(bool) & valid, valid


def resize(image):
    h, w = image.shape
    scale = LONG_EDGE / max(h, w)
    return cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def features(image):
    """Multiscale contrast, deviation from flat paper, and edge coherence."""
    gray = image.astype(np.float32) / 255.0
    fields = [gray]
    for sigma in (0.9, 2.0, 4.5, 9.0, 16.0):
        smooth = cv2.GaussianBlur(gray, (0, 0), sigma)
        dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0) * (sigma / 8)
        dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1) * (sigma / 8)
        gauss = lambda value: cv2.GaussianBlur(value, (0, 0), max(1.7, sigma * 2.2))
        xx, yy, xy = gauss(dx * dx), gauss(dy * dy), gauss(dx * dy)
        coherence = np.hypot(xx - yy, 2 * xy) / (xx + yy + 1e-7)
        laplacian = cv2.Laplacian(smooth, cv2.CV_32F) * sigma**2
        fields.extend((smooth, gray - smooth, np.hypot(dx, dy), laplacian, coherence))
    fields.extend(line_features(gray))
    return np.stack(fields, axis=-1)


def line_features(gray):
    # Compare both sides along the length of a line. Closing suppresses
    # small ink marks in the paper signal, while the ridge uses the raw image.
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    y, x = np.indices((41, 41), dtype=np.float32) - 20
    best_step = np.zeros_like(gray)
    best_ratio = np.zeros_like(gray)
    best_ridge = np.zeros_like(gray)
    for angle in np.linspace(0, np.pi, 12, endpoint=False):
        tangent = np.cos(angle) * x + np.sin(angle) * y
        normal = -np.sin(angle) * x + np.cos(angle) * y

        def tap(offset, width):
            weight = np.exp(-0.5 * ((tangent / 10.0)**2 + ((normal - offset) / width)**2))
            return weight / weight.sum()

        def response(image, weights):
            return cv2.filter2D(image, -1, weights)

        near = response(paper, tap(3.0, 1.5) - tap(-3.0, 1.5))
        far = response(paper, tap(9.0, 2.4) - tap(-9.0, 2.4))
        step = np.where(near * far > 0, np.minimum(abs(near), abs(far)), 0)
        ratio = np.where(step > best_step, abs(near) / (abs(far) + 0.003), best_ratio)
        best_step = np.maximum(best_step, step)
        best_ratio = ratio
        ridge = response(gray, tap(0, 1.2) - 0.5 * (tap(4.0, 1.6) + tap(-4.0, 1.6)))
        best_ridge = np.maximum(best_ridge, abs(ridge))
    return best_step, best_ratio, best_ridge


def training_pixels(image, label, valid, rng):
    vectors = features(image)
    positives = np.flatnonzero(label & valid)
    negatives = np.flatnonzero(~label & valid)
    if not len(negatives):
        raise ValueError("No valid negative pixels")
    hard = negatives[np.argsort(vectors.reshape(-1, vectors.shape[-1])[negatives, 3])[-2500:]]
    select = lambda pool, n: rng.choice(pool, min(n, len(pool)), replace=False)
    indices = np.concatenate((select(positives, 420), select(hard, 260), select(negatives, 280)))
    return vectors.reshape(-1, vectors.shape[-1])[indices], label.ravel()[indices].astype(np.int32)


def probability(model, image):
    fm = features(image)
    votes = model.getVotes(fm.reshape(-1, fm.shape[-1]), 0)
    classes, counts = votes[0], votes[1:]
    crease = np.flatnonzero(classes == 1)
    if len(crease) != 1:
        raise ValueError("Model did not learn both crease and background")
    return (counts[:, crease[0]] / counts.sum(1)).reshape(image.shape)


def score(predictions, threshold):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * TOLERANCE + 1,) * 2)
    hit_p = pos_p = hit_r = pos_r = negative_pages = false_page = 0
    for prob, label, valid in predictions:
        predicted = (prob >= threshold) & valid
        if not label.any():
            negative_pages += 1
            false_page += int(predicted.sum() > 0.005 * valid.sum())
        pos_p += predicted.sum()
        pos_r += label.sum()
        hit_p += (predicted & cv2.dilate(label.astype(np.uint8), kernel).astype(bool)).sum()
        hit_r += (label & cv2.dilate(predicted.astype(np.uint8), kernel).astype(bool)).sum()
    precision, recall = hit_p / max(1, pos_p), hit_r / max(1, pos_r)
    return dict(precision=float(precision), recall=float(recall),
                f1=float(2 * precision * recall / max(1e-12, precision + recall)),
                negative_pages=negative_pages, negative_pages_with_over_half_percent_marked=false_page)


def train(args):
    seed = args.seed
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed % (2**31 - 1))
    config = documents.configuration(args.synthetic_config)

    def samples(split, count):
        for index in range(count):
            yield training_example(documents.render(seed, split, index, config))

    subsets = [training_pixels(*sample, rng) for sample in samples("train", args.samples)]
    x, y = map(np.concatenate, zip(*subsets))
    if len(np.unique(y)) != 2:
        raise ValueError("Training requires both crease and background labels")
    model = cv2.ml.RTrees_create()
    model.setMaxDepth(10)
    model.setMinSampleCount(12)
    model.setActiveVarCount(7)
    model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 48, 0))
    model.train(x, cv2.ml.ROW_SAMPLE, y)
    evaluate = lambda split, n: [(probability(model, image), label, valid)
                                  for image, label, valid in samples(split, n)]
    validation = evaluate("validation", args.held_out)
    threshold = max((i / 100 for i in range(15, 99, 2)),
                    key=lambda level: (score(validation, level)["f1"], level))
    test = evaluate("test", args.held_out)
    report = {
        "source": "synthetic_documents",
        "generator_version": documents.VERSION,
        "configuration": config,
        "seed": seed,
        "training_images": args.samples,
        "images_per_held_out_split": args.held_out,
        "tolerance_pixels_at_long_edge_384": TOLERANCE,
        "threshold_from_validation": threshold,
        "validation": score(validation, threshold),
        "test": score(test, threshold),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    model.save(str(args.output / "crease.xml"))
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def predict(args):
    image = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read {args.image}")
    model = cv2.ml.RTrees_load(str(args.model))
    heatmap = np.uint8(probability(model, resize(image)) * 255)
    if not cv2.imwrite(str(args.output), heatmap):
        raise OSError(f"Cannot save {args.output}")


def ridge_path(heat, bands, center):
    width, count = bands.shape
    columns = np.arange(width)
    response = heat[bands, columns[:, None]] - 0.007 * abs(bands - center[:, None])
    previous = np.zeros(count)
    parents = np.zeros((width, count), dtype=np.intp)
    states = np.arange(count)
    steps = np.arange(-2, 3)[:, None]
    neighbors = (states + steps).clip(0, count - 1)
    for column in columns:
        candidates = previous[neighbors] - 0.065 * (states - neighbors)**2
        parents[column] = neighbors[candidates.argmax(axis=0), states]
        previous = candidates.max(axis=0) + response[column]
    path = np.zeros(width, dtype=np.intp)
    at = np.argmax(previous)
    for column in range(width - 1, -1, -1):
        path[column] = bands[column, at]
        at = parents[column, at]
    return path


def inclined_seeds(heat, threshold, span, lo, hi):
    h, w = heat.shape
    columns = np.arange(w) - (w - 1) / 2
    widened = cv2.dilate(heat, np.ones((7, 1), np.uint8))
    seeds = []
    # Even a shallow ridge may drift outside the fixed horizontal band.
    for slope in np.r_[np.arange(-0.55, -0.044, 0.025), np.arange(0.05, 0.56, 0.025)]:
        track = np.arange(lo, hi)[:, None] + np.rint(slope * columns).astype(np.intp)
        inner = (track.min(axis=1) >= lo) & (track.max(axis=1) < hi)
        support = widened[track.clip(0, h - 1), np.arange(w)][:, span] >= threshold
        total = support.mean(axis=1)
        quarters = np.asarray([block.mean(axis=1) for block in np.array_split(support, 4, axis=1)])
        for i in np.flatnonzero(inner & (total >= 0.55) & (quarters.min(axis=0) >= 0.23)):
            seeds.append((total[i], track[i]))
    return sorted(seeds, key=lambda candidate: -candidate[0])


def corroborated_at_edges(preview, field, track):
    """Look for a narrow lighting change or a paper-edge kink at both ends."""
    h, w = preview.shape
    along = np.linspace(0, 1, len(track))
    across = track / (field.shape[0] - 1)
    offsets = np.array([-.036, -.024, -.013, 0, .013, .024, .036])[:, None]
    votes, turns = [], []
    for side in range(2):
        x = np.linspace(.02, .12, 12) + .86 * side
        y = np.interp(x, along, across)[None, :] + offsets
        levels = cv2.remap(preview, np.float32(np.broadcast_to(x * (w - 1), y.shape)),
                           np.float32(y * (h - 1)), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        above, near_above, left, center, right, near_below, below = levels
        near = right - left
        far = .5 * (below + near_below - above - near_above)
        step = np.where(near * far > 0, np.minimum(abs(near), abs(far)) - .42 * abs(far - near), 0)
        ridge = np.maximum(center - np.maximum(left, right), np.minimum(left, right) - center)
        votes.append(np.count_nonzero(np.maximum(step, ridge) > .019))
        edge = field[:, 0 if side == 0 else -1]
        t = across[0 if side == 0 else -1] + np.array([-.038, -.012, .012, .038])
        edge_parameter = np.linspace(0, 1, len(edge))
        p = np.column_stack([np.interp(t, edge_parameter, coordinate) for coordinate in edge.T])
        # The two direction vectors use the source-image coordinates of
        # the boundary before and after the crease.
        a = p[1] - p[0]
        b = p[3] - p[2]
        length = np.hypot(*a) * np.hypot(*b)
        turns.append((a[0] * b[1] - a[1] * b[0]) / max(length, 1e-6))
    both_turn = turns[0] * turns[1] < 0 and min(map(abs, turns)) >= .15
    return min(votes) >= 5 or both_turn or any(
        votes[i] >= 4 and abs(turns[1 - i]) >= .15 for i in range(2))


def trace_direction(heat, field, threshold, preview=None):
    """Track long, corroborated ridges across one axis of the page chart."""
    h, w = heat.shape
    columns = np.arange(w)
    span = slice(w // 20, w - w // 20)
    distance = max(3, h // 24)
    lo, hi = h // 13, h - h // 13
    accepted = []

    def accept(bands, center, minimum, quarter):
        path = ridge_path(heat, bands, center)
        support = heat[path, columns][span] >= threshold
        if support.mean() < minimum or min(chunk.mean() for chunk in np.array_split(support, 4)) < quarter:
            return
        if any(np.any(path <= other) and np.any(path >= other) for other in accepted):
            return
        if preview is not None and not corroborated_at_edges(preview, field, path):
            return
        accepted.append(path)

    # A tilted ridge can lose most of its support when projected onto rows.
    # Require evidence on all four parts of the line before tracking it.
    for _, center in inclined_seeds(heat, threshold, span, lo, hi):
        if len(accepted) >= 6:
            break
        if any(np.min(abs(path - center)) < distance for path in accepted):
            continue
        band = (center[:, None] + np.arange(-5, 6)).clip(lo, hi - 1)
        accept(band, center, 0.42, 0.20)

    widened = cv2.dilate(heat, np.ones((9, 1), np.uint8))
    proposals = (widened[:, span] >= threshold).mean(axis=1)
    for seed in sorted(range(lo, hi), key=lambda row: -proposals[row]):
        if proposals[seed] < 0.30 or len(accepted) >= 6:
            break
        if any(np.min(abs(path - seed)) < distance for path in accepted):
            continue
        band = np.arange(max(lo, seed - distance), min(hi, seed + distance + 1))
        accept(np.broadcast_to(band, (w, len(band))), np.full(w, seed), 0.36, 0.16)

    for path in accepted:
        smoothed = cv2.GaussianBlur(path.astype(np.float32)[None, :], (0, 0), 2.4)[0]
        sampled = cv2.remap(field, columns.astype(np.float32)[None, :], smoothed[None, :],
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        yield cv2.approxPolyDP(sampled.reshape(-1, 1, 2), 2.2, False).reshape(-1, 2).tolist()


def export_lines(args):
    receipt = json.loads((args.artifacts / "pipeline.json").read_text(encoding="utf-8"))
    source_h, source_w = receipt["source_hw"]
    heatmap = cv2.imread(str(args.heatmap), cv2.IMREAD_GRAYSCALE)
    if heatmap is None or min(heatmap.shape) < 2:
        raise ValueError(f"Cannot read a usable heatmap from {args.heatmap}")
    h, w = heatmap.shape
    if abs(w - h * source_w / source_h) > 2:
        raise ValueError("The heatmap aspect ratio does not match the scan input")
    grid = np.load(args.artifacts / "backward-map.npy", allow_pickle=False)
    if list(grid.shape) != [*receipt["grid_hw"], 2] or not np.isfinite(grid).all():
        raise ValueError("Invalid source grid")
    cols, rows = np.meshgrid(np.linspace(0, grid.shape[1] - 1, 193, dtype=np.float32),
                             np.linspace(0, grid.shape[0] - 1, 193, dtype=np.float32))
    field = cv2.remap(grid.astype(np.float32), cols, rows, cv2.INTER_LINEAR)
    heat = cv2.remap(heatmap.astype(np.float32) / 255,
                     field[:, :, 0] * ((w - 1) / (source_w - 1)),
                     field[:, :, 1] * ((h - 1) / (source_h - 1)), cv2.INTER_LINEAR)
    raw_scan = args.artifacts / "scan.png"
    preview = cv2.imread(str(raw_scan), cv2.IMREAD_GRAYSCALE) if raw_scan.is_file() else None
    if preview is not None:
        preview = preview.astype(np.float32) / 255
    lines = list(trace_direction(heat, field, args.threshold, preview))
    lines.extend(trace_direction(heat.T, field.transpose(1, 0, 2), args.threshold,
                                 None if preview is None else preview.T))
    if not lines:
        raise ValueError("The detector did not find a sufficiently supported edge-to-edge crease")
    args.output.write_text(json.dumps(lines, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(lines)} candidate fold line(s) for review")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--synthetic-config", type=Path, help="JSON overrides for document generation")
    fit.add_argument("--seed", type=int, default=SEED)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--samples", type=int, default=64)
    fit.add_argument("--held-out", type=int, default=12)
    infer = sub.add_parser("predict")
    infer.add_argument("--image", type=Path, required=True)
    infer.add_argument("--model", type=Path, required=True)
    infer.add_argument("--output", type=Path, required=True)
    trace = sub.add_parser("trace")
    trace.add_argument("--heatmap", type=Path, required=True)
    trace.add_argument("--artifacts", type=Path, required=True,
                       help="scanner diagnostics from the same input image")
    trace.add_argument("--threshold", type=float, default=0.85)
    trace.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.command == "train":
        if args.samples < 2 or args.held_out < 2 or args.seed < 0:
            parser.error("Use at least two images per split and a nonnegative seed")
        train(args)
    elif args.command == "predict":
        predict(args)
    else:
        if not 0.0 < args.threshold <= 1.0:
            parser.error("Use a threshold in (0, 1]")
        export_lines(args)


if __name__ == "__main__":
    main()
