"""Score connected character chains without text recognition or learned weights."""

import cv2
import numpy as np
from scipy.spatial import cKDTree


def component_chains(centers, sizes, frame_hw, *, maximum_chains=16):
    centers = np.asarray(centers, dtype=float)
    sizes = np.asarray(sizes, dtype=float)

    if centers.shape != sizes.shape or centers.ndim != 2 or centers.shape[-1] != 2:
        raise ValueError("Character centers and sizes require matching Nx2 arrays")

    if len(centers) < 6:
        return ()

    tree = cKDTree(centers)
    _, neighbors = tree.query(centers, k=min(16, len(centers)))
    candidates = []

    for axis in (0, 1):
        normal_axis = 1 - axis
        parents = np.arange(len(centers))

        def root(index):
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]

            return index

        for index, choices in enumerate(neighbors):
            scale = sizes[index, normal_axis]
            delta = centers[choices] - centers[index]
            advance = delta[:, axis]
            across = np.abs(delta[:, normal_axis])
            relative_size = sizes[choices, normal_axis] / scale
            allowed = (
                (advance > scale * 0.25)
                & (advance < scale * 6)
                & (across < scale * 0.75)
                & (relative_size > 0.55)
                & (relative_size < 1.8)
            )

            if not allowed.any():
                continue

            cost = across / scale + 0.12 * advance / scale
            cost = np.where(allowed, cost, np.inf)
            selected = int(choices[np.argmin(cost)])
            parents[root(selected)] = root(index)

        groups = {}

        for index in range(len(centers)):
            groups.setdefault(root(index), []).append(index)

        for indices in groups.values():
            if len(indices) < 6:
                continue

            indices = np.asarray(indices)
            indices = indices[np.argsort(centers[indices, axis])]
            locations = centers[indices]
            span = np.ptp(locations[:, axis])
            across = np.ptp(locations[:, normal_axis])
            scale = float(np.median(sizes[indices, normal_axis]))

            if (
                span < max(frame_hw[normal_axis] * 0.12, scale * 8)
                or across > span * 0.35
            ):
                continue

            steps = np.diff(locations[:, axis])
            regularity = np.clip(1 - np.std(steps) / max(np.mean(steps), 1), 0.05, 1)
            size_consistency = np.exp(-np.std(np.log(sizes[indices, normal_axis])))
            strength = (
                np.sqrt(len(indices)) * span / scale * regularity * size_consistency
            )
            candidates.append(
                {
                    "indices": indices,
                    "axis": normal_axis,
                    "strength": float(strength),
                    "component_count": len(indices),
                    "span_preview_px": float(span),
                }
            )

    if not candidates:
        return ()

    candidates.sort(key=lambda chain: chain["strength"], reverse=True)
    retained = candidates[:maximum_chains]
    maximum = max(chain["strength"] for chain in retained)

    for chain in retained:
        chain["score"] = chain["strength"] / maximum

    return tuple(retained)


def extract_structure_chains(photo, outline, *, analysis_edge=1280):
    corners = outline.contour_xy[outline.corner_indices].astype(np.float32)
    upper = np.linalg.norm(corners[1] - corners[0])
    lower = np.linalg.norm(corners[2] - corners[3])
    left = np.linalg.norm(corners[3] - corners[0])
    right = np.linalg.norm(corners[2] - corners[1])
    width = max(128, round((upper + lower) / 2))
    height = max(128, round((left + right) / 2))
    scale = min(1, analysis_edge / max(height, width))
    width, height = max(128, round(width * scale)), max(128, round(height * scale))
    target = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(corners, target)
    preview = cv2.warpPerspective(photo, transform, (width, height))
    mask = cv2.warpPerspective(
        outline.mask.astype(np.uint8), transform, (width, height)
    )
    mask = cv2.erode(mask, np.ones((9, 9), dtype=np.uint8))
    gray = cv2.cvtColor(
        np.rint(np.clip(preview, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY
    )
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )
    binary[mask == 0] = 0
    _, _, statistics, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    sizes = statistics[1:, 2:4]
    area = statistics[1:, 4]
    centers = centroids[1:]
    valid = (
        (area >= 5)
        & (area <= height * width * 0.0015)
        & (sizes[:, 0] >= 2)
        & (sizes[:, 1] >= 3)
        & (sizes[:, 0] <= width * 0.08)
        & (sizes[:, 1] <= height * 0.08)
        & (sizes[:, 0] / np.maximum(sizes[:, 1], 1) >= 0.12)
        & (sizes[:, 0] / np.maximum(sizes[:, 1], 1) <= 6)
        & (area / np.maximum(sizes.prod(axis=1), 1) >= 0.08)
    )
    centers, sizes = centers[valid], sizes[valid]
    selected = component_chains(centers, sizes, (height, width))
    inverse = np.linalg.inv(transform)
    chains = []

    for chain in selected:
        indices = chain["indices"]

        if len(indices) > 48:
            indices = indices[np.linspace(0, len(indices) - 1, 48).round().astype(int)]

        source = cv2.perspectiveTransform(
            centers[indices][None].astype(np.float64), inverse
        )[0]
        chains.append(
            {
                **{name: value for name, value in chain.items() if name != "indices"},
                "xy": source,
            }
        )

    diagnostics = {
        "preview_hw": [height, width],
        "candidate_character_components": len(centers),
        "selected_chains": len(chains),
        "selected_source_points": sum(len(chain["xy"]) for chain in chains),
        "scoring": "component count, span, spacing regularity and size consistency",
        "straightness_used_to_score_image_traces": False,
        "uses_learned_weights": False,
    }
    return tuple(chains), diagnostics
