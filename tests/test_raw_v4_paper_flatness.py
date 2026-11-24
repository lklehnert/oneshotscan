import numpy as np

from scripts.evaluate_raw_v4_paper_flatness import paper_metrics, projected_white


def test_blank_region_uses_heldout_geometry_and_erodes_ink():
    h, w = 150, 190
    xy = np.float32([[[0, 0], [w - 1, 0]], [[0, h - 1], [w - 1, h - 1]]])
    reference = np.ones((h, w, 3), np.float32)
    reference[63:89, 84:109] = 0.35
    u, v = np.meshgrid(np.linspace(10, w - 11, 8), np.linspace(10, h - 11, 7))
    points = np.stack((u, v), axis=-1).reshape(-1, 2)
    indices = np.random.default_rng(13).permutation(len(points))
    correspondence = {
        "source_xy": points,
        "reference_xy": points.copy(),
        "calibration_indices": indices[::2],
        "evaluation_indices": indices[1::2],
    }

    region, diagnostics = projected_white(reference, xy, correspondence, (h, w))
    assert diagnostics["alignment_p90_diagonal"] < 1e-5
    assert region[30, 40] and not region[63, 95] and not region[61, 95]
    assert not region[0].any()

    correspondence["reference_xy"][indices[1::2], 1] += 18
    region, diagnostics = projected_white(reference, xy, correspondence, (h, w))
    assert region is None and diagnostics["reason"] == "large_heldout_alignment_error"


def test_paper_flatness_does_not_hide_saturation():
    raw = np.full((26, 30, 3), 0.83, dtype=np.float32)
    raw[:, :12] *= 0.55
    support = np.ones(raw.shape[:2], dtype=bool)
    score = paper_metrics(raw, np.ones_like(raw), support)

    assert score["paper_log_p90_minus_p10"] == 0
    assert score["paper_new_saturation"] == 1
