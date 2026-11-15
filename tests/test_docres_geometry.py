import cv2
import numpy as np
import pytest

from oneshotscan.geometry.docres import (
    base_coordinates,
    smooth_coordinates,
    verified_state,
)
from oneshotscan.geometry.equivariant_grid import uv_lattice
from oneshotscan.geometry.framed_grid import (
    FramedGridPredictor,
    mask_box,
    conservative_box,
    localization_iou,
)
from oneshotscan.pipeline.raw_scan import (
    RawScanner,
    sample_grid,
    render_raw,
    save_raw_scan,
)


def test_docres_cell_center_grid_matches_opencv_resize_not_endpoint_resize():
    rng = np.random.default_rng(15)
    grid = rng.uniform(0, 75, (9, 7, 2)).astype(np.float32)
    uv = uv_lattice((103, 87))
    predicted = sample_grid(grid, uv, alignment="opencv", output_hw=(103, 87))
    assert np.allclose(predicted, cv2.resize(grid, (87, 103)), atol=1e-5)
    with pytest.raises(ValueError):
        sample_grid(grid, uv, alignment="ambiguous")


def test_docres_base_coordinates_and_blurs_are_geometry_only():
    base = base_coordinates()
    assert base.shape == (256, 256, 2)
    assert np.array_equal(base[0, 0], [0, 0])
    assert np.array_equal(base[-1, -1], [255 / 256, 255 / 256])
    result = base.copy()
    for _ in range(15):
        result = cv2.blur(result, (3, 3), borderType=cv2.BORDER_REPLICATE)
    assert np.array_equal(result, smooth_coordinates(base))


def test_wrong_hash_is_rejected_before_torch_deserialization(tmp_path):
    path = tmp_path / "fake.pkl"
    path.write_bytes(b"not a serialized model")
    with pytest.raises(ValueError, match="hash differs"):
        verified_state(path, "0" * 64)


def test_mask_extent_context_and_empty_fallback():
    mask = np.zeros((300, 200), bool)
    assert mask_box(mask)[0] == (0, 0, 200, 300)
    mask[40:260, 50:150] = True
    assert mask_box(mask)[0] == (39, 29, 161, 271)


def test_framing_and_consensus_do_not_resample_output_texture():
    class Grid:
        checkpoint_sha256 = "fixture"

        def predict_frame(self, photo):
            h, w = photo.shape[:2]
            return {"xy": uv_lattice((9, 7)) * [w - 1, h - 1]}

    class Mask:
        checkpoint_sha256 = "fixture-mask"

        def predict(self, photo):
            result = np.zeros(photo.shape[:2], np.uint8)
            result[40:260, 50:150] = 255
            return result

    photo = np.random.default_rng(23).random((300, 200, 3), dtype=np.float32)
    before = photo.copy()
    prediction = FramedGridPredictor(Grid(), foreground=Mask()).predict_frame(photo)
    assert np.array_equal(photo, before)
    assert np.allclose(prediction["xy"][0, 0], [39, 29])
    assert np.allclose(prediction["xy"][-1, -1], [160, 270])
    assert prediction["geometry_diagnostics"]["views"] == 4


def test_localization_agreement_and_fixed_axis_policy():
    mask = np.zeros((300, 200), bool)
    mask[40:260, 50:150] = True
    xy = uv_lattice((9, 7)) * [99, 219] + [50, 40]
    assert localization_iou(xy, mask) == pytest.approx(1)
    assert localization_iou(xy + [200, 0], mask) == 0
    assert localization_iou(xy, np.zeros_like(mask)) == 0
    assert conservative_box((10, 10, 190, 290), mask.shape) == ((0, 0, 200, 300), False)
    assert conservative_box((50, 40, 150, 260), mask.shape)[1]


def test_agreement_gate_reuses_anchor_and_does_not_crop_matching_prediction(
    monkeypatch,
):
    import oneshotscan.geometry.framed_grid as module
    from types import SimpleNamespace

    mask = np.zeros((300, 200), bool)
    mask[40:260, 50:150] = True
    xy = uv_lattice((9, 7)) * [99, 219] + [50, 40]
    calls = []

    def views(predictor, photo, *, quarter_turns, anchor):
        calls.append((photo.shape[:2], anchor))
        return {"r0": anchor}, {}

    monkeypatch.setattr(module, "transformed_predictions", views)
    predictor = SimpleNamespace(
        checkpoint_sha256="fixture", predict_frame=lambda photo: {"xy": xy}
    )
    foreground = SimpleNamespace(predict=lambda photo: mask)
    result = FramedGridPredictor(
        predictor, foreground=foreground, localization_gate=True
    ).predict_frame(np.zeros((300, 200, 3)))
    assert calls[0][0] == (300, 200)
    assert calls[0][1] is xy
    assert np.array_equal(result["xy"], xy)
    assert result["geometry_diagnostics"]["predicted_localization_bbox_iou"] == 1


def test_invalid_consensus_falls_back_to_valid_anchor_only_when_enabled(monkeypatch):
    import oneshotscan.geometry.framed_grid as module
    from types import SimpleNamespace

    xy = uv_lattice((9, 7)) * [199, 299]
    predictor = SimpleNamespace(checkpoint_sha256="fixture")
    monkeypatch.setattr(
        module, "transformed_predictions", lambda *a, **k: ({"r0": xy}, {})
    )

    def folded(*a, **k):
        raise ValueError("folded fixture consensus")

    monkeypatch.setattr(module, "consensus", folded)
    photo = np.zeros((300, 200, 3))
    with pytest.raises(ValueError, match="folded"):
        FramedGridPredictor(predictor).predict_frame(photo)
    result = FramedGridPredictor(predictor, safe_fallback=True).predict_frame(photo)
    assert np.array_equal(result["xy"], xy)
    assert "single-view anchor" in result["geometry_diagnostics"]["fallback"]


def test_persisted_opencv_map_replays_the_original_rgb_and_mask(tmp_path):
    from types import SimpleNamespace
    from PIL import Image

    photo = np.random.default_rng(62).random((97, 83, 3), dtype=np.float32)
    xy = uv_lattice((9, 7)) * [82, 96]
    scanner = object.__new__(RawScanner)
    scanner.predictor = SimpleNamespace(
        checkpoint_sha256="fixture",
        predict_frame=lambda photo: {"xy": xy, "grid_alignment": "opencv"},
    )
    result = scanner.scan(photo, long_edge=101)
    save_raw_scan(tmp_path / "scan", result)
    with np.load(tmp_path / "scan/backward-map.npz", allow_pickle=False) as saved:
        replay, valid = render_raw(
            photo,
            saved["xy"],
            tuple(saved["output_hw"]),
            alignment=str(saved["grid_alignment"]),
        )
    assert np.array_equal(
        valid, np.asarray(Image.open(tmp_path / "scan/valid.png")) > 0
    )
    assert np.array_equal(
        np.rint(replay * 255).astype(np.uint8),
        np.asarray(Image.open(tmp_path / "scan/scan.png")),
    )
