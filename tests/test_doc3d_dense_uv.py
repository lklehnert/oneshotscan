"""Check native dense Doc3D labels against their declared BM convention."""

import numpy as np
import pytest

from oneshotscan.data.doc3d_data import native_uv_labels


def test_native_uv_agreement_preserves_both_material_axes(monkeypatch):
    row, column = np.meshgrid(np.arange(448), np.arange(448), indexing="ij")
    material = np.stack(((column + 1) / 448, (row + 1) / 448), -1)
    raw = np.stack((np.ones_like(row), 1 - material[..., 1], material[..., 0]), -1)
    backward = np.stack((column, row), -1).astype(float)
    monkeypatch.setattr("oneshotscan.data.doc3d_data.cv2.imread", lambda *args: raw)
    actual, support, receipt = native_uv_labels(
        "native.exr", backward, "one-step-to-one", (448, 448)
    )
    np.testing.assert_allclose(actual, material, atol=3e-8)
    assert support.all()
    assert receipt["paper_uv_p95"] < 1e-7

    with pytest.raises(ValueError, match="disagrees"):
        native_uv_labels("native.exr", backward + 5, "one-step-to-one", (448, 448))


def test_native_uv_rejects_mismatched_frame_or_channels(monkeypatch):
    monkeypatch.setattr(
        "oneshotscan.data.doc3d_data.cv2.imread",
        lambda *args: np.zeros((448, 448, 2)),
    )

    with pytest.raises(ValueError, match="EXR channels"):
        native_uv_labels(
            "native.exr", np.zeros((448, 448, 2)), "one-step-to-one", (448, 448)
        )
