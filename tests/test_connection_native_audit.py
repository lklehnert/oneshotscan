import numpy as np

from oneshotscan.evaluation.connection_native_audit import VARIANTS, compare_predictions
from oneshotscan.evaluation.photo_geometry import unit_lattice
from oneshotscan.geometry.mapping_connection import connection_targets, gauge_indices


def affine_reference():
    return (0.1 + 0.8 * unit_lattice((17, 13))) * np.array([639, 479])


def test_component_replacements_separate_translation_and_shape_errors():
    reference = affine_reference()
    normalized = reference / [639, 479]
    coefficients = connection_targets(normalized)
    anchors = normalized.reshape(-1, 2)[gauge_indices(normalized.shape[:2])]
    shifted = anchors + np.array([1 / 639, 0])
    measured, errors = compare_predictions(coefficients, shifted, reference, (480, 640))

    for name in VARIANTS[:2]:
        np.testing.assert_allclose(errors[name]["source_px"], 1, atol=1e-6)

    for name in VARIANTS[2:]:
        assert measured[name]["source_px"]["maximum"] < 1e-6

    np.testing.assert_allclose(measured["predicted_anchor_source_px"]["median"], 1)


def test_invalid_prediction_keeps_every_site_and_annotation_baseline():
    reference = affine_reference()
    normalized = reference / [639, 479]
    coefficients = connection_targets(normalized)
    anchors = normalized.reshape(-1, 2)[gauge_indices(normalized.shape[:2])]
    coefficients[:] = np.nan
    measured, errors = compare_predictions(coefficients, anchors, reference, (480, 640))

    for name in (VARIANTS[0], VARIANTS[2]):
        assert measured[name]["failure"] is not None
        assert measured[name]["supported_fraction"] == 0
        assert len(errors[name]["source_px"]) == 177 * 121
        np.testing.assert_array_equal(errors[name]["source_px"], 800)

    for name in (VARIANTS[1], VARIANTS[3]):
        assert measured[name]["source_px"]["maximum"] < 1e-6


def test_native_audit_uses_xy_and_ignores_composition_metadata(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace

    import torch

    import oneshotscan.evaluation.connection_native_audit as implementation

    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}\n")
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"synthetic lifecycle fixture")
    output = tmp_path / "audit"
    reference = (0.1 + 0.8 * unit_lattice((5, 5))) * 63
    entries = [{"id": f"capture-{index:03}"} for index in range(126)]

    class FixtureModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                mode="connection", input_edge=128, coefficient_scale=4.0
            )

        def forward(self, image):
            geometry = image.new_zeros((1, 5, 5, 3, 2))
            anchors = image.new_tensor([[[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]]])
            aspect = image.new_zeros(1)
            return geometry, anchors, aspect

        def describe(self):
            return {"scope": "synthetic test fixture"}

    monkeypatch.setattr(
        implementation,
        "MANIFEST_SHA256",
        hashlib.sha256(manifest.read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(
        implementation, "load_connection_rgb", lambda path: FixtureModel()
    )
    monkeypatch.setattr(
        implementation, "RGBPages", lambda *args: SimpleNamespace(entries=entries)
    )
    monkeypatch.setattr(
        implementation,
        "native_validation_composition",
        lambda *args, **kwargs: (
            np.full((64, 64, 3), 0.5, dtype=np.float32),
            np.ones((64, 64)),
            reference,
            {"scope": "composition metadata; never an XYZ field"},
        ),
    )
    result = implementation.audit(manifest, tmp_path, checkpoint, output)

    assert result["captures"] == 126
    assert result["qualifies_scanner_accuracy"] is False
    assert (output / "report.json").is_file()

    for arm in result["summary"].values():
        assert arm["source_px"]["maximum"] < 1e-4
