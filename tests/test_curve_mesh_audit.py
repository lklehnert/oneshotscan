from types import SimpleNamespace

import numpy as np
import pytest
import torch

import oneshotscan.evaluation.curve_mesh_audit as audit
from oneshotscan.geometry.straightening import StraightTrace, unit_lattice


def identity_field(height=13, width=9):
    field = torch.zeros(1, 5, height, width)
    field[0, :2] = torch.from_numpy(unit_lattice(height, width)).permute(2, 0, 1)
    return field


class PredictedModel:
    config = SimpleNamespace(
        fitting_size=9,
        maximum_displacement=0.12,
        grid_rows=13,
        grid_cols=9,
        trace_size=64,
        minimum_confidence=0.35,
        maximum_traces=8,
    )

    def __init__(self):
        self.calls = []

    def predict_structure(self, image, mask):
        self.calls.append((image, mask))
        direction = torch.zeros(1, 2, 13, 9)
        direction[:, 0] = 1
        confidence = torch.full((1, 1, 13, 9), 0.8)
        condition = torch.zeros(1, 13, 64, 64)
        condition[:, 3] = 1
        return direction, confidence, condition, identity_field()


def test_composition_preserves_inverse_locations_without_an_extra_smooth_fit():
    base = identity_field()
    base[:, 2] = 0.3
    locations = unit_lattice(17, 11)
    locations[1:-1, 1:-1, 1] += 0.03
    field = audit.compose_field(base, locations, (17, 11))
    np.testing.assert_allclose(
        field[0, :2].permute(1, 2, 0).numpy(), locations, atol=1e-7
    )
    np.testing.assert_allclose(field[:, 2], 0.3, atol=1e-7)


def test_predicted_tracing_uses_foreground_support_and_pixel_frame():
    model = PredictedModel()
    image = torch.zeros(1, 3, 64, 64)
    mask = torch.ones(1, 1, 64, 64)
    direction, confidence, condition, _ = model.predict_structure(image, mask)
    angle = np.arctan2(0.4 * (model.config.grid_rows - 1), model.config.grid_cols - 1)
    direction[:, 0] = np.cos(2 * angle)
    direction[:, 1] = np.sin(2 * angle)
    traces = audit.predicted_traces(model, direction, confidence, condition)
    assert traces

    for trace in traces:
        delta = trace.points[-1] - trace.points[0]
        np.testing.assert_allclose(delta[1] / delta[0], 0.4, atol=1e-6)

    condition[:, 3] = 0
    assert audit.predicted_traces(model, direction, confidence, condition) == []


def test_matched_fitters_receive_the_identical_complete_curves(monkeypatch):
    model = PredictedModel()
    horizontal = np.linspace(0.1, 0.9, 21)
    traces = [StraightTrace(np.column_stack((horizontal, 0.3 + horizontal * 0.2)))]
    received = []

    def old_fit(observations, config):
        received.append(observations)
        return unit_lattice(*config.grid_hw), {"solver_converged": True}

    class IdentityWarp:
        def inverse_grid(self, output_hw):
            return unit_lattice(*output_hw)

    def mesh_fit(observations, config):
        received.append(observations)
        return IdentityWarp(), {"solver_converged": True}

    monkeypatch.setattr(audit, "predicted_traces", lambda *args: traces)
    monkeypatch.setattr(audit, "fit_straight_traces", old_fit)
    monkeypatch.setattr(audit, "fit_curve_mesh", mesh_fit)
    image = torch.zeros(1, 3, 64, 64)
    mask = torch.ones(1, 1, 64, 64)
    fields, details, observations = audit.matched_fields(model, image, mask, (17, 11))
    assert observations is traces
    assert all(item is traces for item in received)
    assert len(received) == 3
    assert len(model.calls) == 1
    assert model.calls[0][0] is image
    assert model.calls[0][1] is mask
    assert tuple(fields) == audit.METHODS
    assert all(item["status"] == "ok" for item in details.values())

    for field in fields.values():
        np.testing.assert_allclose(
            field[0, :2].permute(1, 2, 0), unit_lattice(17, 11), atol=1e-7
        )


def test_failed_fits_are_visible_and_do_not_fall_back_silently(monkeypatch):
    def failure(*args):
        raise RuntimeError("deliberate failed solve")

    monkeypatch.setattr(audit, "predicted_traces", lambda *args: [])
    monkeypatch.setattr(audit, "fit_straight_traces", failure)
    monkeypatch.setattr(audit, "fit_curve_mesh", failure)
    fields, details, _ = audit.matched_fields(
        PredictedModel(), torch.zeros(1, 3, 64, 64), torch.ones(1, 1, 64, 64)
    )
    assert tuple(fields) == ("learned_coarse",)
    assert all(details[method]["status"] == "rejected" for method in audit.METHODS[1:])
    assert all(
        "deliberate" in details[method]["reason"] for method in audit.METHODS[1:]
    )


def test_nonconverged_fit_is_rejected(monkeypatch):
    monkeypatch.setattr(audit, "predicted_traces", lambda *args: [])
    monkeypatch.setattr(
        audit,
        "fit_straight_traces",
        lambda traces, config: (
            unit_lattice(*config.grid_hw),
            {"solver_converged": False},
        ),
    )
    fields, details, _ = audit.matched_fields(
        PredictedModel(), torch.zeros(1, 3, 64, 64), torch.ones(1, 1, 64, 64), (13, 9)
    )
    assert "smooth_fixed" not in fields
    assert details["smooth_fixed"]["status"] == "rejected"
    assert "converge" in details["smooth_fixed"]["reason"]


def test_native_render_uses_the_full_affine_crop_transform():
    image = np.zeros((31, 41, 3), dtype=np.float32)
    image[..., 0] = np.arange(41)[None] / 40
    image[..., 1] = np.arange(31)[:, None] / 30
    transform = torch.tensor([[[20.0, 0, 10.0], [0, 10.0, 5.0], [0, 0, 1.0]]])
    scan = audit.render_field(image, identity_field(), transform, (11, 21))
    np.testing.assert_allclose(scan[..., 0], np.arange(10, 31)[None].repeat(11, 0) / 40)
    np.testing.assert_allclose(
        scan[..., 1], np.arange(5, 16)[:, None].repeat(21, 1) / 30
    )


def test_comparison_rejects_batched_captures():
    with pytest.raises(ValueError, match="single capture"):
        audit.matched_fields(
            PredictedModel(), torch.zeros(2, 3, 64, 64), torch.ones(2, 1, 64, 64)
        )
