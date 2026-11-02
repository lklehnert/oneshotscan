import numpy as np
import torch

from oneshotscan.evaluation.connection_training_control import (
    encode_targets,
    evaluate_predictions,
    objective,
)
from oneshotscan.evaluation.photo_geometry import unit_lattice
from oneshotscan.geometry.connection_rgb import ConnectionRGBConfig


def fixture(config):
    reference = 0.15 + 0.7 * unit_lattice((89, 61))
    reference[..., 0] += 0.015 * reference[..., 1] ** 2
    field, encoded, anchors = encode_targets(reference, config)
    tensors = {
        "fields": torch.tensor(field[None], dtype=torch.float32),
        "encoded": torch.tensor(encoded[None], dtype=torch.float32),
        "anchors": torch.tensor(anchors[None], dtype=torch.float32),
        "aspect": torch.zeros(1),
    }
    return reference, tensors


def test_exact_encoded_targets_reconstruct_with_only_three_gauge_points():
    config = ConnectionRGBConfig(input_edge=128)
    reference, tensors = fixture(config)
    outputs = tensors["encoded"], tensors["anchors"], tensors["aspect"]
    evaluation = evaluate_predictions(outputs, tensors, [reference], config)
    assert evaluation["qualifies_scanner_accuracy"] is False
    assert len(evaluation["mapping_analysis640_px"]) == 3
    assert evaluation["mapping_analysis640_px"]["free_running_rgb"]["p95"] < 0.01


def test_loss_uses_connection_coefficients_without_a_dense_coordinate_anchor():
    config = ConnectionRGBConfig(input_edge=128)
    _, tensors = fixture(config)
    connection = torch.zeros_like(tensors["encoded"], requires_grad=True)
    anchors = torch.full_like(tensors["anchors"], 0.5, requires_grad=True)
    outputs = connection, anchors, torch.ones(1, requires_grad=True)
    loss, terms = objective(outputs, tensors, config)
    loss.backward()
    assert connection.grad.abs().sum() > 0
    assert anchors.grad.abs().sum() > 0
    assert set(terms) == {
        "geometry_objective",
        "gauge_mean_analysis_px",
        "absolute_log_aspect",
    }


def test_matched_coordinate_control_is_labeled_training_only():
    config = ConnectionRGBConfig(input_edge=128, mode="coordinate-control")
    reference, tensors = fixture(config)
    outputs = tensors["fields"], tensors["anchors"], tensors["aspect"]
    evaluation = evaluate_predictions(outputs, tensors, [reference], config)
    assert list(evaluation["mapping_analysis640_px"]) == ["free_running_rgb"]
    assert evaluation["mapping_analysis640_px"]["free_running_rgb"]["p95"] < 0.01
    assert evaluation["scope"].startswith("eight frozen training")
