import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oneshotscan.geometry.paper_transport import (
    PaperTransport,
    PaperTransportConfig,
    assignment_loss,
    balanced_log_plan,
    bilinear_assignment,
    expected_source_xy,
    marginal_errors,
    node_coordinates,
    paper_quadrature,
)


def test_assignment_exactly_encodes_subcell_coordinates():
    xy = node_coordinates(7, 5) * 0.83 + 0.037
    plan = bilinear_assignment(xy, (11, 9))
    reconstructed = expected_source_xy(plan.clamp_min(1e-30).log(), (7, 5), (11, 9))
    torch.testing.assert_close(reconstructed, xy, atol=2e-7, rtol=0)
    torch.testing.assert_close(plan.sum(-1)[0], paper_quadrature((7, 5)))
    assert plan.sum().item() == pytest.approx(1)
    assert (plan > 0).sum(dim=-1).max() <= 4


def test_global_balancing_recovers_both_marginals_and_has_gradients():
    generator = torch.Generator().manual_seed(17)
    costs = torch.randn(2, 13, 19, generator=generator, requires_grad=True)
    paper = torch.randn(2, 13, generator=generator).log_softmax(-1)
    source = torch.randn(2, 19, generator=generator).log_softmax(-1)
    log_plan = balanced_log_plan(costs, paper, source, iterations=64)
    errors = marginal_errors(log_plan, paper, source)
    assert max(value.item() for value in errors.values()) < 1e-6
    (log_plan.exp() * torch.arange(19)[None, None]).square().sum().backward()
    assert torch.isfinite(costs.grad).all()
    assert costs.grad.abs().max() > 1e-7


def test_source_assignment_is_globally_coupled():
    costs = torch.zeros(1, 2, 3)
    paper = torch.tensor([[0.5, 0.5]]).log()
    source = torch.tensor([[0.3, 0.4, 0.3]]).log()
    original = balanced_log_plan(costs, paper, source).exp()
    costs[:, 0, 0] = 5
    changed = balanced_log_plan(costs, paper, source).exp()
    assert changed[0, 0, 0] > original[0, 0, 0]
    assert changed[0, 1, 0] < original[0, 1, 0]
    torch.testing.assert_close(changed.sum(-2), source.exp(), atol=1e-6, rtol=0)


def test_exact_target_plan_remains_representable_after_balancing():
    xy = node_coordinates(9, 7) * 0.75
    target = bilinear_assignment(xy, (13, 11))
    epsilon = 1e-10
    positive = target + epsilon
    positive = positive / positive.sum((1, 2), keepdim=True)
    log_paper = positive.sum(-1).log()
    log_source = positive.sum(-2).log()
    balanced = balanced_log_plan(positive.log(), log_paper, log_source, iterations=32)
    decoded = expected_source_xy(balanced, (9, 7), (13, 11))
    assert (decoded - xy).abs().max() < 1e-5


def test_rgb_model_and_likelihood_backpropagate():
    torch.manual_seed(31)
    config = PaperTransportConfig(input_size=64, paper_rows=5, paper_cols=5, channels=8)
    model = PaperTransport(config)
    rgb = torch.rand(2, 3, 64, 64)
    target = node_coordinates(5, 5).expand(2, -1, -1, -1) * 0.8
    prediction = model(rgb)
    total, terms = assignment_loss(prediction, target, torch.zeros(2), config.source_hw)
    total.backward()
    assert total.isfinite()
    assert set(terms) == {"plan_kl", "source_mass_kl", "aspect"}
    assert prediction["xy"].shape == target.shape
    assert all(parameter.grad is not None for parameter in model.parameters())
    assert all(parameter.grad.isfinite().all() for parameter in model.parameters())
    assert model.cost_head.weight.grad.abs().max() > 0
    assert model.area_head.weight.grad.abs().max() > 0
    assert model.aspect_head[-1].weight.grad.abs().max() > 0
    assert not any(
        "coarse" in name or "query" in name for name, _ in model.named_parameters()
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_size": 33},
        {"input_size": True},
        {"paper_rows": 2},
        {"paper_cols": 66},
        {"channels": 7},
        {"sinkhorn_iterations": 0},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        PaperTransportConfig(**kwargs)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1.01, -1.01])
def test_bad_target_support_is_rejected(value):
    xy = node_coordinates(5, 5)
    xy[0, 0, 0, 0] = value

    with pytest.raises(ValueError):
        bilinear_assignment(xy, (8, 8))


def test_bad_mass_normalization_is_rejected():
    with pytest.raises(ValueError):
        balanced_log_plan(torch.zeros(1, 3, 4), torch.zeros(1, 3), torch.zeros(1, 4))


def test_bad_rgb_is_rejected():
    model = PaperTransport(PaperTransportConfig(input_size=64, channels=8))

    with pytest.raises(ValueError):
        model(torch.ones(1, 3, 64, 64) * 2)

    with pytest.raises(ValueError):
        model(torch.ones(1, 3, 32, 32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_assignment_and_likelihood():
    config = PaperTransportConfig(input_size=64, channels=8, paper_rows=5, paper_cols=5)
    model = PaperTransport(config).cuda()
    rgb = torch.rand(2, 3, 64, 64, device="cuda")
    xy = node_coordinates(5, 5, device="cuda").expand(2, -1, -1, -1) * 0.8
    loss, _ = assignment_loss(
        model(rgb), xy, torch.zeros(2, device="cuda"), config.source_hw
    )
    loss.backward()
    assert np.isfinite(loss.item())
