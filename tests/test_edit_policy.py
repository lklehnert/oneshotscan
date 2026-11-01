"""RGB-only action values, training rewards and deployment contracts."""

import io

import numpy as np
import pytest
import torch

from oneshotscan.geometry.edit_mdp import (
    apply_edit,
    frame_map,
    immediate_edit_rewards,
    make_edit_actions,
)
from oneshotscan.geometry.edit_policy import (
    EditPolicyConfig,
    EditValuePolicy,
    rollout_policy,
)


def small_policy(device="cpu"):
    torch.manual_seed(172)
    config = EditPolicyConfig(
        grid_hw=(5, 3), levels=((2, 2), (5, 3)), channels=16, image_edge=32
    )
    return EditValuePolicy(config).to(device)


def inputs(policy, batch=2):
    parameter = next(policy.parameters())
    image = torch.rand(batch, 3, 48, 64, device=parameter.device)
    current = (
        torch.tensor(
            frame_map(policy.config.grid_hw),
            dtype=torch.float32,
            device=parameter.device,
        )[None]
        .expand(batch, -1, -1)
        .clone()
    )
    aspect = image.new_tensor([0.1] * batch)
    amplitude = image.new_tensor([2.0] * batch)
    return image, current, aspect, amplitude


def test_policy_predicts_action_values_and_has_an_exact_stop_baseline():
    policy = small_policy()
    rewards, values = policy(*inputs(policy))
    assert rewards.shape == values.shape == (2, policy.action_count)
    assert torch.isfinite(rewards).all() and torch.isfinite(values).all()
    torch.testing.assert_close(rewards[:, -1], torch.zeros(2))
    torch.testing.assert_close(values[:, -1], torch.zeros(2))


def test_current_state_changes_the_decision_values():
    policy = small_policy()
    image, current, aspect, amplitude = inputs(policy)
    _, before = policy(image, current, aspect, amplitude)
    _, after = policy(image, current + 30, aspect + 0.2, amplitude)
    assert not torch.allclose(before, after)


def test_cached_rgb_features_replay_exactly():
    policy = small_policy().eval()
    arguments = inputs(policy)

    with torch.no_grad():
        expected = policy(*arguments)
        overview, encoded = policy.encode_photo(arguments[0])
        actual = policy.values_from_features(overview, encoded, *arguments[1:])

    for first, second in zip(expected, actual):
        torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_tensor_rewards_match_the_independent_numeric_environment():
    policy = small_policy()
    _, current, aspect, amplitude = inputs(policy)
    target = current + torch.randn_like(current) * 3
    target_aspect = aspect + 0.01
    actual, _ = policy.training_rewards(
        current, target, aspect, target_aspect, amplitude
    )
    actions = make_edit_actions(policy.config.grid_hw, policy.config.levels)

    for index in range(len(current)):
        expected = immediate_edit_rewards(
            actions,
            current[index].numpy(),
            target[index].numpy(),
            float(aspect[index]),
            float(target_aspect[index]),
            float(amplitude[index]),
        )
        np.testing.assert_allclose(
            actual[index].numpy(), expected, atol=2e-6, rtol=2e-5
        )


def test_tensor_transitions_match_each_independent_environment_action():
    policy = small_policy()
    actions = make_edit_actions(policy.config.grid_hw, policy.config.levels)
    count = policy.action_count
    _, current, aspect, amplitude = inputs(policy, batch=count)
    selected = torch.arange(count)
    changed, changed_aspect = policy.apply_actions(current, aspect, selected, amplitude)

    for index in range(count):
        expected_map, expected_aspect = apply_edit(
            actions,
            current[index].numpy(),
            float(aspect[index]),
            index,
            float(amplitude[index]),
        )
        np.testing.assert_allclose(changed[index].numpy(), expected_map, atol=5e-5)
        np.testing.assert_allclose(
            changed_aspect[index].numpy(), expected_aspect, atol=1e-7
        )


def test_training_reaches_both_rgb_and_current_state_features():
    policy = small_policy()
    rewards, values = policy(*inputs(policy))
    loss = rewards.square().mean() + (values - 0.2).square().mean()
    loss.backward()

    for module in (policy.photo_encoder, policy.state_encoder, policy.region_values):
        gradients = [parameter.grad for parameter in module.parameters()]
        assert all(
            gradient is not None and torch.isfinite(gradient).all()
            for gradient in gradients
        )
        assert sum(float(gradient.abs().sum()) for gradient in gradients) > 0


def test_safe_checkpoint_and_traced_value_heads_replay():
    policy = small_policy().eval()
    arguments = inputs(policy)
    memory = io.BytesIO()
    torch.save(
        {"configuration": policy.config.to_dict(), "state_dict": policy.state_dict()},
        memory,
    )
    memory.seek(0)
    payload = torch.load(memory, weights_only=True)
    restored = EditValuePolicy(EditPolicyConfig(**payload["configuration"])).eval()
    restored.load_state_dict(payload["state_dict"], strict=True)
    traced = torch.jit.trace(restored, arguments)

    with torch.no_grad():
        expected = policy(*arguments)
        replayed = traced(*arguments)

    for first, second in zip(expected, replayed):
        torch.testing.assert_close(first, second, rtol=1e-6, atol=1e-7)


def test_rollout_uses_only_rgb_and_does_not_modify_it():
    policy = small_policy().eval()
    photo = inputs(policy)[0]
    before = photo.clone()
    mapping, aspect, diagnostics = rollout_policy(
        policy, photo, amplitudes=(4, 1), steps_per_amplitude=3, return_trace=True
    )
    torch.testing.assert_close(photo, before, rtol=0, atol=0)
    assert mapping.shape == (2, 15, 2)
    assert aspect.shape == (2,)
    assert len(diagnostics["stages"]) == 2
    assert all(len(stage["applied_actions"]) == 2 for stage in diagnostics["stages"])
    assert torch.isfinite(mapping).all() and torch.isfinite(aspect).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_deterministic_reward_training_and_rollout():
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        policy = small_policy("cuda")
        arguments = inputs(policy)
        assert not arguments[0].requires_grad
        assert not arguments[1].requires_grad
        rewards, values = policy(*arguments)
        (rewards.square().mean() + values.square().mean()).backward()
        mapping, aspect, _ = rollout_policy(
            policy.eval(), arguments[0], amplitudes=(2,), steps_per_amplitude=2
        )
        assert torch.isfinite(mapping).all() and torch.isfinite(aspect).all()
    finally:
        torch.use_deterministic_algorithms(previous)
