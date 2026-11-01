"""Source-map actuator controls; annotation-assisted fits are diagnostics."""

import numpy as np
import pytest

from oneshotscan.geometry.edit_mdp import (
    apply_edit,
    frame_map,
    immediate_edit_rewards,
    make_edit_actions,
    oracle_edit_rollout,
    state_error,
)


def test_finest_level_can_edit_each_source_location_independently():
    actions = make_edit_actions((5, 3), levels=((5, 3),))
    np.testing.assert_allclose(actions.basis, np.eye(15), atol=1e-6)
    assert actions.geometry_actions == 60
    assert actions.action_count == 63


def test_coarse_corner_edits_cover_the_whole_page_without_a_crop():
    actions = make_edit_actions((9, 7), levels=((2, 2),))
    np.testing.assert_allclose(actions.basis.sum(axis=0), 1, atol=1e-7)
    original = frame_map(actions.grid_hw, 100)
    changed, _ = apply_edit(actions, original, 0.0, 0, 3)
    np.testing.assert_allclose(changed[0] - original[0], [3, 0])
    np.testing.assert_allclose(changed[-1], original[-1])
    np.testing.assert_array_equal(original, frame_map(actions.grid_hw, 100))


def test_aspect_actions_and_stop_do_not_modify_the_source_map():
    actions = make_edit_actions((3, 3), levels=((2, 2),))
    original = frame_map(actions.grid_hw)
    larger, aspect = apply_edit(actions, original, 0.1, actions.geometry_actions, 4)
    np.testing.assert_array_equal(larger, original)
    np.testing.assert_allclose(aspect, 0.1 + 4 / 639)
    smaller, aspect = apply_edit(
        actions, original, 0.1, actions.geometry_actions + 1, 4
    )
    np.testing.assert_array_equal(smaller, original)
    np.testing.assert_allclose(aspect, 0.1 - 4 / 639)
    stopped, aspect = apply_edit(actions, original, 0.1, actions.stop_action, 4)
    np.testing.assert_array_equal(stopped, original)
    assert aspect == 0.1


def test_analytic_rewards_equal_actual_error_changes_for_every_action():
    rng = np.random.default_rng(281)
    actions = make_edit_actions((5, 3), levels=((2, 2), (5, 3)))
    original = frame_map(actions.grid_hw)
    target = original + rng.normal(size=original.shape)
    before = state_error(original, target, 0.1, 0.05)
    rewards = immediate_edit_rewards(
        actions, original, target, 0.1, 0.05, 2.5, relative=False
    )

    for action in range(actions.action_count):
        changed, aspect = apply_edit(actions, original, 0.1, action, 2.5)
        after = state_error(changed, target, aspect, 0.05)
        np.testing.assert_allclose(rewards[action], before - after, atol=1e-10)


def test_relative_rewards_use_the_declared_current_state_error():
    actions = make_edit_actions((3, 3), levels=((2, 2),))
    original = frame_map(actions.grid_hw)
    target = original + 5
    raw = immediate_edit_rewards(actions, original, target, 0.1, 0.2, 4, relative=False)
    relative = immediate_edit_rewards(actions, original, target, 0.1, 0.2, 4)
    np.testing.assert_allclose(relative, raw / state_error(original, target, 0.1, 0.2))
    assert relative[actions.stop_action] == 0


def test_oracle_actuator_recovers_translation_and_local_distortion():
    actions = make_edit_actions((7, 5), levels=((2, 2), (3, 3), (7, 5)))
    original = frame_map(actions.grid_hw, 100)
    target = original * 0.75 + [12, 5]
    target[17] += [2.7, -3.2]
    recovered, aspect, diagnostics = oracle_edit_rollout(
        actions,
        target,
        0.2,
        analysis_edge=100,
        amplitudes=(8, 4, 2, 1, 0.5, 0.25),
        steps_per_amplitude=1500,
    )
    assert np.linalg.norm(recovered - target, axis=-1).max() < 0.3
    assert abs(aspect - 0.2) < 0.25 / 99
    assert diagnostics["qualifies_scanner_accuracy"] is False
    errors = [item["squared_training_error"] for item in diagnostics["history"]]
    assert all(after <= before for before, after in zip(errors, errors[1:]))


@pytest.mark.parametrize("step", [0, -1, np.nan, np.inf])
def test_invalid_amplitudes_are_rejected(step):
    actions = make_edit_actions((3, 3), levels=((2, 2),))

    with pytest.raises(ValueError):
        apply_edit(actions, frame_map(actions.grid_hw), 0.0, 0, step)


@pytest.mark.parametrize("action", [-1, 100000, 0.5])
def test_invalid_actions_are_rejected(action):
    actions = make_edit_actions((3, 3), levels=((2, 2),))

    with pytest.raises(ValueError):
        apply_edit(actions, frame_map(actions.grid_hw), 0.0, action, 1)
