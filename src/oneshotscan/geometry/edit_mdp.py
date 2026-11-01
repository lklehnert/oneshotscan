"""Discrete, stateful source-map edits with an explicit training reward.

Source positions use a square analysis frame. Scanners must transform the final
map back to the original photograph and score errors in native source pixels.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EditActionSet:
    grid_hw: tuple
    basis: np.ndarray
    centers_uv: np.ndarray
    levels_hw: np.ndarray

    @property
    def geometry_actions(self):
        return 4 * len(self.basis)

    @property
    def stop_action(self):
        return self.geometry_actions + 2

    @property
    def action_count(self):
        return self.stop_action + 1


def make_edit_actions(
    grid_hw=(33, 25),
    levels=((2, 2), (3, 3), (5, 5), (9, 7), (17, 13), (33, 25)),
):
    height, width = map(int, grid_hw)

    if min(height, width) < 2:
        raise ValueError("The source map must have at least two nodes per axis")

    y, x = np.meshgrid(
        np.linspace(0, 1, height), np.linspace(0, 1, width), indexing="ij"
    )
    positions = np.stack((x.ravel(), y.ravel()), axis=-1)
    basis, centers, level_records = [], [], []

    for level_hw in levels:
        rows, columns = map(int, level_hw)

        if min(rows, columns) < 2:
            raise ValueError("Every action level needs at least two nodes per axis")

        for v in np.linspace(0, 1, rows):
            for u in np.linspace(0, 1, columns):
                support = 1 - np.abs(positions - [u, v]) * [columns - 1, rows - 1]
                weights = np.maximum(support, 0).prod(axis=-1)

                if weights.max() <= 0:
                    raise ValueError("An action basis has no support on the map")

                basis.append(weights)
                centers.append((u, v))
                level_records.append((rows, columns))

    if not basis:
        raise ValueError("At least one action level is required")

    return EditActionSet(
        grid_hw=(height, width),
        basis=np.asarray(basis, dtype=np.float32),
        centers_uv=np.asarray(centers, dtype=np.float32),
        levels_hw=np.asarray(level_records, dtype=np.int64),
    )


def frame_map(grid_hw, analysis_edge=640):
    if analysis_edge < 2:
        raise ValueError("The analysis frame must have at least two pixels")

    height, width = grid_hw
    y, x = np.meshgrid(
        np.linspace(0, analysis_edge - 1, height),
        np.linspace(0, analysis_edge - 1, width),
        indexing="ij",
    )
    return np.stack((x, y), axis=-1).reshape(-1, 2)


def _validate_state(actions, mapping, log_aspect, step):
    mapping = np.asarray(mapping, dtype=np.float64)

    if mapping.shape != (int(np.prod(actions.grid_hw)), 2):
        raise ValueError("The source map shape differs from the action grid")

    if not np.isfinite(mapping).all() or not np.isfinite(log_aspect):
        raise ValueError("The edit state must be finite")

    if not np.isfinite(step) or step <= 0:
        raise ValueError("The edit amplitude must be finite and positive")

    return mapping


def apply_edit(actions, mapping, log_aspect, action, step, *, analysis_edge=640):
    """Apply one selected geometric edit, aspect edit or stop action."""
    mapping = _validate_state(actions, mapping, log_aspect, step)

    if (
        not isinstance(action, (int, np.integer))
        or not 0 <= action < actions.action_count
    ):
        raise ValueError("The chosen action is outside the action space")

    result = mapping.copy()
    aspect = float(log_aspect)

    if action < actions.geometry_actions:
        basis_index, direction = divmod(int(action), 4)
        axis = direction // 2
        sign = 1 if direction % 2 == 0 else -1
        result[:, axis] += sign * step * actions.basis[basis_index]
    elif action < actions.stop_action:
        sign = 1 if action == actions.geometry_actions else -1
        aspect += sign * step / (analysis_edge - 1)

    return result, aspect


def state_error(mapping, target, log_aspect, target_log_aspect, *, analysis_edge=640):
    mapping, target = np.asarray(mapping), np.asarray(target)

    if mapping.shape != target.shape or mapping.ndim != 2 or mapping.shape[1] != 2:
        raise ValueError("Current and target source maps must share shape (nodes, 2)")

    values = (mapping, target, np.array([log_aspect, target_log_aspect]))

    if not all(np.isfinite(value).all() for value in values):
        raise ValueError("Training error requires finite states and targets")

    geometry = np.mean(np.sum((mapping - target) ** 2, axis=-1))
    aspect = ((analysis_edge - 1) * (log_aspect - target_log_aspect)) ** 2
    return float(geometry + aspect)


def immediate_edit_rewards(
    actions,
    mapping,
    target,
    log_aspect,
    target_log_aspect,
    step,
    *,
    analysis_edge=640,
    relative=True,
):
    """Exact one-step rewards; geometry targets are permitted only in training."""
    mapping = _validate_state(actions, mapping, log_aspect, step)
    error = state_error(
        mapping, target, log_aspect, target_log_aspect, analysis_edge=analysis_edge
    )
    residual = mapping - target
    nodes = len(mapping)
    dot = actions.basis.astype(float) @ residual
    squared_support = np.sum(actions.basis.astype(float) ** 2, axis=1)
    rewards = np.zeros(actions.action_count, dtype=np.float64)

    for direction in range(4):
        axis = direction // 2
        sign = 1 if direction % 2 == 0 else -1
        change = (-2 * sign * step * dot[:, axis] - step**2 * squared_support) / nodes
        rewards[direction : actions.geometry_actions : 4] = change

    aspect_residual = (analysis_edge - 1) * (log_aspect - target_log_aspect)
    rewards[actions.geometry_actions] = -2 * step * aspect_residual - step**2
    rewards[actions.geometry_actions + 1] = 2 * step * aspect_residual - step**2

    if relative:
        rewards /= max(error, 1e-6)

    return rewards


def oracle_edit_rollout(
    actions,
    target,
    target_log_aspect,
    *,
    analysis_edge=640,
    steps_per_amplitude=2048,
    amplitudes=(32, 16, 8, 4, 2, 1, 0.5, 0.25),
):
    """Annotation-assisted actuator capacity test, with no image inference claim."""
    if steps_per_amplitude < 1:
        raise ValueError("The action budget must be positive")

    current = frame_map(actions.grid_hw, analysis_edge)
    aspect = 0.0
    history = []
    basis = actions.basis.astype(np.float64)
    gram = basis @ basis.T
    squared_support = np.diag(gram)
    nodes = len(current)
    initial_error = state_error(
        current, target, aspect, target_log_aspect, analysis_edge=analysis_edge
    )

    for step in amplitudes:
        current = _validate_state(actions, current, aspect, step)
        dot = basis @ (current - target)
        performed = 0

        for _ in range(steps_per_amplitude):
            geometry_rewards = np.empty((len(basis), 4), dtype=np.float64)

            for direction in range(4):
                axis = direction // 2
                sign = 1 if direction % 2 == 0 else -1
                geometry_rewards[:, direction] = (
                    -2 * sign * step * dot[:, axis] - step**2 * squared_support
                ) / nodes

            aspect_residual = (analysis_edge - 1) * (aspect - target_log_aspect)
            rewards = np.concatenate(
                (
                    geometry_rewards.ravel(),
                    [-2 * step * aspect_residual - step**2],
                    [2 * step * aspect_residual - step**2],
                    [0.0],
                )
            )
            action = int(np.argmax(rewards))

            if action == actions.stop_action or rewards[action] <= 1e-12:
                break

            current, aspect = apply_edit(
                actions, current, aspect, action, step, analysis_edge=analysis_edge
            )
            performed += 1

            if action < actions.geometry_actions:
                basis_index, direction = divmod(action, 4)
                axis = direction // 2
                sign = 1 if direction % 2 == 0 else -1
                dot[:, axis] += sign * step * gram[:, basis_index]

        history.append(
            {
                "amplitude_analysis_px": float(step),
                "actions": performed,
                "squared_training_error": state_error(
                    current,
                    target,
                    aspect,
                    target_log_aspect,
                    analysis_edge=analysis_edge,
                ),
            }
        )

    diagnostics = {
        "scope": "annotation-assisted actuator capacity only",
        "qualifies_scanner_accuracy": False,
        "initial_squared_error": initial_error,
        "total_actions": sum(stage["actions"] for stage in history),
        "history": history,
    }
    return current, aspect, diagnostics
