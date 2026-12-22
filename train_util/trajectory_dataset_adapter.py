"""JAxtar-owned adapter at the **Puzzle Trajectory Module** seam.

PuXle's ``puxle.core.trajectory`` is the single source of truth for trajectory
generation. JAxtar only adapts ``PuzzleTrajectory`` records to training shapes.

The three wrapped names re-export the PuXle creators with the same parameter
order so call sites (``partial(create_target_shuffled_path, puzzle, ...)``)
remain unchanged when migrating off the legacy ``train_util.sampling``
duplicates.
"""

from __future__ import annotations

from typing import Callable, TypedDict

import chex
import jax
import jax.numpy as jnp
from puxle.core.trajectory import (
    PuzzleTrajectory,
    create_hindsight_target_shuffled_path as _create_hindsight_target_shuffled_path,
    create_hindsight_target_triangular_shuffled_path as _create_hindsight_target_triangular_shuffled_path,
    create_target_shuffled_path as _create_target_shuffled_path,
)
from xtructure import Xtructurable


class TrajectoryDataset(TypedDict):
    solve_configs: Xtructurable
    states: Xtructurable
    move_costs: chex.Array
    move_costs_tm1: chex.Array
    actions: chex.Array
    action_costs: chex.Array
    parent_indices: chex.Array | None
    trajectory_indices: chex.Array | None
    step_indices: chex.Array | None
    shortened_move_costs: jax.Array | None


def trajectory_to_dataset_dict(
    traj: PuzzleTrajectory, shortened_move_costs: jax.Array | None = None
) -> TrajectoryDataset:
    """Translate a ``PuzzleTrajectory`` into the flat dict shape consumed by
    JAxtar's JIT'd training step. Field names match the legacy dict keys.
    """
    if not isinstance(traj.solve_configs, Xtructurable) or not isinstance(
        traj.states, Xtructurable
    ):
        raise TypeError("Trajectory solve_configs and states must be Xtructurable values")
    return {
        "solve_configs": traj.solve_configs,
        "states": traj.states,
        "move_costs": traj.move_costs,
        "move_costs_tm1": traj.move_costs_tm1,
        "actions": traj.actions,
        "action_costs": traj.action_costs,
        "parent_indices": traj.parent_indices,
        "trajectory_indices": traj.trajectory_indices,
        "step_indices": traj.step_indices,
        "shortened_move_costs": shortened_move_costs,
    }


def trajectory_to_transition_dataset(
    traj: PuzzleTrajectory, limit: int
) -> tuple[Xtructurable, chex.Array, Xtructurable]:
    """Flatten time/batch axes and truncate aligned transition triples."""
    return (
        traj.states[:-1].flatten()[:limit],
        traj.actions.reshape(-1)[:limit],
        traj.states[1:].flatten()[:limit],
    )


def trajectory_to_eval_trajectory(
    traj: PuzzleTrajectory,
) -> tuple[Xtructurable, chex.Array]:
    """Remove the singleton parallel axis from an evaluation trajectory."""
    return traj.states.flatten(), traj.actions.reshape(-1)


def create_target_shuffled_path(
    puzzle,
    k_max: int,
    shuffle_parallel: int,
    include_solved_states: bool,
    key: chex.PRNGKey,
    non_backtracking_steps: int = 3,
    shorten_actions: Callable[[jax.Array], jax.Array] | None = None,
) -> TrajectoryDataset:
    """Adapt PuXle's target trajectories, optionally with shortened state costs.

    ``shorten_actions`` maps ``[trajectories, moves]`` actions to the shortened costs of the
    states those moves lead away from. The result aligns with ``move_costs``.
    """
    traj = _create_target_shuffled_path(
        puzzle,
        k_max,
        shuffle_parallel,
        include_solved_states,
        key,
        non_backtracking_steps=non_backtracking_steps,
    )
    if shorten_actions is None:
        return trajectory_to_dataset_dict(traj)
    actions = jnp.asarray(traj.actions).reshape((shuffle_parallel, k_max))
    if not include_solved_states:
        return trajectory_to_dataset_dict(traj, shorten_actions(actions).reshape((-1,)))
    # Each trajectory starts with its solved target, whose action is a placeholder.
    costs = jnp.pad(shorten_actions(actions[:, 1:]), ((0, 0), (1, 0)))
    return trajectory_to_dataset_dict(traj, costs.reshape((-1,)))


def create_hindsight_target_shuffled_path(
    puzzle,
    k_max: int,
    shuffle_parallel: int,
    include_solved_states: bool,
    key: chex.PRNGKey,
    non_backtracking_steps: int = 3,
) -> TrajectoryDataset:
    return trajectory_to_dataset_dict(
        _create_hindsight_target_shuffled_path(
            puzzle,
            k_max,
            shuffle_parallel,
            include_solved_states,
            key,
            non_backtracking_steps=non_backtracking_steps,
        )
    )


def create_hindsight_target_triangular_shuffled_path(
    puzzle,
    k_max: int,
    shuffle_parallel: int,
    include_solved_states: bool,
    key: chex.PRNGKey,
    non_backtracking_steps: int = 3,
) -> TrajectoryDataset:
    return trajectory_to_dataset_dict(
        _create_hindsight_target_triangular_shuffled_path(
            puzzle,
            k_max,
            shuffle_parallel,
            include_solved_states,
            key,
            non_backtracking_steps=non_backtracking_steps,
        )
    )


__all__ = [
    "trajectory_to_dataset_dict",
    "trajectory_to_transition_dataset",
    "trajectory_to_eval_trajectory",
    "create_target_shuffled_path",
    "create_hindsight_target_shuffled_path",
    "create_hindsight_target_triangular_shuffled_path",
]
