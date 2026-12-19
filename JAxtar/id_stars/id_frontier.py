from typing import NamedTuple, TypeVar

import jax
import jax.numpy as jnp
import xtructure.numpy as xnp
from puxle import Puzzle
from xtructure import Xtructurable, base_dataclass

from JAxtar.annotate import ACTION_DTYPE, ACTION_PAD, KEY_DTYPE


def validate_non_backtracking_steps(steps: int) -> int:
    """Validate and convert non_backtracking_steps."""
    if steps < 0:
        raise ValueError("non_backtracking_steps must be non-negative")
    return int(steps)


class FrontierNodeBatch(NamedTuple):
    """Frontier nodes carry their complete action history until the stack is seeded."""

    state: Xtructurable
    cost: jax.Array
    depth: jax.Array
    trail: Xtructurable
    action_history: jax.Array


class IDNodeBatch(NamedTuple):
    """Stack candidates refer to the parent trace and store only their last action."""

    state: Xtructurable
    cost: jax.Array
    depth: jax.Array
    trail: Xtructurable
    parent_trace: jax.Array
    action: jax.Array


BatchT = TypeVar("BatchT", FrontierNodeBatch, IDNodeBatch)


def compact_scores(
    scores: jax.Array, valid: jax.Array
) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
    """Pack scores with their source rows. Padding sorts last and gathers row zero."""
    return xnp.compact(
        (scores, jnp.arange(valid.size, dtype=jnp.int32)), valid, fill_value=(jnp.inf, 0)
    )


def take_nodes(nodes: BatchT, indices: jax.Array) -> BatchT:
    # A trail has batch shape (rows, steps), even for zero steps. Gather only
    # the row axis after selecting indices so all leaves follow one permutation.
    return jax.tree.map(lambda leaf: xnp.take(leaf, indices, axis=0), nodes)


@base_dataclass
class IDFrontier:
    states: Xtructurable
    costs: jax.Array
    depths: jax.Array
    valid_mask: jax.Array
    f_scores: jax.Array
    trail: Xtructurable
    action_history: jax.Array

    solved: jax.Array
    solution_state: Xtructurable
    solution_cost: jax.Array
    solution_actions_arr: jax.Array

    @staticmethod
    def initialize_from_start(
        puzzle: Puzzle,
        solve_config: Puzzle.SolveConfig,
        start: Puzzle.State,
        batch_size: int,
        non_backtracking_steps: int,
        max_path_len: int,
    ) -> "IDFrontier":
        start_reshaped = xnp.expand_dims(start, axis=0)
        root_solved = puzzle.batched_is_solved(solve_config, start_reshaped)[0]

        start_padded = xnp.pad(start_reshaped, ((0, batch_size - 1),), mode="constant")
        trail_padded = puzzle.State.default((batch_size, non_backtracking_steps))

        costs_padded = jnp.full((batch_size,), jnp.inf, dtype=KEY_DTYPE)
        costs_padded = costs_padded.at[0].set(0.0)
        depths_padded = jnp.full((batch_size,), 0, dtype=jnp.int32)
        valid_padded = jnp.zeros((batch_size,), dtype=jnp.bool_)
        valid_padded = valid_padded.at[0].set(True)

        action_history_padded = jnp.full((batch_size, max_path_len), ACTION_PAD, dtype=ACTION_DTYPE)

        solution_state = start_reshaped
        solution_cost = jax.lax.cond(
            root_solved,
            lambda _: jnp.array(0, dtype=KEY_DTYPE),
            lambda _: jnp.array(jnp.inf, dtype=KEY_DTYPE),
            None,
        )
        solution_actions = jnp.full((max_path_len,), ACTION_PAD, dtype=ACTION_DTYPE)

        return IDFrontier(
            states=start_padded,
            costs=costs_padded,
            depths=depths_padded,
            valid_mask=valid_padded,
            f_scores=costs_padded,
            trail=trail_padded,
            solved=root_solved,
            solution_state=solution_state,
            solution_cost=solution_cost,
            solution_actions_arr=solution_actions,
            action_history=action_history_padded,
        )

    def select_top_k(
        self,
        flat_batch: FrontierNodeBatch,
        flat_valid: jax.Array,
        f_safe: jax.Array,
        batch_size: int,
        new_solved: jax.Array,
        new_sol_state: Xtructurable,
        new_sol_cost: jax.Array,
        new_sol_actions: jax.Array,
    ) -> "IDFrontier":
        (packed_f, indices), _ = compact_scores(f_safe, flat_valid)
        selected_f, selected_idx = xnp.topk(packed_f, indices, batch_size, axis=0, largest=False)
        selected = take_nodes(flat_batch, selected_idx)
        selected_f = selected_f.astype(KEY_DTYPE)
        selected_valid = jnp.isfinite(selected_f)

        return IDFrontier(
            states=selected.state,
            costs=selected.cost,
            depths=selected.depth,
            valid_mask=selected_valid,
            f_scores=selected_f,
            trail=selected.trail,
            solved=new_solved,
            solution_state=new_sol_state,
            solution_cost=new_sol_cost,
            solution_actions_arr=new_sol_actions,
            action_history=selected.action_history,
        )


def build_child_trail(
    trail: Xtructurable,
    states: Xtructurable,
    action_size: int,
    flat_size: int,
    non_backtracking_steps: int,
    empty_trail_flat: Xtructurable,
) -> Xtructurable:
    if non_backtracking_steps > 0:
        parent_trail_tiled = xnp.stack([trail] * action_size, axis=0)
        parent_states_tiled = xnp.stack([states] * action_size, axis=0)
        parent_state_exp = xnp.expand_dims(parent_states_tiled, axis=2)
        shifted_trail = parent_trail_tiled[:, :, :-1]
        child_trail = xnp.concatenate((parent_state_exp, shifted_trail), axis=2)
        return xnp.reshape(child_trail, (flat_size, non_backtracking_steps))
    return empty_trail_flat


def update_action_history(
    action_history: jax.Array,
    depth: jax.Array,
    action_ids: jax.Array,
    action_size: int,
    batch_size: int,
    flat_size: int,
    max_path_len: int,
) -> jax.Array:
    """Append each child's own action to a copy of its parent's history.

    Frontier-only: stack nodes carry a trace-arena index instead of an inline history.
    """
    flat_action_history = jnp.broadcast_to(
        action_history[None, :, :], (action_size, batch_size, max_path_len)
    )
    flat_action_history = flat_action_history.reshape((flat_size, max_path_len))
    flat_actions = jnp.repeat(action_ids, batch_size)

    flat_depth_int = depth.astype(jnp.int32)
    flat_depth_tiled = jnp.broadcast_to(flat_depth_int[None, :], (action_size, batch_size))
    flat_depth_flat = flat_depth_tiled.reshape((flat_size,))

    safe_depth = jnp.minimum(flat_depth_flat, max_path_len - 1)
    flat_action_history = flat_action_history.at[jnp.arange(flat_size), safe_depth].set(
        flat_actions.astype(ACTION_DTYPE)
    )

    return flat_action_history


def build_flat_children(
    neighbours: Xtructurable,
    step_costs: jax.Array,
    parent_costs: jax.Array,
    parent_depths: jax.Array,
    parent_states: Xtructurable,
    parent_trails: Xtructurable,
    action_size: int,
    batch_size: int,
    flat_size: int,
    non_backtracking_steps: int,
    empty_trail_flat: Xtructurable,
    parent_valid: jax.Array,
):
    child_g = (parent_costs[jnp.newaxis, :] + step_costs).astype(KEY_DTYPE)
    child_depth = parent_depths + 1

    flat_trail = build_child_trail(
        parent_trails,
        parent_states,
        action_size,
        flat_size,
        non_backtracking_steps,
        empty_trail_flat,
    )

    flat_states = neighbours.reshape((flat_size,))
    flat_g = child_g.reshape((flat_size,))
    flat_depth = jnp.broadcast_to(child_depth, (action_size, batch_size)).reshape((flat_size,))

    flat_parent_valid = jnp.broadcast_to(parent_valid, (action_size, batch_size)).reshape(
        (flat_size,)
    )
    flat_valid = jnp.logical_and(flat_parent_valid, jnp.isfinite(flat_g))

    return flat_states, flat_g, flat_depth, flat_trail, flat_valid
