from typing import Annotated, Any

import chex
import jax
import jax.numpy as jnp
import xtructure.numpy as xnp
from puxle import Puzzle
from xtructure import FieldDescriptor, Xtructurable, base_dataclass

from JAxtar.annotate import ACTION_DTYPE, ACTION_PAD, KEY_DTYPE, TRACE_INDEX_DTYPE


def validate_non_backtracking_steps(steps: int) -> int:
    """Validate and convert non_backtracking_steps."""
    if steps < 0:
        raise ValueError("non_backtracking_steps must be non-negative")
    return int(steps)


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
        flat_batch: Any,
        flat_valid: jax.Array,
        f_safe: jax.Array,
        batch_size: int,
        new_solved: jax.Array,
        new_sol_state: Xtructurable,
        new_sol_cost: jax.Array,
        new_sol_actions: jax.Array,
        *,
        sanitize_scores: bool = False,
    ) -> "IDFrontier":
        if sanitize_scores:
            f_safe = jnp.where(flat_valid, jnp.nan_to_num(f_safe, nan=1e5, posinf=1e5), jnp.inf)
        if sanitize_scores and f_safe.dtype == jnp.float16:
            # An eligible fp16 score can overflow to +inf; it must sort ahead
            # of padding. Sanitization has removed NaNs before widening keys.
            rank_f = jnp.where(jnp.isposinf(f_safe), jnp.finfo(jnp.float32).max, f_safe)
            rank_f = jnp.where(flat_valid, rank_f, jnp.inf)
            _, indices = jax.lax.top_k(-rank_f, batch_size)
            eligible = flat_valid[indices]
            selected_f = jnp.where(eligible, f_safe[indices], jnp.inf).astype(KEY_DTYPE)
            selected_valid = jnp.isfinite(selected_f)
            selected = xnp.take(flat_batch, jnp.where(eligible, indices, 0), axis=0)
        else:
            packed, eligible, _, rows = compact_by_valid(flat_batch, flat_valid)
            rank_f = jnp.where(eligible, f_safe[rows], jnp.inf)
            neg_f, indices = jax.lax.top_k(-rank_f, batch_size)
            selected_f = (-neg_f).astype(KEY_DTYPE)
            selected_valid = jnp.isfinite(selected_f) & eligible[indices]
            selected = xnp.take(packed, indices, axis=0)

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


def compact_by_valid(
    values: Any,
    valid_mask: chex.Array,
):
    flat_size = valid_mask.shape[0]
    valid_idx = jnp.nonzero(valid_mask, size=flat_size, fill_value=0)[0].astype(jnp.int32)
    valid_count = jnp.sum(valid_mask.astype(jnp.int32))
    packed_values = xnp.take(values, valid_idx, axis=0)
    packed_valid = jnp.arange(flat_size, dtype=jnp.int32) < valid_count
    return packed_values, packed_valid, valid_count, valid_idx


def build_frontier_node_batch(statecls, non_backtracking_steps: int, max_path_len: int):
    """Frontier BFS nodes. The frontier is one `batch_size`-wide array that never enters
    the stack, so it can afford to carry the full action history inline."""
    trail_shape = (int(non_backtracking_steps),) if non_backtracking_steps > 0 else (0,)

    class FrontierNodeBatch(Xtructurable):
        state: Annotated[Xtructurable, FieldDescriptor.scalar(dtype=statecls)]
        cost: Annotated[jax.Array, FieldDescriptor.scalar(dtype=KEY_DTYPE)]
        depth: Annotated[jax.Array, FieldDescriptor.scalar(dtype=jnp.int32)]
        trail: Annotated[Xtructurable, FieldDescriptor.tensor(dtype=statecls, shape=trail_shape)]
        action_history: Annotated[
            jax.Array, FieldDescriptor.tensor(dtype=ACTION_DTYPE, shape=(max_path_len,))
        ]

    return FrontierNodeBatch


def build_id_node_batch(statecls, non_backtracking_steps: int):
    trail_shape = (int(non_backtracking_steps),) if non_backtracking_steps > 0 else (0,)

    class IDNodeBatch(Xtructurable):
        state: Annotated[Xtructurable, FieldDescriptor.scalar(dtype=statecls)]
        cost: Annotated[jax.Array, FieldDescriptor.scalar(dtype=KEY_DTYPE)]
        depth: Annotated[jax.Array, FieldDescriptor.scalar(dtype=jnp.int32)]
        trail: Annotated[Xtructurable, FieldDescriptor.tensor(dtype=statecls, shape=trail_shape)]
        # Path is one arena row per node: who my parent is, and how I got here.
        parent_trace: Annotated[jax.Array, FieldDescriptor.scalar(dtype=TRACE_INDEX_DTYPE)]
        action: Annotated[jax.Array, FieldDescriptor.scalar(dtype=ACTION_DTYPE)]

    return IDNodeBatch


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
