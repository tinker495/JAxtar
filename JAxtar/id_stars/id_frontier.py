from dataclasses import dataclass
from typing import NamedTuple, TypeVar

import jax
import jax.numpy as jnp
import xtructure.numpy as xnp
from puxle import Puzzle
from xtructure import Xtructurable, base_dataclass

from JAxtar.annotate import ACTION_DTYPE, ACTION_PAD, KEY_DTYPE
from JAxtar.utils.array_ops import batched_state_equal, safe_weighted_f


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


@dataclass(frozen=True)
class ChildRows:
    """Align frontier and DFS children at row action * batch_size + parent."""

    parent_states: Xtructurable
    parent_costs: jax.Array
    parent_depths: jax.Array
    parent_trail: Xtructurable
    parent_valid: jax.Array
    action_ids: jax.Array
    trail_indices: jax.Array

    @property
    def size(self) -> int:
        return self.action_ids.size * self.parent_depths.size

    def _parent_rows(self, values: jax.Array) -> jax.Array:
        return jnp.broadcast_to(values, (self.action_ids.size, self.parent_depths.size)).reshape(
            (self.size,)
        )

    def _action_rows(self, actions: jax.Array) -> jax.Array:
        return jnp.repeat(actions, self.parent_depths.size)

    def _tile_states(self, states: Xtructurable) -> Xtructurable:
        return xnp.stack([states] * self.action_ids.size, axis=0)

    def _child_trail(self, empty_trail_flat: Xtructurable) -> Xtructurable:
        steps = self.trail_indices.size
        if not steps:
            return empty_trail_flat
        trail = self._tile_states(self.parent_trail)
        heads = xnp.expand_dims(self._tile_states(self.parent_states), axis=2)
        return xnp.reshape(xnp.concatenate((heads, trail[:, :, :-1]), axis=2), (self.size, steps))

    def expand(
        self,
        neighbours: Xtructurable,
        step_costs: jax.Array,
        empty_trail_flat: Xtructurable,
    ) -> tuple[Xtructurable, jax.Array, jax.Array, Xtructurable, jax.Array]:
        costs = (self.parent_costs[None, :] + step_costs).astype(KEY_DTYPE)
        depths = self.parent_depths + 1
        trail = self._child_trail(empty_trail_flat)
        states = neighbours.reshape((self.size,))
        costs = costs.reshape((self.size,))
        depths = self._parent_rows(depths)
        valid = jnp.logical_and(self._parent_rows(self.parent_valid), jnp.isfinite(costs))
        return states, costs, depths, trail, valid

    def frontier_history(self, history: jax.Array, valid: jax.Array) -> jax.Array:
        """Append the action to the prefix that will seed the DFS trace arena."""
        length = history.shape[1]
        history = jnp.broadcast_to(history[None, :, :], (self.action_ids.size, *history.shape))
        history = history.reshape((self.size, length))
        actions = self._action_rows(self.action_ids)
        depths = self._parent_rows(self.parent_depths.astype(jnp.int32)[None, :])
        depths = jnp.minimum(depths, length - 1)
        history = history.at[jnp.arange(self.size), depths].set(actions.astype(ACTION_DTYPE))
        return jnp.where(valid[:, None], history, jnp.full_like(history, ACTION_PAD))

    def trace_links(self, parent_traces: jax.Array) -> tuple[jax.Array, jax.Array]:
        return (
            jnp.tile(parent_traces, self.action_ids.size),
            self._action_rows(self.action_ids.astype(ACTION_DTYPE)),
        )

    def weighted_scores(self, cost_weight: float, estimates: jax.Array) -> jax.Array:
        """Align per-parent action estimates with the corresponding child rows."""
        estimates = estimates.transpose()
        return safe_weighted_f(
            cost_weight,
            self.parent_costs[None, :],
            estimates,
            self.parent_valid[None, :],
            dtype=KEY_DTYPE,
        ).reshape((self.size,))

    def eligible_mask(
        self, children: FrontierNodeBatch | IDNodeBatch, valid: jax.Array
    ) -> jax.Array:
        valid = jnp.logical_and(
            valid, xnp.unique_mask(children.state, key=children.cost, filled=valid)
        )
        steps = self.trail_indices.size
        if not steps:
            return valid

        parents = xnp.reshape(self._tile_states(self.parent_states), (self.size,))
        blocked = jnp.logical_and(batched_state_equal(children.state, parents), valid)
        # The shifted child trail has already discarded the oldest ancestor.
        trail = xnp.reshape(self._tile_states(self.parent_trail), (self.size, steps))
        depths = self._parent_rows(self.parent_depths)

        def _loop(i, carry):
            matches = batched_state_equal(
                children.state, xnp.take(trail, self.trail_indices[i], axis=1)
            )
            matches = jnp.logical_and(matches, self.trail_indices[i] < depths)
            return jnp.logical_or(carry, matches)

        # Inline short trails in both frontier and DFS so they need no nested device loop.
        blocked = jax.lax.fori_loop(0, steps, _loop, blocked, unroll=steps <= 3)
        return jnp.logical_and(valid, jnp.logical_not(blocked))
