"""Beam-search utilities that operate without hash tables or heaps.

The data structures here keep only the active beam at each depth. This keeps
memory usage predictable and small, which is essential for accelerator-bound
workloads. Selection is handled via simple top-k filtering on the candidate
scores, making the module reusable by both heuristic- and Q-based beam search
builders.
"""

import math
from functools import partial
from typing import Any, NamedTuple

import chex
import jax
import jax.numpy as jnp
import numpy as np
import xtructure.numpy as xnp
from puxle import Puzzle
from xtructure import Xtructurable, base_dataclass

from JAxtar.annotate import ACTION_DTYPE, ACTION_PAD, KEY_DTYPE
from JAxtar.expansion_trace import ExpansionTrace
from JAxtar.solution_trace import (
    SolutionTrace,
    action_pad_int,
)
from JAxtar.utils.array_ops import batched_state_equal

TRACE_INDEX_DTYPE = jnp.uint32
TRACE_INVALID_INT = int(jnp.iinfo(TRACE_INDEX_DTYPE).max)
TRACE_INVALID = jnp.array(TRACE_INVALID_INT, dtype=TRACE_INDEX_DTYPE)


@partial(jax.jit, static_argnames=("max_steps",))
def _reconstruct_trace_indices(
    trace_parent: jax.Array,
    start_node: jax.Array,
    max_steps: int,
) -> tuple[jax.Array, jax.Array]:
    path_idx = jnp.full((max_steps,), TRACE_INVALID, dtype=trace_parent.dtype)

    def _cond(carry):
        idx, step, *_ = carry
        return jnp.logical_and(step < max_steps, idx != TRACE_INVALID)

    def _body(carry):
        idx, step, path_idx = carry
        path_idx = path_idx.at[step].set(idx)
        next_idx = trace_parent[idx]
        return next_idx, step + 1, path_idx

    init = (
        start_node.astype(TRACE_INDEX_DTYPE),
        jnp.array(0, dtype=jnp.int32),
        path_idx,
    )
    _, length, path_idx = jax.lax.while_loop(_cond, _body, init)
    return path_idx, length


@jax.jit
def _read_trace_block(states, dists, actions, rows):
    # Return individual states so the host never dispatches a slice per depth.
    return tuple(states[row] for row in rows), dists[rows], actions[rows]


class _BeamExpansion(NamedTuple):
    """Action-major children with the original step costs for Q evaluation."""

    states: Xtructurable
    transition_costs: jax.Array
    parent_valid: jax.Array
    costs: jax.Array
    valid: jax.Array


@base_dataclass
class BeamSearchLoopState:
    search_result: "BeamSearchResult"
    solve_config: Puzzle.SolveConfig
    params: Any

    def expand(self, puzzle: Puzzle) -> _BeamExpansion:
        result = self.search_result
        filled = result.filled_mask()
        states, steps = puzzle.batched_get_neighbours(self.solve_config, result.beam, filled)
        # A finite transition can overflow when the path cost enters the beam.
        costs = (result.cost[jnp.newaxis, :] + steps).astype(KEY_DTYPE)
        valid = jnp.logical_and(filled[jnp.newaxis, :], jnp.isfinite(costs))
        return _BeamExpansion(states, steps, filled, jnp.where(valid, costs, jnp.inf), valid)

    def select_and_advance(
        self,
        *,
        flat_states: Xtructurable,
        flat_costs: jax.Array,
        flat_dists: jax.Array,
        flat_scores: jax.Array,
        flat_valid: jax.Array,
        expansion_margin: float,
        flat_parents: jax.Array | None = None,
    ) -> "BeamSearchLoopState":
        """Select action-major children and record one beam depth."""
        result = self.search_result
        width = result.beam_width
        denom = max(1, result.action_size // 2)
        _, indices, keep = select_beam(
            flat_scores,
            width,
            expansion_margin=expansion_margin,
            min_keep=1 if expansion_margin == 0.0 else max(1, width // denom),
        )

        states = flat_states[indices]
        costs = flat_costs[indices]
        dists = flat_dists[indices]
        actions = (indices // width).astype(ACTION_DTYPE)
        parents = (
            flat_parents[indices]
            if flat_parents is not None
            else (indices % width).astype(jnp.int32)
        )
        # Finite costs determine occupancy, so rejected slots must match the trace mask.
        valid = jnp.logical_and(keep, flat_valid[indices])
        return BeamSearchLoopState(
            search_result=result.advance(
                states,
                jnp.where(valid, costs, jnp.inf),
                jnp.where(valid, dists, jnp.inf),
                actions,
                parents,
                valid,
            ),
            solve_config=self.solve_config,
            params=self.params,
        )


@base_dataclass(static_fields=("beam_width", "max_depth", "action_size"))
class BeamSearchResult:
    """Compact container for the active beam."""

    beam_width: int
    max_depth: int
    action_size: int
    cost: jax.Array
    dist: jax.Array
    depth: jax.Array
    beam: Xtructurable
    solved: jax.Array
    solved_idx: jax.Array
    generated_size: jax.Array
    trace_parent: jax.Array
    trace_action: jax.Array
    trace_dist: jax.Array
    trace_state: Xtructurable
    active_trace: jax.Array

    @staticmethod
    @partial(jax.jit, static_argnums=(0, 1, 2, 3))
    def build(
        statecls: Puzzle.State,
        beam_width: int,
        max_depth: int,
        action_size: int,
    ) -> "BeamSearchResult":
        """Allocate fixed-size buffers for the beam."""
        cost = jnp.full((beam_width,), jnp.inf, dtype=KEY_DTYPE)
        dist = jnp.full((beam_width,), jnp.inf, dtype=KEY_DTYPE)
        depth = jnp.array(0, dtype=jnp.int32)
        beam = statecls.default((beam_width,))
        solved = jnp.array(False)
        solved_idx = jnp.array(-1, dtype=jnp.int32)
        generated_size = jnp.array(1, dtype=jnp.int32)

        trace_capacity = (max_depth + 1) * beam_width
        trace_parent = jnp.full((trace_capacity,), TRACE_INVALID, dtype=TRACE_INDEX_DTYPE)
        trace_action = jnp.full((trace_capacity,), ACTION_PAD, dtype=ACTION_DTYPE)
        trace_dist = jnp.full((trace_capacity,), jnp.inf, dtype=KEY_DTYPE)
        active_trace = jnp.full((beam_width,), TRACE_INVALID, dtype=TRACE_INDEX_DTYPE)
        trace_state = statecls.default((trace_capacity,))

        return BeamSearchResult(
            beam_width=beam_width,
            max_depth=max_depth,
            action_size=action_size,
            cost=cost,
            dist=dist,
            depth=depth,
            beam=beam,
            solved=solved,
            solved_idx=solved_idx,
            generated_size=generated_size,
            trace_parent=trace_parent,
            trace_action=trace_action,
            trace_dist=trace_dist,
            trace_state=trace_state,
            active_trace=active_trace,
        )

    def filled_mask(self) -> jax.Array:
        return jnp.isfinite(self.cost)

    def filter_children(
        self,
        flat_states: Xtructurable,
        valid: jax.Array,
        *,
        flat_key: jax.Array,
        lookback: int,
    ) -> jax.Array:
        """Choose representatives by key, then exclude ancestors in the input mask's shape."""
        unique = xnp.unique_mask(flat_states, key=flat_key, filled=valid.reshape(-1))
        keep = jnp.logical_and(valid, unique.reshape(valid.shape))
        if not lookback:
            return keep

        # Filter before top-k so a backtracking best score cannot exhaust a zero-margin beam.
        parents = jnp.broadcast_to(
            self.active_trace[jnp.newaxis, :], (self.action_size, self.beam_width)
        )
        allowed = non_backtracking_mask(
            flat_states, parents.reshape(-1), self.trace_state, self.trace_parent, lookback
        )
        return jnp.logical_and(keep, allowed.reshape(valid.shape))

    def get_state(self, idx: int) -> Puzzle.State:
        """Return the state at `idx` in the current beam."""
        return self.beam[int(idx)]

    @property
    def solved_cost(self) -> jax.Array:
        """Accumulated path cost of the solved beam slot; meaningful only when `solved`."""
        return self.cost[self.solved_idx]

    def get_dist(self, idx: int) -> jax.Array:
        """Return the cached heuristic/Q distance for the slot."""
        return self.dist[int(idx)]

    def _solved_trace_indices(self):
        solved_idx = int(self.solved_idx)
        if solved_idx < 0:
            return None

        start_node = self.active_trace[solved_idx]
        capacity = self.trace_parent.shape[0]
        # One row per depth plus one extra row to distinguish a malformed chain
        # from a complete path at max_depth without another device synchronization.
        depth_budget = min(self.max_depth + 2, capacity)
        path_idx, length = _reconstruct_trace_indices(self.trace_parent, start_node, depth_budget)
        length = int(jax.device_get(length))
        if length == depth_budget and depth_budget < capacity:
            path_idx, length = _reconstruct_trace_indices(self.trace_parent, start_node, capacity)
            length = int(jax.device_get(length))
        if length == 0:
            return None
        return jax.device_get(path_idx[:length])[::-1]

    def _get_solved_path(self):
        """Return the sequence of states along the solved path."""
        rows = self._solved_trace_indices()
        if rows is None:
            return []
        states, _, _ = self._read_trace_rows(rows)
        return states

    def to_expansion_trace(self) -> ExpansionTrace | None:
        """This family records no per-node expansion order; adapters skip expansion analysis."""
        return None

    def to_solution_trace(
        self,
        *,
        puzzle: Puzzle | None = None,
    ) -> SolutionTrace:
        """Return the host-side solution trace for CLI/evaluation adapters."""
        if not bool(jax.device_get(self.solved)):
            return SolutionTrace.unsolved()

        rows = self._solved_trace_indices()
        if rows is None:
            return SolutionTrace.unsolved()

        states, dists, actions = self._read_trace_rows(rows)
        return SolutionTrace.from_raw(
            solved=True,
            raw_actions=actions,
            action_pad=action_pad_int(ACTION_DTYPE),
            states=tuple(states),
            dists=tuple(dists),
        )

    def _reconstruct_trace(self, rows=None):
        if rows is None:
            rows = self._solved_trace_indices()
            if rows is None:
                return None
        _, dists, actions = self._read_trace_rows(rows)
        return dists, actions

    def _read_trace_rows(self, rows) -> tuple[list, list[float | None], list[int]]:
        width = 8
        padded = np.zeros(len(rows) + (-len(rows) % width), dtype=np.uint32)
        padded[: len(rows)] = rows
        states, dists, actions = [], [], []
        for block in padded.reshape(-1, width):
            values, distances, moves = _read_trace_block(
                self.trace_state, self.trace_dist, self.trace_action, block
            )
            states.extend(values)
            dists.append(distances)
            actions.append(moves)
        dists, actions = jax.device_get((dists, actions))
        # The root has no incoming action. Ignore the unused tail of the final block.
        n = len(rows)
        return (
            states[:n],
            [float(v) if math.isfinite(v) else None for v in np.asarray(dists).reshape(-1)[:n]],
            np.asarray(actions).reshape(-1)[1:n].tolist(),
        )

    def seed_start(self, start: Puzzle.State, dist: jax.Array):
        self.beam = self.beam.at[0].set(start)
        self.cost = self.cost.at[0].set(0)
        self.dist = self.dist.at[0].set(dist)
        self.active_trace = self.active_trace.at[0].set(0)
        self.trace_dist = self.trace_dist.at[0].set(dist)
        self.trace_action = self.trace_action.at[0].set(ACTION_PAD)
        self.trace_state = self.trace_state.at[0].set(start)
        return self

    def advance(
        self,
        selected_states: Xtructurable,
        selected_costs: jax.Array,
        selected_dists: jax.Array,
        selected_actions: jax.Array,
        selected_parents: jax.Array,
        selected_valid: jax.Array,
    ) -> "BeamSearchResult":
        parent_trace_ids = self.active_trace[selected_parents]
        invalid_parent = jnp.full_like(parent_trace_ids, TRACE_INVALID)
        parent_trace_ids = jnp.where(selected_valid, parent_trace_ids, invalid_parent)

        next_depth_idx = jnp.minimum(self.depth + 1, self.max_depth)
        trace_offset = next_depth_idx.astype(TRACE_INDEX_DTYPE) * jnp.asarray(
            self.beam_width, dtype=TRACE_INDEX_DTYPE
        )
        slot_indices = jnp.arange(self.beam_width, dtype=TRACE_INDEX_DTYPE)
        next_trace_ids = trace_offset + slot_indices

        trace_actions = jnp.where(
            selected_valid,
            selected_actions.astype(ACTION_DTYPE),
            jnp.full_like(selected_actions, ACTION_PAD),
        )
        self.trace_parent = self.trace_parent.at[next_trace_ids].set(parent_trace_ids)
        self.trace_action = self.trace_action.at[next_trace_ids].set(trace_actions)
        self.trace_dist = self.trace_dist.at[next_trace_ids].set(selected_dists)
        self.trace_state = self.trace_state.at[next_trace_ids].set(selected_states)

        invalid_trace = jnp.full_like(next_trace_ids, TRACE_INVALID)
        self.active_trace = jnp.where(selected_valid, next_trace_ids, invalid_trace)
        self.beam = selected_states
        self.cost = selected_costs
        self.dist = selected_dists
        self.generated_size = self.generated_size + selected_valid.astype(jnp.int32).sum()
        self.depth = self.depth + 1
        return self


def build_beam_loop_condition(puzzle: Puzzle):
    def loop_condition(loop_state: BeamSearchLoopState):
        search_result = loop_state.search_result
        solve_config = loop_state.solve_config
        filled_mask = search_result.filled_mask()
        has_states = filled_mask.any()
        depth_ok = search_result.depth < search_result.max_depth

        solved = puzzle.batched_is_solved(solve_config, search_result.beam)
        solved = jnp.logical_and(solved, filled_mask)
        return jnp.logical_and(jnp.logical_and(depth_ok, has_states), ~solved.any())

    return loop_condition


def finalize_beam_result(
    puzzle: Puzzle,
    solve_config: Puzzle.SolveConfig,
    search_result: BeamSearchResult,
) -> BeamSearchResult:
    filled_mask = search_result.filled_mask()
    solved_mask = puzzle.batched_is_solved(solve_config, search_result.beam)
    solved_mask = jnp.logical_and(solved_mask, filled_mask)

    solved_any = solved_mask.any()
    solved_costs = jnp.where(solved_mask, search_result.cost, jnp.inf)
    solved_idx = jnp.argmin(solved_costs)
    search_result.solved = solved_any
    search_result.solved_idx = jnp.where(
        solved_any, solved_idx.astype(jnp.int32), jnp.array(-1, dtype=jnp.int32)
    )
    return search_result


def select_beam(
    scores: jax.Array,
    beam_width: int,
    expansion_margin: float = jnp.inf,
    min_keep: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Select the top-scoring candidates for the next beam.

    Args:
        scores: Flattened candidate scores with shape (N,) where N is the number
            of generated children in the current expansion step. Invalid
            candidates should already be encoded as `jnp.inf`.
        beam_width: Maximum number of elements that survive the pruning step.
        expansion_margin: Additive slack above the best score (in path-cost units).
            Candidates above `best_score + expansion_margin` are dropped unless
            needed to satisfy `min_keep`. `inf` disables margin filtering.
        min_keep: Guarantees that at least this many valid candidates survive,
            provided they exist.

    Returns:
        Tuple of `(selected_scores, selected_indices, keep_mask)`:
            - selected_scores: Scores of the chosen candidates, shape
              `(beam_width,)`, padded with `inf` when fewer candidates exist.
            - selected_indices: Indices into the flattened candidate arrays that
              identify which entries were selected for the beam.
            - keep_mask: Boolean mask of shape `(beam_width,)` denoting which
              selected slots are valid.
    """
    chex.assert_rank(scores, 1)
    margin_val = float(expansion_margin)
    if math.isnan(margin_val) or margin_val < 0.0:
        raise ValueError(f"expansion_margin must be >= 0 or inf, got {expansion_margin!r}.")

    safe_scores = jnp.where(jnp.isfinite(scores), scores, jnp.inf)
    neg_scores = -safe_scores
    _, topk_idx = jax.lax.top_k(neg_scores, beam_width)
    selected_scores = safe_scores[topk_idx]
    selected_valid = jnp.isfinite(selected_scores)

    if math.isinf(margin_val):
        return selected_scores, topk_idx, selected_valid

    best_score = selected_scores[0].astype(jnp.float32)
    best_valid = selected_valid[0]
    threshold = jnp.where(
        best_valid, best_score + jnp.asarray(margin_val, dtype=jnp.float32) + 1e-6, jnp.inf
    )
    within_margin = jnp.logical_and(
        selected_valid, jnp.less_equal(selected_scores.astype(jnp.float32), threshold)
    )

    valid_count = jnp.sum(selected_valid)
    forced_keep = jnp.arange(beam_width) < jnp.minimum(min_keep, valid_count)

    keep_mask = jnp.logical_or(within_margin, forced_keep)
    keep_mask = jnp.logical_and(keep_mask, selected_valid)

    return selected_scores, topk_idx, keep_mask


def non_backtracking_mask(
    candidate_states: Xtructurable,
    parent_trace_ids: jax.Array,
    trace_state: Xtructurable,
    trace_parent: jax.Array,
    lookback: int,
) -> jax.Array:
    if lookback <= 0:
        return jnp.ones(parent_trace_ids.shape, dtype=jnp.bool_)

    def _scan_fn(carry, _):
        trace_ids, blocked = carry
        valid = trace_ids != TRACE_INVALID
        safe_ids = jnp.where(valid, trace_ids, jnp.zeros_like(trace_ids))
        safe_ids_int = safe_ids.astype(jnp.int32)

        ancestor_states = trace_state[safe_ids_int]
        matches = batched_state_equal(candidate_states, ancestor_states)
        matches = jnp.logical_and(matches, valid)
        blocked = jnp.logical_or(blocked, matches)

        parent_ids = trace_parent[safe_ids_int]
        parent_ids = jnp.where(valid, parent_ids, TRACE_INVALID)
        return (parent_ids, blocked), None

    init_blocked = jnp.zeros(parent_trace_ids.shape, dtype=jnp.bool_)
    (_, blocked), _ = jax.lax.scan(
        _scan_fn,
        (parent_trace_ids, init_blocked),
        xs=None,
        length=lookback,
        # Inline the default short walk so the final unused parent read can be dropped.
        unroll=lookback <= 3,
    )
    return jnp.logical_not(blocked)


__all__ = [
    "ACTION_PAD",
    "BeamSearchResult",
    "build_beam_loop_condition",
    "finalize_beam_result",
    "select_beam",
    "TRACE_INVALID",
    "TRACE_INVALID_INT",
    "TRACE_INDEX_DTYPE",
    "non_backtracking_mask",
]
