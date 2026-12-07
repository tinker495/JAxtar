"""
JAxtar Bidirectional Search Base Module
This module implements the core data structures and utilities for bidirectional A*/Q* search.

Bidirectional search explores from both start and goal simultaneously, reducing
the search space from O(b^d) to approximately O(b^(d/2)) where b is the branching
factor and d is the solution depth.

Shared hash table design
-------------------------
Both directions store their states in a single, shared `HashTable`. A given state
therefore occupies the *same* slot index regardless of which direction inserted it.
Two per-slot boolean arrays, `seen_forward` and `seen_backward`, record which
direction has registered (committed a g-value / parent for) each slot.

This turns meeting detection into a pure array gather: after a direction inserts a
batch it already knows each state's shared slot, so "did the opposite frontier reach
this state?" is just `seen_opposite[slot]`, and the opposite g-value is
`opposite.cost[slot]`. No second hash-table probe is needed.
"""

from dataclasses import dataclass, replace
from typing import Annotated, Any, Callable, Generic

import jax
import jax.numpy as jnp
import xtructure.numpy as xnp
from puxle import Puzzle
from xtructure import FieldDescriptor, HashIdx, Xtructurable, base_dataclass

from JAxtar.annotate import ACTION_DTYPE, KEY_DTYPE
from JAxtar.expansion_trace import ExpansionTrace
from JAxtar.parent_chain import walk_parent_chain
from JAxtar.solution_trace import (
    SolutionTrace,
    action_pad_int,
)
from JAxtar.stars.common import (
    Current,
    Parent,
    SearchResult,
    SearchResultT,
    insert_focal_batches,
    insert_priority_queue_batches,
)
from JAxtar.stars.search_base_deferred import DeferredEdge, DeferredSearchResult
from JAxtar.stars.search_base_eager import EagerSearchResult


class MeetingPoint(Xtructurable):
    """
    Tracks the best known meeting point between forward and backward search frontiers.

    Both directions walk their independent parent chains from the same shared-table slot.

    Attributes:
        hashidx: Shared-table slot of the meeting state
        fwd_cost: g-value from start to meeting point (forward direction)
        bwd_cost: g-value from goal to meeting point (backward direction)
        total_cost: fwd_cost + bwd_cost (total path cost through this meeting point)
        found: Whether a valid meeting point has been discovered
    """

    hashidx: Annotated[HashIdx, FieldDescriptor.scalar(dtype=HashIdx)]
    fwd_cost: Annotated[jax.Array, FieldDescriptor.scalar(dtype=KEY_DTYPE)]
    bwd_cost: Annotated[jax.Array, FieldDescriptor.scalar(dtype=KEY_DTYPE)]
    total_cost: Annotated[jax.Array, FieldDescriptor.scalar(dtype=KEY_DTYPE)]
    found: Annotated[jax.Array, FieldDescriptor.scalar(dtype=jnp.bool_)]

    @property
    def fwd_hashidx(self) -> HashIdx:
        return self.hashidx

    @property
    def bwd_hashidx(self) -> HashIdx:
        return self.hashidx


@jax.tree_util.register_pytree_with_keys_class
@dataclass
class BiDirectionalSearchResult(Generic[SearchResultT]):
    """
    Container for bidirectional search state, holding both forward and backward
    SearchResult instances plus meeting point information.

    Both directions share a single hash table (`forward.hashtable is backward.hashtable`
    at loop boundaries); the `seen_*` arrays are indexed by that shared slot space and
    record per-direction registration.

    Both directions are one expansion family (`SearchResultT`), built with the same
    state class and `max_nodes` by `build_bi_search_result`.

    Attributes:
        forward: SearchResult for start -> goal direction
        backward: SearchResult for goal -> start direction
        action_size: Number of actions available (static)
        meeting: Best known meeting point between frontiers
        seen_forward: Per-slot mask of states registered by the forward direction
        seen_backward: Per-slot mask of states registered by the backward direction
    """

    forward: SearchResultT
    backward: SearchResultT
    meeting: MeetingPoint
    seen_forward: jax.Array
    seen_backward: jax.Array

    def tree_flatten_with_keys(self):
        # JAX flattens repeated Python references as separate operands and outputs.
        # Omit the backward copy only when the two directions actually share it.
        # Independently constructed directions keep their respective tables.
        shared = self.forward.hashtable is self.backward.hashtable
        backward = replace(self.backward, hashtable=None) if shared else self.backward
        key = jax.tree_util.GetAttrKey
        return (
            (key("forward"), self.forward),
            (key("backward"), backward),
            (key("meeting"), self.meeting),
            (key("seen_forward"), self.seen_forward),
            (key("seen_backward"), self.seen_backward),
        ), shared

    @classmethod
    def tree_unflatten(cls, shared, children):
        forward, backward, meeting, seen_forward, seen_backward = children
        return cls(
            forward=forward,
            backward=replace(backward, hashtable=forward.hashtable) if shared else backward,
            meeting=meeting,
            seen_forward=seen_forward,
            seen_backward=seen_backward,
        )

    def replace(self, **changes):
        return replace(self, **changes)

    def set_direction(self, updated: SearchResultT, *, is_forward: bool) -> None:
        """Commit a direction and share its latest table with the opposite frontier."""
        if is_forward:
            self.forward = updated
            self.backward.hashtable = updated.hashtable
        else:
            self.backward = updated
            self.forward.hashtable = updated.hashtable

    @property
    def action_size(self) -> int:
        return self.forward.action_size

    @property
    def forward_capacity(self) -> int:
        return self.forward.capacity

    @property
    def backward_capacity(self) -> int:
        return self.backward.capacity

    @property
    def batch_size(self) -> int:
        return self.forward.batch_size

    @property
    def solved(self) -> jax.Array:
        return self.meeting.found

    @property
    def solved_cost(self) -> jax.Array:
        return self.meeting.total_cost

    @property
    def generated_size(self) -> jax.Array:
        """States generated across both directions.

        Forward and backward share one hash table, so it already covers the union of
        states from both frontiers (`forward.generated_size` equals
        `backward.generated_size`).
        """
        return self.forward.generated_size

    def to_expansion_trace(self) -> ExpansionTrace | None:
        """This family records no per-node expansion order; adapters skip expansion analysis."""
        return None

    def to_solution_trace(
        self,
        *,
        puzzle: Puzzle | None = None,
    ) -> SolutionTrace:
        """Return the host-side solution trace for CLI/evaluation adapters."""
        if not bool(jax.device_get(self.meeting.found)):
            return SolutionTrace.unsolved()

        action_pad = action_pad_int(ACTION_DTYPE)
        actions, states, _, _ = _bidirectional_path_parts(self)
        if not states:
            return SolutionTrace.from_raw(
                solved=True,
                raw_actions=(),
                action_pad=action_pad,
            )

        return SolutionTrace.from_raw(
            solved=True,
            raw_actions=actions,
            action_pad=action_pad,
            states=tuple(states),
            dists=None,
        )


def build_bi_search_result(
    build: Callable[[int], SearchResultT],
    forward_min_pop: int,
    backward_min_pop: int,
) -> BiDirectionalSearchResult[SearchResultT]:
    """
    Builds both directions with one family builder and pairs them into a
    BiDirectionalSearchResult backed by a single shared hash table.

    NOTE: This helper is JAX-traceable and can be called inside a jitted
    `init_loop_state(...)` (mirroring `JAxtar.stars` patterns). Keep in mind it
    allocates full search buffers sized by `max_nodes`.

    Args:
        build: Builds one direction's search result from its `min_pop`; both directions
            therefore share the family, state class and `max_nodes` budget
        forward_min_pop: `min_pop` of the start -> goal direction
        backward_min_pop: `min_pop` of the goal -> start direction

    Returns:
        BiDirectionalSearchResult with initialized data structures
    """
    forward = build(forward_min_pop)
    backward = build(backward_min_pop)
    # Share ONE hash table between both directions so a state maps to a single slot
    # index across the whole search. Backward's own table (same seed/geometry) is
    # discarded; its cost/dist/parent buffers stay valid because they are sized by the
    # identical table geometry.
    backward.hashtable = forward.hashtable

    seen_shape = forward.hashtable.table.shape
    seen_forward = jnp.zeros(seen_shape, dtype=jnp.bool_)
    seen_backward = jnp.zeros(seen_shape, dtype=jnp.bool_)

    meeting = MeetingPoint(
        hashidx=HashIdx.default(()),
        fwd_cost=jnp.array(jnp.inf, dtype=KEY_DTYPE),
        bwd_cost=jnp.array(jnp.inf, dtype=KEY_DTYPE),
        total_cost=jnp.array(jnp.inf, dtype=KEY_DTYPE),
        found=jnp.array(False),
    )

    return BiDirectionalSearchResult(
        forward=forward,
        backward=backward,
        meeting=meeting,
        seen_forward=seen_forward,
        seen_backward=seen_backward,
    )


@base_dataclass
class BiLoopState:
    """
    Loop state for bidirectional search, carrying state for both directions.

    This is the main state object passed through the jax.lax.while_loop for
    bidirectional search algorithms.

    Attributes:
        bi_result: BiDirectionalSearchResult containing both search trees
        solve_config: Puzzle solve configuration (for forward search)
        inverse_solveconfig: Puzzle solve configuration (for backward search)
        params_forward: Heuristic/Q-function parameters for forward direction
        params_backward: Heuristic/Q-function parameters for backward direction
        current_forward: Current batch of nodes being processed (forward)
        current_backward: Current batch of nodes being processed (backward)
        filled_forward: Boolean mask for valid entries in forward batch
        filled_backward: Boolean mask for valid entries in backward batch
    """

    bi_result: BiDirectionalSearchResult[EagerSearchResult]
    solve_config: Puzzle.SolveConfig
    inverse_solveconfig: Puzzle.SolveConfig
    params_forward: Any
    params_backward: Any
    current_forward: Current
    current_backward: Current
    filled_forward: jax.Array
    filled_backward: jax.Array


@base_dataclass
class BiLoopStateWithStates:
    """
    Loop state for bidirectional search that also carries materialized states.

    Used for deferred variants where states are computed during pop and should
    be retained to avoid redundant hash table lookups.

    Attributes:
        bi_result: BiDirectionalSearchResult containing both search trees
        solve_config: Puzzle solve configuration (for forward search)
        inverse_solveconfig: Puzzle solve configuration (for backward search)
        params_forward: Heuristic/Q-function parameters for forward direction
        params_backward: Heuristic/Q-function parameters for backward direction
        current_forward: Current batch indices/costs (forward)
        current_backward: Current batch indices/costs (backward)
        states_forward: Materialized states for forward batch
        states_backward: Materialized states for backward batch
        filled_forward: Boolean mask for valid entries in forward batch
        filled_backward: Boolean mask for valid entries in backward batch
    """

    bi_result: BiDirectionalSearchResult[DeferredSearchResult]
    solve_config: Puzzle.SolveConfig
    inverse_solveconfig: Puzzle.SolveConfig
    params_forward: Any
    params_backward: Any
    current_forward: Current
    current_backward: Current
    states_forward: Puzzle.State
    states_backward: Puzzle.State
    filled_forward: jax.Array
    filled_backward: jax.Array


def detect_meeting(
    bi_result: BiDirectionalSearchResult,
    hashidxs: HashIdx,
    mask: jax.Array,
    this_costs: jax.Array,
    is_forward: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Detect frontier meetings using the shared table + per-direction seen flags.

    `hashidxs` are shared-table slots for states this direction just registered. A
    state is a meeting point iff the opposite direction has also registered its slot,
    so the check and the opposite g-value are direct array gathers — no hash probe.

    Returns:
        found_mask: True where `mask` and the opposite frontier has registered the slot
        opposite_costs: opposite-direction g-values at those slots
        total_costs: this_costs + opposite_costs
    """
    slots = hashidxs.index
    if is_forward:
        seen_opposite = bi_result.seen_backward
        opposite_cost = bi_result.backward.cost
    else:
        seen_opposite = bi_result.seen_forward
        opposite_cost = bi_result.forward.cost

    found_mask = jnp.logical_and(mask, seen_opposite[slots])
    opposite_costs = opposite_cost[slots]
    total_costs = (this_costs + opposite_costs).astype(KEY_DTYPE)
    return found_mask, opposite_costs, total_costs


def register_seen(
    bi_result: BiDirectionalSearchResult,
    hashidxs: HashIdx,
    mask: jax.Array,
    is_forward: bool,
) -> BiDirectionalSearchResult:
    """Mark the given shared slots as registered in this direction (monotone OR)."""
    slots = hashidxs.index
    if is_forward:
        bi_result.seen_forward = bi_result.seen_forward.at[slots].max(mask)
    else:
        bi_result.seen_backward = bi_result.seen_backward.at[slots].max(mask)
    return bi_result


def update_meeting_point(
    meeting: MeetingPoint,
    found_mask: jax.Array,
    hashidxs: HashIdx,
    this_costs: jax.Array,
    opposite_costs: jax.Array,
    total_costs: jax.Array,
    is_forward: bool,
) -> MeetingPoint:
    """
    Update the meeting point if a better path is found.

    Args:
        meeting: Current best meeting point
        found_mask: Mask indicating which candidates intersect the opposite frontier
        hashidxs: Shared-table slots of the candidate states
        this_costs: g-values from the current direction
        opposite_costs: g-values from the opposite direction
        total_costs: this_costs + opposite_costs
        is_forward: True if this direction is forward, False if backward

    Returns:
        Updated MeetingPoint with the best known meeting point
    """
    # Pick the cheapest genuine intersection. Rank found candidates strictly below every
    # non-found slot (which sit at +inf), clipping so that a found candidate whose summed
    # cost overflowed KEY_DTYPE (float16, max ~65504) to +inf still outranks non-found —
    # otherwise argmin over all-+inf could land on a non-meeting slot.
    rank = jnp.where(found_mask, jnp.minimum(total_costs.astype(jnp.float32), 1e30), jnp.inf)
    best_new_idx = jnp.argmin(rank)
    best_new_cost = jnp.where(found_mask, total_costs, jnp.inf)[best_new_idx]

    any_found = found_mask.any()
    # Always record the FIRST genuine meeting, even if its summed cost overflowed float16
    # to +inf (initial meeting.total_cost is also +inf, so a strict `<` would reject it
    # and leave `found=True` pointing at the build-time sentinel slot). Afterwards, only
    # replace the recorded meeting when a strictly cheaper one appears.
    first_meeting = jnp.logical_and(any_found, jnp.logical_not(meeting.found))
    strictly_better = jnp.logical_and(any_found, best_new_cost < meeting.total_cost)
    record = jnp.logical_or(first_meeting, strictly_better)

    best_hashidx = hashidxs[best_new_idx]
    this_best = this_costs[best_new_idx].astype(KEY_DTYPE)
    opposite_best = opposite_costs[best_new_idx].astype(KEY_DTYPE)
    if is_forward:
        new_fwd_cost, new_bwd_cost = this_best, opposite_best
    else:
        new_fwd_cost, new_bwd_cost = opposite_best, this_best

    candidate = MeetingPoint(
        hashidx=best_hashidx,
        fwd_cost=new_fwd_cost,
        bwd_cost=new_bwd_cost,
        total_cost=best_new_cost.astype(KEY_DTYPE),
        found=jnp.array(True),
    )
    return xnp.where(record, candidate, meeting)


def stamp_bi_solved_from_meeting(
    bi_result: BiDirectionalSearchResult,
) -> BiDirectionalSearchResult:
    """Stamp solved fields (`solved`, `solved_idx`) from `bi_result.meeting`.

    With a shared table the meeting always carries valid slots in both directions
    (both frontiers committed the state), so no materialization step is needed.
    """

    found = bi_result.meeting.found
    bi_result.forward.solved = found
    bi_result.forward.solved_idx = Current(
        hashidx=bi_result.meeting.hashidx,
        cost=bi_result.meeting.fwd_cost,
    )
    bi_result.backward.solved = found
    bi_result.backward.solved_idx = Current(
        hashidx=bi_result.meeting.hashidx,
        cost=bi_result.meeting.bwd_cost,
    )
    return bi_result


def bi_termination_condition(
    bi_result: BiDirectionalSearchResult,
    fwd_min_f: jax.Array,
    bwd_min_f: jax.Array,
    cost_weight: float = 1.0,
    terminate_on_first_solution: bool = True,
) -> jax.Array:
    """
    Check the termination condition for bidirectional search.

    The search can terminate optimally when the weighted meeting point cost
    is <= both minimum f-values. This ensures:
    1. Any unexpanded forward state has f_fwd >= weighted_meeting_cost
    2. Any unexpanded backward state has f_bwd >= weighted_meeting_cost
    3. Therefore, no unexpanded path can have cost < meeting_cost

    Note: For optimal guarantees, cost_weight should be 1.0 or very close to it.
    With cost_weight < 1.0, the search is more greedy and may not find optimal.

    Args:
        bi_result: Current bidirectional search result
        fwd_min_f: Minimum f-value (cost_weight * g + h) in forward direction
        bwd_min_f: Minimum f-value (cost_weight * g + h) in backward direction
        cost_weight: Weight for path cost, must match PQ ordering
        terminate_on_first_solution: If True, terminate as soon as any path is found

    Returns:
        Boolean indicating whether the search should terminate
    """
    if terminate_on_first_solution:
        return bi_result.meeting.found

    # Best known path through meeting point (weighted for comparison with PQ keys)
    meeting_cost_weighted = cost_weight * bi_result.meeting.total_cost

    # Terminate when weighted meeting cost <= both min f-values
    # This proves no unexplored path can be better
    fwd_done = meeting_cost_weighted <= fwd_min_f
    bwd_done = meeting_cost_weighted <= bwd_min_f

    # Also need a meeting point to have been found
    optimal_found = jnp.logical_and(
        bi_result.meeting.found,
        jnp.logical_and(fwd_done, bwd_done),
    )

    return optimal_found


def get_min_f_value(
    sr: SearchResult,
    current: Current,
    filled: jax.Array,
    cost_weight: float = 1.0,
) -> jax.Array:
    """Get the minimum f-value from the current batch.

    For bidirectional search, we need a per-direction lower bound consistent with
    the priority queue ordering. This function assumes the PQ key is of the form:

        f = cost_weight * g + dist

    where:
    - `g` is `Current.cost` (the path cost stored in the hashtable for the popped state).
    - `dist` is `sr.get_dist(current.hashidx)`.

    Important contract: `dist` must be in the same units as `g` and must be the
    *same quantity* that was used to order the PQ for this algorithm.
    - A*/A* variants: dist is typically the heuristic h(state).
    - Q* deferred variants: `SearchResult` stores a heuristic-like value for popped
      states (commonly h(state) = Q(parent, action) - step_cost(parent->state)).

    Args:
        sr: SearchResult containing cost and dist arrays
        current: Current batch of nodes
        filled: Boolean mask for valid entries
        cost_weight: Weight for path cost (must match PQ ordering)

    Returns:
        Minimum f-value among valid entries
    """
    # Get g-values and h-values (or Q-values) for current batch
    costs = current.cost  # g-values
    dists = sr.get_dist(current.hashidx)  # h-values or Q-values

    # f = cost_weight * g + h (matches PQ ordering)
    f_values = cost_weight * costs + dists

    # Mask out invalid entries
    f_values = jnp.where(filled, f_values, jnp.inf)
    batch_min_f = jnp.min(f_values)
    if sr.fixed_batch_pop:
        return batch_min_f

    # In focal mode, OPEN is keyed by unweighted f = g + h and FOCAL by weighted f_w.
    # Bound unexpanded weighted f_w from below across current, FOCAL, and OPEN so
    # terminate_on_first_solution=False never terminates early while better states wait.
    assert sr.focal_queue is not None
    focal_min_f = sr.focal_queue.min_key.astype(jnp.float32)
    open_min_f = sr.priority_queue.min_key.astype(jnp.float32) * min(float(cost_weight), 1.0)
    return jnp.minimum(batch_min_f.astype(jnp.float32), jnp.minimum(focal_min_f, open_min_f))


def common_bi_loop_condition(
    bi_result: BiDirectionalSearchResult,
    filled_forward: jax.Array,
    filled_backward: jax.Array,
    current_forward: Current,
    current_backward: Current,
    cost_weight: float,
    terminate_on_first_solution: bool,
) -> jax.Array:
    """
    Common loop condition for bidirectional search.

    Continues while:
    1. At least one direction can still expand nodes (has frontier AND hashtable capacity)
    2. Termination condition not met (lower_bound < upper_bound)
    """
    # Check if queues have nodes
    fwd_has_nodes = filled_forward.any()
    bwd_has_nodes = filled_backward.any()

    # Check shared hash table capacity. Both directions share one table, so
    # `hashtable.size` is the shared total; when it is full neither can insert more.
    table_not_full = bi_result.forward.hashtable.size < bi_result.forward.capacity
    has_work = table_not_full & (fwd_has_nodes | bwd_has_nodes)

    # Check termination condition
    fwd_min_f = get_min_f_value(bi_result.forward, current_forward, filled_forward, cost_weight)
    bwd_min_f = get_min_f_value(bi_result.backward, current_backward, filled_backward, cost_weight)

    should_terminate = bi_termination_condition(
        bi_result, fwd_min_f, bwd_min_f, cost_weight, terminate_on_first_solution
    )

    return jnp.logical_and(has_work, ~should_terminate)


def initialize_bi_loop_common(
    bi_result: BiDirectionalSearchResult,
    puzzle: Puzzle,
    solve_config: Puzzle.SolveConfig,
    start: Puzzle.State,
) -> tuple[jax.Array, Current, Puzzle.State, jax.Array, Current, Puzzle.State]:
    """
    Common initialization logic for bidirectional search loop state.
    Initializes forward (from start) and backward (from goal) frontiers in the
    shared hash table and marks each root as registered in its direction.

    Returns:
       (fwd_filled, fwd_current, fwd_states, bwd_filled, bwd_current, bwd_states)
    """
    sr_batch_size = bi_result.batch_size

    # Insert both roots into the same table before assigning it to the frontiers.
    table, _, fwd_hash_idx = bi_result.forward.hashtable.insert(start)
    bi_result.forward.cost = bi_result.forward.cost.at[fwd_hash_idx.index].set(0)

    goal = puzzle.solve_config_to_state_transform(solve_config, key=jax.random.PRNGKey(0))
    table, _, bwd_hash_idx = table.insert(goal)
    bi_result.forward.hashtable = bi_result.backward.hashtable = table
    bi_result.backward.cost = bi_result.backward.cost.at[bwd_hash_idx.index].set(0)

    # Register roots in their respective directions.
    bi_result.seen_forward = bi_result.seen_forward.at[fwd_hash_idx.index].set(True)
    bi_result.seen_backward = bi_result.seen_backward.at[bwd_hash_idx.index].set(True)

    fwd_hash_idxs = xnp.pad(fwd_hash_idx, (0, sr_batch_size - 1))
    # Safety parity with `JAxtar.stars.search_base_eager.init_eager_loop_state`:
    # pad non-filled entries with +inf so an accidental read cannot produce work.
    fwd_costs = jnp.full((sr_batch_size,), jnp.inf, dtype=KEY_DTYPE).at[0].set(0)
    fwd_states = xnp.pad(start, (0, sr_batch_size - 1))
    fwd_filled = jnp.zeros(sr_batch_size, dtype=jnp.bool_).at[0].set(True)
    fwd_current = Current(hashidx=fwd_hash_idxs, cost=fwd_costs)

    bwd_hash_idxs = xnp.pad(bwd_hash_idx, (0, sr_batch_size - 1))
    bwd_costs = jnp.full((sr_batch_size,), jnp.inf, dtype=KEY_DTYPE).at[0].set(0)
    bwd_states = xnp.pad(goal, (0, sr_batch_size - 1))
    bwd_filled = jnp.zeros(sr_batch_size, dtype=jnp.bool_).at[0].set(True)
    bwd_current = Current(hashidx=bwd_hash_idxs, cost=bwd_costs)

    # start == goal ⟹ both roots land in the same shared slot.
    is_same = fwd_hash_idx.index == bwd_hash_idx.index

    bi_result.meeting = jax.lax.cond(
        is_same,
        lambda _: MeetingPoint(
            hashidx=fwd_hash_idx,
            fwd_cost=jnp.array(0.0, dtype=KEY_DTYPE),
            bwd_cost=jnp.array(0.0, dtype=KEY_DTYPE),
            total_cost=jnp.array(0.0, dtype=KEY_DTYPE),
            found=jnp.array(True),
        ),
        lambda _: bi_result.meeting,
        None,
    )

    return fwd_filled, fwd_current, fwd_states, bwd_filled, bwd_current, bwd_states


def _bidirectional_path_parts(
    bi_result: BiDirectionalSearchResult,
) -> tuple[list[int], list[Puzzle.State], list[int], list[int]]:
    """Read actions, states and per-direction indices after a confirmed meeting."""

    def _walk(sr: SearchResult, target: HashIdx) -> tuple[list[int], list[int]]:
        max_steps = max(1, int(jax.device_get(sr.hashtable.size)) + 1)
        return walk_parent_chain(
            sr.parent,
            int(jax.device_get(target.index)),
            max_steps,
        )

    # Forward half: start -> meeting. walk_parent_chain returns target-to-root
    # order, so reverse to get root-to-target ordering for the merged path.
    fwd_t2r_indices, fwd_t2r_actions = _walk(bi_result.forward, bi_result.meeting.hashidx)
    fwd_indices = list(reversed(fwd_t2r_indices))
    fwd_actions = list(reversed(fwd_t2r_actions))
    fwd_states = [bi_result.forward.hashtable[HashIdx(index=jnp.uint32(i))] for i in fwd_indices]

    # Backward half: meeting -> goal (follow parent pointers toward the backward root).
    # Contract (puxle convention): the i-th inverse neighbour is a predecessor state from which
    # applying *forward* action i reaches the current state.
    # With that convention, the stored actions are already forward actions (no inversion needed).
    # If a puzzle violates this convention, reconstructed action sequences will be incorrect.
    bwd_indices, bwd_actions = _walk(bi_result.backward, bi_result.meeting.hashidx)
    bwd_states = [
        bi_result.backward.hashtable[HashIdx(index=jnp.uint32(i))] for i in bwd_indices[1:]
    ]

    return fwd_actions + bwd_actions, fwd_states + bwd_states, fwd_indices, bwd_indices


def reconstruct_bidirectional_path(
    bi_result: BiDirectionalSearchResult,
    puzzle: Puzzle,
) -> list[tuple[int, Puzzle.State, float]]:
    """
    Reconstruct the full path from start to goal using the meeting point.

    The return value is a sequence of (action, state, cost) triples along the
    solution, where `cost` is the path cost (g-value) measured from the start
    state. The first element corresponds to the start state and uses
    action = -1. For i >= 1, `action` is the forward action taken to reach
    `state` from the previous state.

    Args:
        bi_result: BiDirectionalSearchResult from bidirectional search
        puzzle: Puzzle instance

    Returns:
        List of (action, state, cost) triples from start to goal.
    """
    if not bi_result.meeting.found:
        return []

    actions, states, fwd_indices, bwd_indices = _bidirectional_path_parts(bi_result)

    # g-from-start for every node: the forward half reads its own cost table;
    # the backward table stores g-from-goal, converted through the meeting
    # point as cost(s) = g_fwd(meet) + g_bwd(meet) - g_bwd(s).
    fwd_g = [float(v) for v in jax.device_get(bi_result.forward.cost[jnp.array(fwd_indices)])]
    bwd_g = [float(v) for v in jax.device_get(bi_result.backward.cost[jnp.array(bwd_indices)])]
    costs = fwd_g + [fwd_g[-1] + (bwd_g[0] - g) for g in bwd_g[1:]]

    if len(states) == 0:
        return []

    path: list[tuple[int, Puzzle.State, float]] = [(-1, states[0], costs[0])]
    for a, s, c in zip(actions, states[1:], costs[1:]):
        path.append((int(a), s, float(c)))
    return path


def build_bi_deferred_expand_direction(
    puzzle: Puzzle,
    cost_weight: float,
    look_ahead_pruning: bool,
    eval_fn: Any,
    *,
    is_forward: bool,
    use_heuristic_in_pop: bool,
):
    """
    Builds the generalized bidirectional deferred expansion logic.
    This acts as a high-order function replacing _expand_direction_deferred and _expand_direction_q.

    Deferred callback contract:
        Stars-parity contract:

        `eval_fn(puzzle, search_result, solve_config, params, states, costs, filled_tiles, filled,`
        `        look_ahead_pruning, cost_weight) -> (neighbour_keys, unweighted_keys, dists, optimal_mask)`

        - neighbour_keys: (action_size, batch), KEY_DTYPE
        - unweighted_keys: (action_size, batch), KEY_DTYPE
        - dists: (action_size, batch), KEY_DTYPE
        - optimal_mask: (action_size, batch), bool

        The bidirectional helper owns only orchestration:
        PQ insertion -> pop_full_with_actions -> post-pop meeting detection.
    """
    action_size = puzzle.action_size

    def _expand_direction(
        bi_result: BiDirectionalSearchResult[DeferredSearchResult],
        solve_config: Puzzle.SolveConfig,
        inverse_solveconfig: Puzzle.SolveConfig,
        params: Any,
        current: Current,
        states: Puzzle.State,
        filled: jax.Array,
    ) -> tuple[BiDirectionalSearchResult[DeferredSearchResult], Current, Puzzle.State, jax.Array]:
        if is_forward:
            search_result = bi_result.forward
            current_solve_config = solve_config
        else:
            search_result = bi_result.backward
            current_solve_config = inverse_solveconfig

        sr_batch_size = search_result.batch_size
        flat_size = action_size * sr_batch_size

        cost = current.cost
        hash_idx = current.hashidx

        idx_tiles = xnp.tile(hash_idx, (action_size, 1))
        action = jnp.tile(
            jnp.arange(action_size, dtype=ACTION_DTYPE)[:, jnp.newaxis],
            (1, sr_batch_size),
        )
        costs = jnp.tile(cost[jnp.newaxis, :], (action_size, 1))
        filled_tiles = jnp.tile(filled[jnp.newaxis, :], (action_size, 1))

        # Step 1: Evaluation Callback (algorithm-owned pruning/unique/optimal_mask)
        neighbour_keys, unweighted_keys, dists, optimal_mask = eval_fn(
            puzzle,
            search_result,
            current_solve_config,
            params,
            states,
            costs,
            filled_tiles,
            filled,
            look_ahead_pruning,
            cost_weight,
        )

        # Step 2: Priority Queue Insertion
        vals_matrix = DeferredEdge(
            parent=Parent(hashidx=idx_tiles, action=action),
            dist=dists,
        )
        if search_result.fixed_batch_pop:
            flattened_vals = vals_matrix.flatten()
            flattened_keys = neighbour_keys.flatten()
            flattened_optimal_mask = optimal_mask.flatten()
            flattened_neighbour_keys = jnp.where(flattened_optimal_mask, flattened_keys, jnp.inf)

            sorted_key, sorted_idx = jax.lax.sort_key_val(
                flattened_neighbour_keys, jnp.arange(flat_size)
            )
            sorted_vals = flattened_vals[sorted_idx]
            sorted_optimal_mask = flattened_optimal_mask[sorted_idx]

            neighbour_keys_reshaped = sorted_key.reshape(action_size, sr_batch_size)
            vals_reshaped = sorted_vals.reshape((action_size, sr_batch_size))
            optimal_mask_reshaped = sorted_optimal_mask.reshape(action_size, sr_batch_size)

            search_result = insert_priority_queue_batches(
                search_result,
                neighbour_keys_reshaped,
                vals_reshaped,
                optimal_mask_reshaped,
                presorted=True,
            )
        else:
            search_result = insert_focal_batches(
                search_result,
                neighbour_keys,
                unweighted_keys,
                vals_matrix,
                optimal_mask,
            )

        # Step 3: Pop and commit into the shared hash table. The returned hashidxs are
        # shared-table slots, so meeting detection needs no extra hash probe.
        search_result, new_current, new_states, new_filled = search_result.pop_full_with_actions(
            puzzle=puzzle,
            solve_config=current_solve_config,
            use_heuristic=use_heuristic_in_pop,
            is_backward=not is_forward,
        )

        bi_result.set_direction(search_result, is_forward=is_forward)

        found_mask, opposite_costs, total_costs = detect_meeting(
            bi_result,
            new_current.hashidx,
            new_filled,
            new_current.cost,
            is_forward,
        )

        bi_result.meeting = update_meeting_point(
            bi_result.meeting,
            found_mask,
            new_current.hashidx,
            new_current.cost,
            opposite_costs,
            total_costs,
            is_forward,
        )

        bi_result = register_seen(bi_result, new_current.hashidx, new_filled, is_forward)

        return bi_result, new_current, new_states, new_filled

    return _expand_direction
