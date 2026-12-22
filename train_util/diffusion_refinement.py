"""Exact goal-ball anchors and Cayley relative-subword shortening for diffusion labels."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import xtructure.numpy as xnp
from puxle import Puzzle
from xtructure import HashTable, Xtructurable

_BFS_PARENT_CHUNK = 2**14
_SUBWORD_BALL_MAX_STATES = 2**20


@partial(
    jax.tree_util.register_dataclass,
    data_fields=("table", "distances"),
    meta_fields=("max_depth", "canonicalized", "num_states"),
)
@dataclass(frozen=True)
class BFSBallAnchor:
    """Exact distances from one goal to every state within ``max_depth`` moves.

    ``distances`` is aligned with the flat slots of ``table`` and is ``inf`` in empty slots.
    """

    table: HashTable
    distances: jax.Array
    max_depth: int
    canonicalized: bool
    num_states: int


def build_exact_bfs_ball(
    puzzle: Puzzle,
    solve_config: Xtructurable,
    max_depth: int,
    *,
    max_states: int,
    canonicalize: bool = False,
) -> BFSBallAnchor:
    """Enumerate every state reachable from the goal in at most ``max_depth`` moves.

    Breadth-first order is exact only when all moves cost the same, so mixed costs raise
    ``ValueError``. So does a ball larger than ``max_states``: a truncated shell would
    silently turn missing states into wrong distances.
    """
    if canonicalize:
        raise NotImplementedError("Puzzles do not define symmetry canonicalization yet")
    if max_depth < 0:
        raise ValueError(f"max_depth must be non-negative, got {max_depth}")
    if max_states < 1:
        raise ValueError(f"max_states must be positive, got {max_states}")

    @jax.jit
    def expand(
        seen: HashTable, parents: Xtructurable, filled: jax.Array
    ) -> tuple[Xtructurable, jax.Array, jax.Array, jax.Array]:
        neighbours, costs = puzzle.batched_get_neighbours(solve_config, parents, filleds=filled)
        neighbours, costs = neighbours.flatten(), costs.flatten()
        valid = jnp.isfinite(costs)
        representative = xnp.unique_mask(neighbours, filled=valid, exact=True)
        _, found = seen.lookup_parallel(neighbours, representative, assume_unique=True)
        fresh, count = xnp.compact(neighbours, representative & ~found)
        min_cost = jnp.min(costs)
        max_cost = jnp.max(jnp.where(valid, costs, -jnp.inf))
        return fresh, count, min_cost, max_cost

    @jax.jit
    def insert(table: HashTable, states: Xtructurable, filled: jax.Array):
        table, _, _, slots = table.parallel_insert(states, filled, assume_unique=True)
        return table, slots.index

    goal = puzzle.solve_config_to_state_transform(solve_config)[jnp.newaxis]
    seen = HashTable.build(puzzle.State, 0, max_states)
    seen, _ = insert(seen, goal, jnp.ones((1,), dtype=jnp.bool_))
    layers = [goal]
    num_states = 1
    move_cost: float | None = None
    for depth in range(1, max_depth + 1):
        fresh_chunks = []
        for parents, filled in _padded_chunks(layers[-1], _BFS_PARENT_CHUNK):
            fresh, count, min_cost, max_cost = expand(seen, parents, filled)
            fresh_count, low, high = (x.item() for x in jax.device_get((count, min_cost, max_cost)))
            if np.isfinite(low):
                if low <= 0.0 or low != high or move_cost not in (None, low):
                    raise ValueError("An exact BFS ball requires one positive cost for all moves")
                move_cost = low
            num_states += fresh_count
            if num_states > max_states:
                raise ValueError(
                    f"BFS ball of depth {max_depth} exceeds max_states={max_states} at depth {depth}"
                )
            if fresh_count:
                seen, _ = insert(seen, fresh, jnp.arange(fresh.shape[0]) < fresh_count)
                fresh_chunks.append(fresh[:fresh_count])
        if not fresh_chunks:
            break
        layers.append(xnp.concatenate(fresh_chunks))
    del seen

    # Size the retained table by the ball, not by the caller's safety limit.
    table = HashTable.build(puzzle.State, 0, num_states)
    distances = jnp.full(table.shape, jnp.inf, dtype=jnp.float32)
    for depth, layer in enumerate(layers):
        for states, filled in _padded_chunks(layer, _BFS_PARENT_CHUNK):
            table, slots = insert(table, states, filled)
            distances = xnp.update_on_condition(
                distances, slots, filled, depth * (move_cost or 0.0), unique_indices=True
            )
    if int(table.size) != num_states:
        raise RuntimeError(f"BFS ball stored {int(table.size)} of {num_states} states")
    return BFSBallAnchor(
        table=table,
        distances=distances,
        max_depth=max_depth,
        canonicalized=False,
        num_states=num_states,
    )


def _padded_chunks(states: Xtructurable, size: int):
    """Yield fixed-width slices so every chunk reuses one compiled shape."""
    total = states.shape[0]
    for start in range(0, total, size):
        rows = jnp.arange(start, start + size)
        yield states[jnp.minimum(rows, total - 1)], rows < total


def require_group_identity_config(puzzle: Puzzle) -> Xtructurable:
    """Return the config whose goal is the puzzle's group identity, or raise ``ValueError``."""
    identity_config = puzzle.group_identity_config
    if identity_config is None:
        raise ValueError(
            f"{type(puzzle).__name__} is not a left-invariant group; "
            "relative subwords have no start-independent distance"
        )
    return identity_config


def shorten_trajectory_relative_subwords(
    puzzle: Puzzle,
    anchor: BFSBallAnchor,
    actions: jax.Array,
    *,
    max_window: int = 10,
) -> jax.Array:
    """Return shortened costs to the first node of each trajectory.

    ``actions[:, j]`` moves node ``j + 1`` to node ``j``, so node 0 is the walk's target and
    the result ``[trajectories, moves]`` holds the costs of nodes ``1..moves``. In a
    left-invariant group the distance across a subword is the anchor's distance to that
    subword applied to the identity, whatever the actual states or per-trajectory goals are.
    Every subword of up to ``max_window`` moves whose anchor distance beats its walked cost
    becomes a shortcut edge, and a shortest-path pass combines the edges.

    ``anchor`` must be built from ``puzzle.group_identity_config``.
    """
    identity_config = require_group_identity_config(puzzle)
    num_trajectories, num_moves = actions.shape
    if num_moves == 0:
        return jnp.zeros(actions.shape, dtype=jnp.float32)

    columns = jnp.arange(num_moves)
    identity = puzzle.solve_config_to_state_transform(identity_config)
    start = jax.tree.map(lambda leaf: jnp.broadcast_to(leaf, (actions.size, *leaf.shape)), identity)

    def extend_subword(
        carry: tuple[Xtructurable, jax.Array], offset: jax.Array
    ) -> tuple[tuple[Xtructurable, jax.Array], jax.Array]:
        # Column j extends its subword by the move leaving node j + 1 - offset. Subwords
        # that would pass node 0 are blocked, which makes their cost infinite.
        states, walked = carry
        inside = jnp.broadcast_to(columns >= offset, actions.shape).reshape(-1)
        states, step_costs = puzzle.batched_get_actions(
            identity_config, states, jnp.roll(actions, offset, axis=1).reshape(-1), inside
        )
        walked = walked + step_costs
        slots, found = anchor.table.lookup_parallel(states, inside)
        shortcut = jnp.where(found, anchor.distances[slots.index], jnp.inf)
        return (states, walked), jnp.minimum(walked, shortcut)

    _, edges = jax.lax.scan(
        extend_subword,
        (start, jnp.zeros((actions.size,), dtype=jnp.float32)),
        jnp.arange(min(max_window, num_moves)),
    )
    edges = edges.reshape((-1, num_trajectories, num_moves))

    def relax_node(recent: jax.Array, node_edges: jax.Array) -> tuple[jax.Array, jax.Array]:
        # recent[k] is the final cost of the node k + 1 moves closer to the target.
        cost = jnp.min(recent + node_edges, axis=0)
        return jnp.concatenate([cost[jnp.newaxis], recent[:-1]]), cost

    initial = jnp.full(edges.shape[:2], jnp.inf, dtype=jnp.float32).at[0].set(0.0)
    _, costs = jax.lax.scan(relax_node, initial, jnp.moveaxis(edges, 2, 0))
    return costs.T


def build_subword_shortener(
    puzzle: Puzzle, radius: int, window: int
) -> Callable[[jax.Array], jax.Array] | None:
    """Build the goal ball once and return a shortener over ``[trajectories, moves]`` actions.

    Radius 0 disables shortening and returns ``None``.
    """
    if radius == 0:
        return None
    solve_config = puzzle.get_solve_config(jax.random.PRNGKey(0))
    anchor = build_exact_bfs_ball(puzzle, solve_config, radius, max_states=_SUBWORD_BALL_MAX_STATES)
    return partial(
        shorten_trajectory_relative_subwords, puzzle, solve_config, anchor, max_window=window
    )


def subword_shortening_metrics(
    raw_costs: jax.Array, shortened_costs: jax.Array | None
) -> dict[str, jax.Array]:
    """Summarize how far shortening lowered the values diffusion starts from."""
    if shortened_costs is None:
        return {}
    reduction = raw_costs.reshape((-1,)) - shortened_costs
    return {
        "Metrics/diffusion_subword/mean_reduction": jnp.mean(reduction),
        "Metrics/diffusion_subword/shortened_ratio": jnp.mean(reduction > 0, dtype=jnp.float32),
    }
