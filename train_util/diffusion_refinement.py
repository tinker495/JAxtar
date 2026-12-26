"""Trajectory label refinement applied before diffusion."""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp


def shorten_trajectory_relative_subwords(
    subword_costs: Callable[[jax.Array, int], jax.Array],
    actions: jax.Array,
    *,
    max_window: int = 10,
) -> jax.Array:
    """Return shortened costs to the first node of each trajectory.

    ``actions[:, j]`` moves node ``j + 1`` to node ``j``, so node 0 is the walk's target and
    the result ``[trajectories, moves]`` holds the costs of nodes ``1..moves``. The puzzle's
    ``subword_costs`` (``Puzzle.build_subword_costs``) prices every subword of up
    to ``max_window`` moves. Each one becomes an edge, and a shortest-path pass combines them.
    """
    if actions.shape[1] == 0:
        return jnp.zeros(actions.shape, dtype=jnp.float32)

    # The puzzle reads actions in play order, from the far end of the walk to its target.
    # edges[n, :, j] then links node j + 1 to the node n + 1 moves closer to the target.
    edges = subword_costs(actions[:, ::-1], max_window)[:, :, ::-1]

    def relax_node(recent: jax.Array, node_edges: jax.Array) -> tuple[jax.Array, jax.Array]:
        # recent[k] is the final cost of the node k + 1 moves closer to the target.
        cost = jnp.min(recent + node_edges, axis=0)
        return jnp.concatenate([cost[jnp.newaxis], recent[:-1]]), cost

    initial = jnp.full(edges.shape[:2], jnp.inf, dtype=jnp.float32).at[0].set(0.0)
    _, costs = jax.lax.scan(relax_node, initial, jnp.moveaxis(edges, 2, 0))
    return costs.T
