"""Tile coordinates shared by analytic and neural SlidePuzzle evaluators."""

import jax
import jax.numpy as jnp


def target_positions(tiles: jax.Array, goal: jax.Array, size: int) -> jax.Array:
    """Return each tile's first goal coordinate, or (0, 0) for missing tiles."""
    if (
        tiles.dtype == goal.dtype == jnp.uint8
        and tiles.ndim == goal.ndim == 1
        and tiles.size
        and goal.size
    ):
        # Batched evaluators share the goal. Use min to preserve the first
        # matching position even for goals containing duplicate tiles.
        count = goal.size
        first = jnp.full((256,), count, dtype=jnp.int32)
        first = first.at[goal].min(jnp.arange(count, dtype=jnp.int32))
        index = jnp.where(first == count, 0, first)[tiles]
        return jnp.stack((index // size, index % size), axis=-1).astype(jnp.int8)

    def position(tile):
        index = jnp.argmax(goal == tile)
        return index // size, index % size

    return jnp.array([position(tile) for tile in tiles], dtype=jnp.int8)
