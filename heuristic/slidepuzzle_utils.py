"""Shared utility functions for SlidePuzzle heuristic and Q-function."""

import jax
import jax.numpy as jnp
from puxle import SlidePuzzle


def _target_positions(tiles: jax.Array, goal: jax.Array, size: int) -> jax.Array:
    """Return each tile's first goal coordinate, or (0, 0) for missing tiles.

    Kept local to the analytic SlidePuzzle helper to preserve Search Core
    puzzle-agnosticism and avoid coupling analytic heuristics with ``neural_util``.
    """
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


def diff_pos(
    current: SlidePuzzle.State,
    target: SlidePuzzle.State,
    puzzle_size: int,
    base_xy: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute positional difference between current and target board states.

    Args:
        current: Current puzzle state.
        target: Target puzzle state.
        puzzle_size: Size of the puzzle grid.
        base_xy: Pre-computed coordinate grid of shape (size*size, 2).

    Returns:
        Tuple of (diff, tpos) where diff is (base_xy - tpos) and tpos
        holds the target positions for each tile in the current board.
    """

    tpos = _target_positions(current.board_unpacked, target.board_unpacked, puzzle_size)
    diff = base_xy - tpos
    return (diff, tpos)


def linear_conflict(
    tpos: jax.Array,
    not_empty: jax.Array,
    diff: jax.Array,
    puzzle_size: int,
) -> jax.Array:
    """Compute the linear conflict count for the slide puzzle.

    Args:
        tpos: Target positions array of shape (size*size, 2).
        not_empty: Boolean mask of non-empty tiles, shape (size*size,).
        diff: Positional difference array of shape (size*size, 2).
        puzzle_size: Size of the puzzle grid.

    Returns:
        Total linear conflict value (each conflict adds 2 to distance).
    """
    tpos = jnp.reshape(tpos, (puzzle_size, puzzle_size, 2))
    not_empty = not_empty[:, jnp.newaxis]
    inrows = jnp.reshape(not_empty * (diff == 0), (puzzle_size, puzzle_size, 2))

    if puzzle_size == 3:
        # With three tiles, one greedy removal covers every edge unless the
        # conflict graph is a triangle. In that case it needs two removals.
        def count_lines(pos, active):
            left = active[:, 0] & active[:, 1] & (pos[:, 0] > pos[:, 1])
            outer = active[:, 0] & active[:, 2] & (pos[:, 0] > pos[:, 2])
            right = active[:, 1] & active[:, 2] & (pos[:, 1] > pos[:, 2])
            return jnp.sum(left | outer | right) + jnp.sum(left & outer & right)

        cols = count_lines(tpos[:, :, 0].T, inrows[:, :, 1].T)
        rows = count_lines(tpos[:, :, 1], inrows[:, :, 0])
        return 2 * (cols + rows)

    def _cond(val):
        _, _, conflict, _ = val
        return jnp.max(conflict) != 0

    def _while_count_conflict(val):
        pos, inrow, _, ans = val

        def _check_conflict(i, j):
            logic1 = i != j
            logic2 = jnp.logical_and(pos[i] > pos[j], i < j)
            logic3 = jnp.logical_and(pos[i] < pos[j], i > j)
            return jnp.logical_and(logic1, jnp.logical_or(logic2, logic3))

        i, j = jnp.arange(puzzle_size), jnp.arange(puzzle_size)
        i = jnp.expand_dims(i, axis=0)
        j = jnp.expand_dims(j, axis=1)
        conflict = jnp.sum(
            _check_conflict(i, j) * inrow[i] * inrow[j], axis=1, dtype=jnp.uint8
        )  # check conflict in rows

        max_idx = jnp.argmax(conflict)
        inrow = inrow.at[max_idx].set(False)
        ans += 1
        return pos, inrow, conflict, ans

    def _count_conflict(pos, inrow):
        _, _, _, conflict = jax.lax.while_loop(
            _cond,
            _while_count_conflict,
            (pos, inrow, jnp.ones(puzzle_size, dtype=jnp.uint8), -1),
        )
        return conflict * 2

    x_conflicts = jax.vmap(_count_conflict, in_axes=(1, 1))(tpos[:, :, 0], inrows[:, :, 1])
    y_conflicts = jax.vmap(_count_conflict, in_axes=(0, 0))(tpos[:, :, 1], inrows[:, :, 0])
    conflict = jnp.sum(x_conflicts) + jnp.sum(y_conflicts)
    return conflict
