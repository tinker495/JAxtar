"""Host-side parent-pointer chain walking.

Single source of truth for walking a chain of parent records from a target
index back toward the root, with cycle/corruption protection via a max_steps
budget. Used by bidirectional reconstruction; future search algorithms that
need host-side parent walking should consume this helper rather than
re-deriving the loop.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from JAxtar.stars.common import Parent

INVALID_PARENT_SENTINEL: int = (1 << 32) - 1


@jax.jit
def _read_parent_block(indices: jax.Array, actions: jax.Array, idx: jax.Array) -> jax.Array:
    # Unroll a short block so the serial pointer loads share one device dispatch.
    # Entries past a root are discarded by the host before they can be observed.
    slots = [idx]
    for _ in range(15):
        slots.append(indices[slots[-1]])
    parents = jnp.stack([*slots[1:], indices[slots[-1]]])
    return jnp.stack((parents, actions[jnp.stack(slots)]), axis=1)


@jax.jit
def _read_meeting_blocks(
    forward: Parent, backward: Parent, forward_idx: jax.Array, backward_idx: jax.Array
) -> jax.Array:
    return jnp.stack(
        (
            _read_parent_block(forward.hashidx.index, forward.action, forward_idx),
            _read_parent_block(backward.hashidx.index, backward.action, backward_idx),
        )
    )


def walk_meeting_chains(
    forward: Parent, backward: Parent, start_index: int, forward_limit: int, backward_limit: int
) -> tuple[tuple[list[int], list[int]], tuple[list[int], list[int]]]:
    """Fetch paired blocks while both chains have more parents to read."""
    forward_block = backward_block = None
    if (
        all(
            isinstance(parent, Parent)
            and parent.hashidx.index.ndim == 1
            and 0 <= start_index < len(parent.hashidx.index)
            for parent in (forward, backward)
        )
        and min(forward_limit, backward_limit) > 0
    ):
        forward_idx = backward_idx = np.uint32(start_index)
        blocks = []
        remaining = min(forward_limit, backward_limit)
        while remaining > 0:
            pair = jax.device_get(
                _read_meeting_blocks(forward, backward, forward_idx, backward_idx)
            )
            blocks.append(pair)
            remaining -= pair.shape[1]
            # A root sentinel or malformed link ends the shared prefix. Let
            # walk_parent_chain handle the longer tail and all diagnostics.
            if (
                remaining <= 0
                or pair[0, :, 0].max() >= len(forward.hashidx.index)
                or pair[1, :, 0].max() >= len(backward.hashidx.index)
            ):
                break
            forward_idx, backward_idx = pair[:, -1, 0]
        forward_block, backward_block = (
            blocks[0] if len(blocks) == 1 else np.concatenate(blocks, axis=1)
        )
    return (
        walk_parent_chain(forward, start_index, forward_limit, _first_block=forward_block),
        walk_parent_chain(backward, start_index, backward_limit, _first_block=backward_block),
    )


def walk_parent_chain(
    parent_records: Any,
    start_index: int,
    max_steps: int,
    *,
    invalid_sentinel: int = INVALID_PARENT_SENTINEL,
    _first_block: np.ndarray | None = None,
) -> tuple[list[int], list[int]]:
    """Walk a parent-pointer chain from ``start_index`` toward the root.

    Args:
        parent_records: Any object supporting ``parent_records[idx]`` returning
            a Parent record with ``.hashidx.index`` and ``.action`` fields
            (xtructure-aware).
        start_index: Host-side index to begin walking from.
        max_steps: Upper bound on chain length. Exceeding it raises
            ``RuntimeError`` so a corrupt/cyclic parent table fails loudly
            rather than spinning.
        invalid_sentinel: Sentinel value that marks "no parent" (uint32 max by
            default — the xtructure convention for unset HashIdx).

    Returns:
        Tuple ``(indices, actions)`` in **target-to-root** order:
            indices[0] == start_index, indices[-1] is the root.
            actions[i] is the action that transitions ``indices[i + 1]`` to
            ``indices[i]``. ``len(actions) == len(indices) - 1`` when the
            walk reaches a root; equals ``len(indices)`` only if ``max_steps``
            is exceeded (which raises before returning).

    Callers that need root-to-target ordering should reverse both lists.
    """
    idx = int(start_index)
    indices: list[int] = [idx]
    actions: list[int] = []
    if isinstance(parent_records, Parent) and parent_records.hashidx.index.ndim == 1:
        index_column = parent_records.hashidx.index
        action_column = parent_records.action
        while len(actions) < max_steps and 0 <= idx < len(index_column):
            block = _first_block
            if block is None:
                block = jax.device_get(
                    _read_parent_block(index_column, action_column, np.uint32(idx))
                )
            _first_block = None
            for parent_idx, action in block[: max_steps - len(actions)]:
                idx = int(parent_idx)
                if idx == invalid_sentinel:
                    return indices, actions
                actions.append(int(action))
                indices.append(idx)
                if idx >= len(index_column):
                    # Let scalar indexing preserve its original behavior for a malformed link.
                    break

    for _ in range(len(actions), max_steps):
        parent = parent_records[idx]
        parent_idx = int(jax.device_get(parent.hashidx.index))
        if parent_idx == invalid_sentinel:
            return indices, actions
        actions.append(int(jax.device_get(parent.action)))
        idx = parent_idx
        indices.append(idx)
    raise RuntimeError("Path reconstruction exceeded max_steps (cycle/corruption suspected)")


__all__ = ["INVALID_PARENT_SENTINEL", "walk_meeting_chains", "walk_parent_chain"]
