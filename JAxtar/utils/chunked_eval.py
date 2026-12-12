import jax
import jax.numpy as jnp
import xtructure.numpy as xnp

from JAxtar.annotate import KEY_DTYPE
from JAxtar.utils.array_ops import stable_partition_three


def chunked_masked_eval(
    value_fn,
    flat_states,
    flat_valid,
    action_size,
    batch_size,
    *,
    clamp_negative=True,
    gather_per_chunk=False,
):
    """Evaluate ``value_fn`` only on the masked states, chunk by chunk.

    The valid states are partitioned to the front, reshaped into
    ``(action_size, batch_size)`` chunks, evaluated in a bounded loop so
    only one batch is resident at a time, and scattered back to their original
    positions. This keeps the peak memory footprint at a single chunk while
    still producing a fully populated ``(action_size * batch_size,)`` result.

    Args:
        value_fn: ``value_fn(states_slice, mask_slice) -> (batch_size,)``. Any
            per-state parameters must be closed over by the caller.
        flat_states: Flattened states of leading size ``action_size * batch_size``.
        flat_valid: Boolean mask over ``flat_states`` selecting states to evaluate.
        action_size: Number of chunks (rows).
        batch_size: Number of states per chunk.
        clamp_negative: Stars uses non-negative lookahead values. Beam ranks raw distances.
        gather_per_chunk: Gather on demand when the original states are also
            needed after evaluation, avoiding a second complete state buffer.
            Otherwise sort up front so the original states can be released.

    Returns:
        ``flat_vals`` of shape ``(action_size * batch_size,)`` where
        valid rows hold the evaluated score (clamped if requested), and masked
        rows hold ``jnp.inf``.

    Invariants:
        - Chunk skip: valid rows are partitioned to the front, so chunk ``j``
          holds work iff ``j < ceil(n_valid / batch_size)``; a bounded
          ``jax.lax.while_loop`` evaluates exactly those chunks and all-masked
          chunks stay ``inf`` without calling ``value_fn``. (A per-chunk
          ``lax.cond`` inside a scan pays one host predicate sync for every
          chunk; the while pays one per *executed* chunk plus one.)
        - Scatter uses the ``stable_partition_three`` inverse permutation (a full
          permutation of all indices), so results land at their original indices.
    """
    flat_size = action_size * batch_size
    sorted_idx = stable_partition_three(flat_valid, jnp.zeros_like(flat_valid, dtype=jnp.bool_))
    chunk_states = None
    if not gather_per_chunk:
        sorted_states = xnp.take(flat_states, sorted_idx, axis=0)
        chunk_states = xnp.reshape(sorted_states, (action_size, batch_size))
    sorted_mask = flat_valid[sorted_idx]
    chunk_mask = sorted_mask.reshape((action_size, batch_size))
    chunk_rows = sorted_idx.reshape((action_size, batch_size))

    n_valid = jnp.sum(sorted_mask, dtype=jnp.int32)
    n_chunks = (n_valid + batch_size - 1) // batch_size

    def _cond(carry):
        j, _ = carry
        return j < n_chunks

    def _body(carry):
        j, vals = carry
        if chunk_states is None:
            states_j = xnp.take(flat_states, chunk_rows[j], axis=0)
        else:
            states_j = xnp.take(chunk_states, j, axis=0)
        mask_j = chunk_mask[j]
        v = value_fn(states_j, mask_j).astype(KEY_DTYPE)
        if clamp_negative:
            v = jnp.maximum(0.0, v)
        v = jnp.where(mask_j, v, jnp.inf)
        # Partition rows are distinct, so each chunk can write its final locations.
        return j + 1, vals.at[chunk_rows[j]].set(v, unique_indices=True)

    init_vals = jnp.full((flat_size,), jnp.inf, dtype=KEY_DTYPE)
    _, flat_vals = jax.lax.while_loop(_cond, _body, (jnp.array(0, dtype=jnp.int32), init_vals))
    return flat_vals
