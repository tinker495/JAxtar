from __future__ import annotations

from collections.abc import Callable
from typing import Any

import chex
import jax
import jax.numpy as jnp
import xtructure.numpy as xnp

from JAxtar.annotate import KEY_DTYPE, MIN_EVAL_BATCH_SIZE
from JAxtar.utils.array_ops import stable_partition_three
from JAxtar.utils.batch_switcher import (
    build_eval_radices,
    eval_pad_tail,
    select_radix_branch,
)


def build_masked_evaluator(
    eval_fn: Callable[[Any, Any], chex.Array],
    *,
    flat_size: int,
    preferred_batch_size: int | None,
    effective_max_size: int | None = None,
    clamp_negative: bool = True,
) -> Callable[[Any, Any, jax.Array], jax.Array]:
    """Build a dynamic masked evaluator over ``flat_size`` candidate states.

    - **Direct mode (``preferred_batch_size is None``, analytic):** Evaluates all
      ``flat_size`` states in one unbranched call, skipping partition/gather/loop/scatter.
    - **Single-Loop Multi-Radix mode (neural):** Compacts active states to a prefix and
      evaluates them inside a single ``while_loop(cur < n_valid)`` over at most three
      L2-resident radices, scattering each chunk directly back to original slots in place.
    """
    flat_size = int(flat_size)
    if flat_size <= 0:
        raise ValueError("flat_size must be positive")

    def _finalize(values: chex.Array, mask: jax.Array) -> jax.Array:
        v = jnp.asarray(values, dtype=KEY_DTYPE)
        if clamp_negative:
            v = jnp.maximum(jnp.asarray(0.0, dtype=KEY_DTYPE), v)
        return jnp.where(mask, v, jnp.inf)

    if preferred_batch_size is None:

        def direct_eval(params: Any, flat_states: Any, flat_valid: jax.Array) -> jax.Array:
            return _finalize(eval_fn(params, flat_states), flat_valid)

        return direct_eval

    radices, fold_thresholds = build_eval_radices(
        flat_size,
        preferred_batch_size=preferred_batch_size,
        min_batch_size=min(MIN_EVAL_BATCH_SIZE, flat_size),
        effective_max_size=effective_max_size,
    )
    pad_tail = eval_pad_tail(flat_size, radices)
    padded_size = flat_size + pad_tail

    def multi_radix_eval(params: Any, flat_states: Any, flat_valid: jax.Array) -> jax.Array:
        sorted_idx = jnp.asarray(
            stable_partition_three(flat_valid, jnp.zeros_like(flat_valid, dtype=jnp.bool_))
        )
        sorted_states = xnp.take(flat_states, sorted_idx, axis=0)
        sorted_mask = flat_valid[sorted_idx]
        n_valid = jnp.sum(flat_valid, dtype=jnp.int32)

        if pad_tail > 0:
            sorted_states = xnp.pad(sorted_states, (0, pad_tail))
            sorted_mask = jnp.pad(sorted_mask, (0, pad_tail), constant_values=False)
            sorted_idx = jnp.pad(sorted_idx, (0, pad_tail), constant_values=0)

        def _make_step(
            r: int,
        ) -> Callable[[Any, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
            step_i32 = jnp.int32(r)

            def _step(params_: Any, cur: jax.Array, vals: jax.Array) -> tuple[jax.Array, jax.Array]:
                st_sl = jax.tree_util.tree_map(
                    lambda x: jax.lax.dynamic_slice_in_dim(x, cur, r, axis=0), sorted_states
                )
                idx_sl = jax.lax.dynamic_slice_in_dim(sorted_idx, cur, r, axis=0)
                msk_sl = jax.lax.dynamic_slice_in_dim(sorted_mask, cur, r, axis=0)
                v = _finalize(eval_fn(params_, st_sl), msk_sl)
                vals = xnp.update_on_condition(vals, idx_sl, msk_sl, v, unique_indices=True)
                return cur + step_i32, vals

            return _step

        def _cond(carry: tuple[jax.Array, jax.Array]) -> jax.Array:
            cur, _ = carry
            return cur < n_valid

        if len(radices) == 1:
            single_step = _make_step(radices[0])

            def _body(carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
                cur, vals = carry
                return single_step(params, cur, vals)
        else:
            branches = tuple(_make_step(r) for r in radices)

            def _body(carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
                cur, vals = carry
                branch_idx = select_radix_branch(
                    cur, n_valid - cur, radices, fold_thresholds, padded_size
                )
                return jax.lax.switch(branch_idx, branches, params, cur, vals)

        init_vals = jnp.full((flat_size,), jnp.inf, dtype=KEY_DTYPE)
        _, flat_vals = jax.lax.while_loop(_cond, _body, (jnp.int32(0), init_vals))
        return flat_vals

    return multi_radix_eval


__all__ = ["build_masked_evaluator"]
