from __future__ import annotations

from collections.abc import Callable
from typing import Any

import chex
import jax
import jax.numpy as jnp
import xtructure.numpy as xnp

from JAxtar.annotate import MIN_EVAL_BATCH_SIZE

# 128-lane alignment matches NVIDIA Tensor Core GEMM tiles and TPU 128x128 MXUs.
DEFAULT_BUCKET_ALIGNMENT = 128
_TOP_RADIX_FOLD_RATIO = 0.75
_MID_RADIX_FOLD_RATIO = 0.50
# For 1D parent evaluators (Q*, Q-Beam, ID-Q*), a single flat lax.switch avoids extra
# while_loop/pad overhead up to 2.5x preferred_batch_size; above that, SL-MR3 caps VRAM.
_FLAT_1D_CAP_MULTIPLIER = 2.5


def _align_down(value: int, alignment: int) -> int:
    if alignment <= 1:
        return max(1, value)
    return (value // alignment) * alignment


def _align_up(value: int, alignment: int, upper: int) -> int:
    if value >= upper:
        return upper
    if alignment <= 1 or upper < alignment:
        return max(1, value)
    return min(((value + alignment - 1) // alignment) * alignment, upper)


def _pad_leading_axis(values: jax.Array, pad_width: int, pad_value: Any) -> jax.Array:
    if pad_width <= 0:
        return values
    pad_spec = [(0, pad_width)] + [(0, 0)] * (values.ndim - 1)
    return jnp.pad(values, pad_spec, constant_values=jnp.array(pad_value, dtype=values.dtype))


def _mask_leading_axis(values: jax.Array, mask: jax.Array, pad_value: Any) -> jax.Array:
    expanded = mask.reshape((mask.shape[0],) + (1,) * (values.ndim - 1))
    return jnp.where(expanded, values, jnp.array(pad_value, dtype=values.dtype))


def _output_spec(
    eval_fn: Callable[[Any, Any], chex.Array],
    params: Any,
    current: Any,
    out_batch_size: int,
) -> tuple[tuple[int, ...], jnp.dtype]:
    # Trace shape/dtype on a 1-item slice without emitting XLA HLO.
    sample_spec = jax.eval_shape(eval_fn, params, current[:1])
    return (out_batch_size, *sample_spec.shape[1:]), sample_spec.dtype


def _largest_halfstep_leq(value: int, alignment: int = DEFAULT_BUCKET_ALIGNMENT) -> int:
    """Return the largest ``2^k`` or ``3 * 2^k`` value ``<= value`` honoring alignment."""
    pow2 = 1 << (value.bit_length() - 1)
    half_step = pow2 + (pow2 >> 1)
    if (
        pow2 >= 2
        and half_step <= value
        and (alignment <= 1 or value < alignment or half_step % alignment == 0)
    ):
        return half_step
    return pow2


def build_eval_radices(
    max_eval_size: int,
    preferred_batch_size: int | None = None,
    min_batch_size: int = MIN_EVAL_BATCH_SIZE,
    *,
    effective_max_size: int | None = None,
    alignment: int = DEFAULT_BUCKET_ALIGNMENT,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Build at most three descending tile-aligned radices and greedy fold thresholds.

    Decouples neural inference batch sizing from search ``batch_size`` by capping the
    largest radix at ``preferred_batch_size`` (L2-resident ceiling) and at the largest
    half-step tile reachable under ``effective_max_size`` (e.g. ``(A - 1) * B`` on
    reversible puzzles), covering ``0..max_eval_size`` with O(1) compiled model shapes.
    """
    max_eval_size = int(max_eval_size)
    if max_eval_size <= 0:
        raise ValueError("max_eval_size must be positive")
    alignment = max(1, int(alignment))

    r0 = (
        max_eval_size
        if preferred_batch_size is None
        else min(max_eval_size, max(1, int(preferred_batch_size)))
    )
    if effective_max_size is not None:
        eff_cap = max(1, int(effective_max_size))
        if eff_cap < r0:
            r0 = max(min(eff_cap, alignment), _largest_halfstep_leq(eff_cap, alignment))
    floor_b = min(r0, max(1, int(min_batch_size)))

    if r0 <= floor_b:
        return (r0,), ()

    if r0 < 2 * alignment:
        if r0 >= 2 * floor_b:
            return (r0, floor_b), (r0 // 2,)
        return (r0,), ()

    if r0 < 8 * alignment:
        raw_small = max(floor_b, alignment, _align_down(r0 // 4, alignment))
        r_small = min(raw_small, r0 // 2)
        if r_small < r0:
            return (r0, r_small), (int(round(r0 * _MID_RADIX_FOLD_RATIO)),)
        return (r0,), ()

    r1_target = r0 // 4 if r0 >= 64 * alignment else r0 // 2
    r2_raw = max(floor_b, _align_down(r1_target // 4, alignment))
    r2 = min(r2_raw, r1_target)
    r1 = (r1_target // r2) * r2 if r2 > 0 else r1_target

    radices: list[int] = [r0]
    for candidate in (r1, r2):
        if 0 < candidate < radices[-1]:
            radices.append(candidate)

    if len(radices) == 3:
        folds = (
            int(round(radices[0] * _TOP_RADIX_FOLD_RATIO)),
            int(round(radices[1] * _MID_RADIX_FOLD_RATIO)),
        )
    elif len(radices) == 2:
        folds = (int(round(radices[0] * _MID_RADIX_FOLD_RATIO)),)
    else:
        folds = ()
    return tuple(radices), folds


def build_flat_buckets(
    max_batch_size: int,
    min_batch_size: int = MIN_EVAL_BATCH_SIZE,
    *,
    alignment: int = DEFAULT_BUCKET_ALIGNMENT,
) -> tuple[int, ...]:
    """Build a compact descending geometric bucket ladder ending in 0 for 1D flat switches.

    Uses at most 3 compute rungs for ``max_batch_size <= 1024`` and at most 4 rungs for
    larger batches, aligning every interior rung to 128-lane Tensor Core tiles while
    keeping the ratio between consecutive rungs bounded (~2x-3.3x).
    """
    max_batch_size = int(max_batch_size)
    if max_batch_size <= 0:
        raise ValueError("max_batch_size must be positive")
    alignment = max(1, int(alignment))
    min_b = max(1, min(int(min_batch_size), max_batch_size))

    if max_batch_size <= min_b:
        return (max_batch_size, 0)

    max_rungs = 3 if max_batch_size <= 8 * alignment else 4
    floor_target = max(min_b, 2 * alignment if max_batch_size >= 32 * alignment else min_b)
    floor_b = _align_up(floor_target, alignment, max_batch_size)
    if floor_b >= max_batch_size:
        return (max_batch_size, 0)

    ratio = max_batch_size / floor_b
    if ratio <= 2.0:
        rungs = [max_batch_size, floor_b]
    else:
        rungs_set = {max_batch_size, floor_b}
        for k in range(1, max_rungs - 1):
            raw = floor_b * (ratio ** (k / (max_rungs - 1)))
            aligned = _align_up(int(round(raw)), alignment, max_batch_size)
            if floor_b < aligned < max_batch_size:
                rungs_set.add(aligned)
        rungs = sorted(rungs_set, reverse=True)
    rungs.append(0)
    return tuple(rungs)


def eval_pad_tail(flat_size: int, radices: tuple[int, ...]) -> int:
    """Minimum tail padding so every valid ``dynamic_slice_in_dim`` stays strictly in bounds."""
    r_min = radices[-1]
    if all(r % r_min == 0 for r in radices) or (
        radices[0] == flat_size and all(r % r_min == 0 for r in radices[1:])
    ):
        return (r_min - (flat_size % r_min)) % r_min
    return r_min - 1


def select_radix_branch(
    cur: jax.Array,
    rem: jax.Array,
    radices: tuple[int, ...],
    fold_thresholds: tuple[int, ...],
    padded_limit: int,
) -> jax.Array:
    """Select the largest radix whose fold threshold is met and whose slice fits in bounds."""
    branch = jnp.int32(len(radices) - 1)
    for idx in range(len(radices) - 2, -1, -1):
        r = radices[idx]
        use_r = (rem > fold_thresholds[idx]) & ((cur + r) <= padded_limit)
        branch = jnp.where(use_r, jnp.int32(idx), branch)
    return branch


def variable_batch_switcher_builder(
    eval_fn: Callable[[Any, Any], chex.Array],
    *,
    max_batch_size: int,
    min_batch_size: int = MIN_EVAL_BATCH_SIZE,
    pad_value: Any,
    preferred_batch_size: int | None = None,
    direct_eval: bool = False,
):
    """Build a dynamic evaluator for prefix-packed 1D batches.

    - **Direct mode (``direct_eval=True``, analytic evaluators):** Single unbranched
      ``eval_fn`` call with masked ``pad_value``.
    - **Compact flat switch (``max_batch_size <= 2.5 * preferred_batch_size``):**
      Single tile-aligned geometric ``lax.switch`` (at most 3-4 compute rungs + zero-cost
      ``jax.eval_shape`` 0-branch) with zero ``while_loop`` or padding overhead.
    - **Single-Loop Multi-Radix (``max_batch_size > 2.5 * preferred_batch_size``):**
      One ``while_loop(cur < count)`` over at most three L2-resident radices to cap VRAM.
    """
    max_batch_size = int(max_batch_size)
    if max_batch_size <= 0:
        raise ValueError("max_batch_size must be positive")
    min_batch_size = max(0, min(int(min_batch_size), max_batch_size))

    if direct_eval:

        def direct_switcher(
            distance_fn_parameters: Any,
            current: Any,
            filled: jax.Array,
            *,
            filled_count: jax.Array | None = None,
        ) -> jax.Array:
            del filled_count
            values = jnp.asarray(eval_fn(distance_fn_parameters, current[:max_batch_size]))
            return _mask_leading_axis(values, filled[:max_batch_size], pad_value)

        return direct_switcher

    cap = None if preferred_batch_size is None else max(1, int(preferred_batch_size))
    use_flat = cap is None or (
        max_batch_size <= int(round(cap * _FLAT_1D_CAP_MULTIPLIER)) and min_batch_size < cap
    )
    if use_flat:
        ladder = build_flat_buckets(max_batch_size, min_batch_size)
        batch_sizes_array = jnp.array(ladder, dtype=jnp.int32)
        num_branches = len(ladder)

        def _make_flat_branch(b: int) -> Callable[[Any, Any], jax.Array]:
            pad_width = max_batch_size - b

            def _branch(params: Any, cur: Any) -> jax.Array:
                vals = jnp.asarray(eval_fn(params, cur[:b]))
                return _pad_leading_axis(vals, pad_width, pad_value)

            return _branch

        def flat_switcher(
            distance_fn_parameters: Any,
            current: Any,
            filled: jax.Array,
            *,
            filled_count: jax.Array | None = None,
        ) -> jax.Array:
            count = (
                jnp.sum(filled[:max_batch_size].astype(jnp.int32), axis=0)
                if filled_count is None
                else filled_count.astype(jnp.int32)
            )
            clipped = jnp.clip(count, 0, max_batch_size)
            base_current = current[:max_batch_size]
            out_shape, out_dtype = _output_spec(
                eval_fn, distance_fn_parameters, base_current, max_batch_size
            )
            branches = tuple(
                (lambda _p, _c, s=out_shape, dt=out_dtype: jnp.full(s, pad_value, dtype=dt))
                if b == 0
                else _make_flat_branch(b)
                for b in ladder
            )
            branch_idx = jnp.clip(
                jnp.sum((clipped <= batch_sizes_array).astype(jnp.int32)) - 1,
                0,
                num_branches - 1,
            )
            return jax.lax.switch(branch_idx, branches, distance_fn_parameters, base_current)

        return flat_switcher

    radices, fold_thresholds = build_eval_radices(
        max_batch_size,
        preferred_batch_size=preferred_batch_size,
        min_batch_size=min_batch_size,
    )
    pad_tail = eval_pad_tail(max_batch_size, radices)
    padded_size = max_batch_size + pad_tail

    def chunked_switcher(
        distance_fn_parameters: Any,
        current: Any,
        filled: jax.Array,
        *,
        filled_count: jax.Array | None = None,
    ) -> jax.Array:
        count = (
            jnp.sum(filled[:max_batch_size].astype(jnp.int32), axis=0)
            if filled_count is None
            else filled_count.astype(jnp.int32)
        )
        clipped = jnp.clip(count, 0, max_batch_size)

        base_current = current[:max_batch_size]
        out_shape, out_dtype = _output_spec(
            eval_fn, distance_fn_parameters, base_current, padded_size
        )
        padded_current = xnp.pad(base_current, (0, pad_tail)) if pad_tail > 0 else base_current
        init_out = jnp.full(out_shape, pad_value, dtype=out_dtype)

        def _make_step(
            r: int,
        ) -> Callable[[Any, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
            step_i32 = jnp.int32(r)

            def _step(params: Any, cur: jax.Array, acc: jax.Array) -> tuple[jax.Array, jax.Array]:
                chunk = jax.tree_util.tree_map(
                    lambda x: jax.lax.dynamic_slice_in_dim(x, cur, r, axis=0), padded_current
                )
                vals = jnp.asarray(eval_fn(params, chunk), dtype=out_dtype)
                acc = jax.lax.dynamic_update_slice_in_dim(acc, vals, cur, axis=0)
                return cur + step_i32, acc

            return _step

        def _cond(carry: tuple[jax.Array, jax.Array]) -> jax.Array:
            cur, _ = carry
            return cur < clipped

        if len(radices) == 1:
            single_step = _make_step(radices[0])

            def _body(carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
                cur, acc = carry
                return single_step(distance_fn_parameters, cur, acc)
        else:
            branches = tuple(_make_step(r) for r in radices)

            def _body(carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
                cur, acc = carry
                branch_idx = select_radix_branch(
                    cur, clipped - cur, radices, fold_thresholds, padded_size
                )
                return jax.lax.switch(branch_idx, branches, distance_fn_parameters, cur, acc)

        _, out = jax.lax.while_loop(_cond, _body, (jnp.int32(0), init_out))
        return out[:max_batch_size]

    return chunked_switcher


__all__ = [
    "DEFAULT_BUCKET_ALIGNMENT",
    "build_eval_radices",
    "build_flat_buckets",
    "eval_pad_tail",
    "select_radix_branch",
    "variable_batch_switcher_builder",
]
