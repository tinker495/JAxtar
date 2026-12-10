from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
import optax

PyTree = Any
LRScheduleName = Literal["exponential", "constant"]
MuonPreconditioning = Literal["frobenius", "spectral", "aol", "schatten"]
OptimizerBuilder = Callable[
    [optax.ScalarOrSchedule, float, optax.MaskOrFn, Mapping[str, Any]],
    optax.GradientTransformation,
]

_MIN_MUON_DIM = 4
_MUON_EXCLUDED_SUBTREES = frozenset({"final_dense"})
_MUON_ALLOWED_KEYS = frozenset(
    {
        "beta",
        "eps",
        "mu_dtype",
        "ns_dtype",
        "nesterov",
        "adaptive",
        "preconditioning",
        "ns_coeffs",
        "ns_steps",
        "consistent_rms",
        "adam_lr_ratio",
        "adam_b1",
        "adam_b2",
        "adam_eps_root",
        "adam_weight_decay",
    }
)
_MUON_DTYPE_ALIASES: dict[str, Any] = {
    "bfloat16": jnp.bfloat16,
    "bf16": jnp.bfloat16,
    "float16": jnp.float16,
    "fp16": jnp.float16,
    "float32": jnp.float32,
    "fp32": jnp.float32,
}
_MUON_SUPPORTED_DTYPES = frozenset(
    {
        jnp.dtype(jnp.bfloat16),
        jnp.dtype(jnp.float16),
        jnp.dtype(jnp.float32),
        jnp.dtype(jnp.float64),
    }
)
_MUON_SPECTRAL_SUPPORTED_DTYPES = frozenset(
    {
        jnp.dtype(jnp.float32),
        jnp.dtype(jnp.float64),
    }
)
_MUON_PRECONDITIONINGS: dict[str, MuonPreconditioning] = {
    "frobenius": "frobenius",
    "spectral": "spectral",
    "aol": "aol",
    "schatten": "schatten",
}
_MUON_DEFAULT_NS_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
_MUON_DION_NS_COEFFS: tuple[tuple[float, float, float], ...] = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)
_MUON_NS_COEFFS_PRESETS: dict[
    str, tuple[float, float, float] | tuple[tuple[float, float, float], ...]
] = {
    "standard": _MUON_DEFAULT_NS_COEFFS,
    "dion": _MUON_DION_NS_COEFFS,
}
_MUON_AOL_SCHATTEN_EPS = 1e-8
_MAX_CONSECUTIVE_NONFINITE = 10


@dataclass(frozen=True)
class _OptimizerSpec:
    builder: OptimizerBuilder
    constant_schedule: bool = False
    unit_base_lr: bool = False


def _has_batch_stats_key(path: tuple[Any, ...]) -> bool:
    return any(
        isinstance(entry, jax.tree_util.DictKey) and entry.key == "batch_stats" for entry in path
    )


def _decay_weight_mask(params: PyTree) -> PyTree:
    return jax.tree_util.tree_map_with_path(
        lambda path, leaf: (not _has_batch_stats_key(path)) and leaf.ndim >= 2,
        params,
    )


def _muon_leaf_dimension_numbers(
    path: tuple[Any, ...], leaf: Any
) -> optax.contrib.MuonDimensionNumbers | None:
    if _has_batch_stats_key(path) or any(
        isinstance(entry, jax.tree_util.DictKey) and entry.key in _MUON_EXCLUDED_SUBTREES
        for entry in path
    ):
        return None
    if leaf.ndim == 2 and min(leaf.shape) >= _MIN_MUON_DIM:
        return optax.contrib.MuonDimensionNumbers(reduction_axis=0, output_axis=1)
    if (
        leaf.ndim == 4
        and math.prod(leaf.shape[:3]) >= _MIN_MUON_DIM
        and leaf.shape[3] >= _MIN_MUON_DIM
    ):
        return optax.contrib.MuonDimensionNumbers(reduction_axis=(0, 1, 2), output_axis=3)
    return None


def _muon_partition_labels(params: PyTree) -> PyTree:
    return jax.tree_util.tree_map_with_path(
        lambda path, leaf: (
            "muon" if _muon_leaf_dimension_numbers(path, leaf) is not None else "adam"
        ),
        params,
    )


def _muon_dimension_numbers(params: PyTree) -> PyTree:
    return jax.tree_util.tree_map_with_path(_muon_leaf_dimension_numbers, params)


def _compute_muon_reshape(
    x: jax.Array, dim_nums: optax.contrib.MuonDimensionNumbers
) -> tuple[Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array]]:
    if x.ndim < 2:
        raise ValueError(f"Muon optimized parameters must have rank >= 2, got {x.ndim=}")
    raw_red = (
        (dim_nums.reduction_axis,)
        if isinstance(dim_nums.reduction_axis, int)
        else tuple(dim_nums.reduction_axis)
    )
    raw_out = (
        (dim_nums.output_axis,)
        if isinstance(dim_nums.output_axis, int)
        else tuple(dim_nums.output_axis)
    )
    reduction_axes = tuple(ax % x.ndim for ax in raw_red)
    output_axes = tuple(ax % x.ndim for ax in raw_out)
    if set(reduction_axes) & set(output_axes):
        raise ValueError(
            "Normalized reduction axes and output axes must be disjoint, "
            f"got {reduction_axes} and {output_axes}. Originally {dim_nums=} and {x.shape=}"
        )
    batch_axes = tuple(sorted(set(range(x.ndim)) - set(reduction_axes) - set(output_axes)))
    transpose = batch_axes + reduction_axes + output_axes
    inv_transpose = tuple(sorted(range(x.ndim), key=lambda i: transpose[i]))
    flat_shape = (
        math.prod(x.shape[ax] for ax in batch_axes),
        math.prod(x.shape[ax] for ax in reduction_axes),
        math.prod(x.shape[ax] for ax in output_axes),
    )
    unflat_shape = tuple(x.shape[ax] for ax in transpose)

    def reshape_fn(arr: jax.Array) -> jax.Array:
        return arr.transpose(transpose).reshape(flat_shape)

    def inverse_fn(arr: jax.Array) -> jax.Array:
        return arr.reshape(unflat_shape).transpose(inv_transpose)

    return reshape_fn, inverse_fn


def _canonicalize_muon_dtype(raw_dtype: Any, *, arg_name: str) -> jnp.dtype | None:
    if raw_dtype is None:
        return None
    if isinstance(raw_dtype, str):
        normalized = raw_dtype.strip().lower()
        if normalized not in _MUON_DTYPE_ALIASES:
            raise ValueError(
                f"Unsupported muon {arg_name}: {raw_dtype!r}. "
                f"Allowed string names: {sorted(_MUON_DTYPE_ALIASES)}."
            )
        return jax.dtypes.canonicalize_dtype(_MUON_DTYPE_ALIASES[normalized])
    if isinstance(raw_dtype, jax.Array):
        raise ValueError(
            f"Unsupported muon {arg_name}: expected a dtype or string name, got jax.Array."
        )
    try:
        canonical = jax.dtypes.canonicalize_dtype(jnp.dtype(raw_dtype))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Unsupported muon {arg_name}: {raw_dtype!r}. "
            f"Expected one of {sorted(_MUON_DTYPE_ALIASES)} or a floating-point dtype."
        ) from exc
    if canonical not in _MUON_SUPPORTED_DTYPES:
        raise ValueError(
            f"Unsupported muon {arg_name}: {raw_dtype!r} (resolved to {canonical}). "
            f"Expected one of {sorted(_MUON_DTYPE_ALIASES)} or a floating-point dtype."
        )
    return canonical


def _batched_aol_first_ns_step(x: jax.Array, coeffs: jax.Array) -> jax.Array:
    a = x @ jnp.swapaxes(x, -2, -1).conj()
    # Accumulate step-0 rescaling in >=float32 so low-precision ns_dtype avoids
    # underflowing optax.contrib.muon's fixed 1e-8 clamp floor or sum drift.
    abs_a = jnp.abs(a)
    accum_dtype = jnp.promote_types(abs_a.dtype, jnp.float32)
    rescaling = jnp.clip(abs_a.sum(axis=-1, dtype=accum_dtype), min=_MUON_AOL_SCHATTEN_EPS)
    s = jnp.expand_dims(jax.lax.rsqrt(rescaling), -1)
    x = (x * s).astype(x.dtype)
    a = (a * s * jnp.swapaxes(s, -1, -2)).astype(a.dtype)
    b = coeffs[1] * a + coeffs[2] * a @ a
    return coeffs[0] * x + b @ x


def _batched_schatten_first_ns_step(x: jax.Array, coeffs: jax.Array) -> jax.Array:
    a = x @ jnp.swapaxes(x, -2, -1)
    # Accumulate step-0 norm and rsqrt in >=float32 so low-precision ns_dtype avoids
    # underflowing optax.contrib.muon's fixed 1e-8 clamp floor or overflowing a**2/s**2.
    accum_dtype = jnp.promote_types(a.dtype, jnp.float32)
    rescaling = jnp.clip(
        jnp.linalg.norm(a.astype(accum_dtype), ord="fro", axis=(-2, -1), keepdims=True),
        min=_MUON_AOL_SCHATTEN_EPS,
    )
    s = jax.lax.rsqrt(rescaling)
    x = (x * s).astype(x.dtype)
    a = (a * s**2).astype(a.dtype)
    b = coeffs[1] * a + coeffs[2] * a @ a
    return coeffs[0] * x + b @ x


def _batched_base_ns_step(x: jax.Array, coeffs: jax.Array) -> jax.Array:
    a = x @ jnp.swapaxes(x, -2, -1).conj()
    b = coeffs[1] * a + coeffs[2] * a @ a
    return coeffs[0] * x + b @ x


def _orthogonalize_batched_via_newton_schulz(
    x: jax.Array,
    ns_coeffs: jax.Array,
    ns_steps: int,
    preconditioning: MuonPreconditioning,
    eps: jax.typing.ArrayLike,
    ns_dtype: jnp.dtype | None = None,
) -> jax.Array:
    orig_dtype = x.dtype
    if ns_dtype is not None and x.dtype != ns_dtype:
        x = x.astype(ns_dtype)

    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = jnp.swapaxes(x, -2, -1)

    if preconditioning == "frobenius":
        accum_dtype = jnp.promote_types(x.dtype, jnp.float32)
        norm = jnp.linalg.norm(x.astype(accum_dtype), ord="fro", axis=(-2, -1), keepdims=True)
        x = (x / (norm + eps)).astype(x.dtype)
    elif preconditioning == "spectral":
        x = x / (jnp.linalg.norm(x, ord=2, axis=(-2, -1), keepdims=True) + eps)

    coeffs = ns_coeffs.astype(x.dtype)
    step_coeffs = (
        [coeffs] * ns_steps if coeffs.ndim == 1 else [coeffs[i] for i in range(coeffs.shape[0])]
    )
    # Unroll NS steps in Python so step-0 preconditioning resolves statically without lax.cond.
    for i, coeffs_step in enumerate(step_coeffs):
        if i == 0 and preconditioning == "aol":
            x = _batched_aol_first_ns_step(x, coeffs_step)
        elif i == 0 and preconditioning == "schatten":
            x = _batched_schatten_first_ns_step(x, coeffs_step)
        else:
            x = _batched_base_ns_step(x, coeffs_step)

    if transposed:
        x = jnp.swapaxes(x, -2, -1)
    if x.dtype != orig_dtype:
        x = x.astype(orig_dtype)
    return x


def _scale_by_batched_muon(
    ns_coeffs: Any = _MUON_DEFAULT_NS_COEFFS,
    ns_steps: int = 5,
    beta: jax.typing.ArrayLike = 0.95,
    eps: jax.typing.ArrayLike = 1e-8,
    mu_dtype: jax.typing.DTypeLike | None = None,
    *,
    ns_dtype: jax.typing.DTypeLike | None = None,
    nesterov: bool = True,
    adaptive: bool = False,
    preconditioning: MuonPreconditioning = "frobenius",
    consistent_rms: jax.typing.ArrayLike | None = None,
) -> optax.GradientTransformation:
    if preconditioning not in _MUON_PRECONDITIONINGS:
        raise ValueError(f"Unknown preconditioning {preconditioning}")
    if ns_steps < 0:
        raise ValueError(f"ns_steps must be non-negative, got {ns_steps}")
    canonical_mu_dtype = _canonicalize_muon_dtype(mu_dtype, arg_name="mu_dtype")
    canonical_ns_dtype = _canonicalize_muon_dtype(ns_dtype, arg_name="ns_dtype")
    if (
        preconditioning == "spectral"
        and canonical_ns_dtype is not None
        and canonical_ns_dtype not in _MUON_SPECTRAL_SUPPORTED_DTYPES
    ):
        raise ValueError(
            "Muon preconditioning='spectral' requires float32 or float64 ns_dtype "
            f"(lax.linalg.svd does not support {canonical_ns_dtype})."
        )

    def init_fn(params: optax.Params) -> optax.contrib.MuonState:
        mu = optax.tree.zeros_like(params, dtype=canonical_mu_dtype)
        ns_coeffs_ = jnp.asarray(ns_coeffs)
        if ns_coeffs_.ndim not in (1, 2) or ns_coeffs_.shape[-1] != 3:
            raise ValueError(f"ns_coeffs must have shape (3,) or (n, 3), got {ns_coeffs_.shape}")
        if ns_coeffs_.ndim == 2:
            if ns_coeffs_.shape[0] > ns_steps:
                raise ValueError(f"Not enough coeffs to perform {ns_steps} steps")
            ns_coeffs_ = ns_coeffs_[-ns_steps:]
        return optax.contrib.MuonState(
            count=jnp.zeros([], jnp.int32),
            mu=mu,
            ns_coeffs=ns_coeffs_,
        )

    def update_fn(
        updates: optax.Updates,
        state: optax.OptState,
        params: optax.Params | None = None,
    ) -> tuple[optax.Updates, optax.contrib.MuonState]:
        del params
        if not isinstance(state, optax.contrib.MuonState):
            raise TypeError(f"Expected MuonState, got {type(state).__name__}")

        mu = optax.tree.update_moment(updates, state.mu, beta, 1)
        count_inc = optax.safe_increment(state.count)
        if nesterov:
            mu_hat = jax.tree.map(
                lambda m, g: beta * m + (1 - beta) * g,
                optax.tree.bias_correction(mu, beta, optax.safe_increment(count_inc)),
                optax.tree.bias_correction(updates, beta, count_inc),
            )
        else:
            mu_hat = optax.tree.bias_correction(mu, beta, count_inc)

        mu_hat_leaves, treedef = jax.tree_util.tree_flatten(mu_hat)
        dim_nums = jax.tree_util.tree_leaves(
            _muon_dimension_numbers(mu_hat),
            is_leaf=lambda x: isinstance(x, optax.contrib.MuonDimensionNumbers),
        )
        if len(mu_hat_leaves) != len(dim_nums):
            raise ValueError(
                "Muon dimension numbers tree mismatch: "
                f"got {len(dim_nums)} specs for {len(mu_hat_leaves)} leaves."
            )

        ortho_leaves: list[jax.Array | None] = [None] * len(mu_hat_leaves)
        leaf_fan_dims: list[tuple[int, int]] = []
        shape_groups: dict[
            tuple[int, int, Any],
            list[tuple[int, jax.Array, Callable[[jax.Array], jax.Array]]],
        ] = {}

        for idx, (leaf, dim_num) in enumerate(zip(mu_hat_leaves, dim_nums)):
            if not isinstance(dim_num, optax.contrib.MuonDimensionNumbers):
                raise ValueError(
                    f"Expected MuonDimensionNumbers for muon leaf at index {idx}, got {dim_num!r}."
                )
            reshape_fn, inverse_fn = _compute_muon_reshape(leaf, dim_num)
            reshaped = reshape_fn(leaf)
            fan_in, fan_out = reshaped.shape[1], reshaped.shape[2]
            leaf_fan_dims.append((fan_in, fan_out))
            shape_groups.setdefault((fan_in, fan_out, reshaped.dtype), []).append(
                (idx, reshaped, inverse_fn)
            )

        ns_coeffs_arr = jnp.asarray(state.ns_coeffs)
        for group in shape_groups.values():
            if len(group) == 1:
                idx, reshaped, inverse_fn = group[0]
                ortho = _orthogonalize_batched_via_newton_schulz(
                    reshaped, ns_coeffs_arr, ns_steps, preconditioning, eps, canonical_ns_dtype
                )
                ortho_leaves[idx] = inverse_fn(ortho)
                continue
            batched = jnp.concatenate([item[1] for item in group], axis=0)
            ortho_batched = _orthogonalize_batched_via_newton_schulz(
                batched, ns_coeffs_arr, ns_steps, preconditioning, eps, canonical_ns_dtype
            )
            offset = 0
            for idx, reshaped, inverse_fn in group:
                batch_size = reshaped.shape[0]
                ortho_leaves[idx] = inverse_fn(ortho_batched[offset : offset + batch_size])
                offset += batch_size

        scaled_leaves: list[jax.Array] = []
        for x, y, (fan_in, fan_out) in zip(mu_hat_leaves, ortho_leaves, leaf_fan_dims):
            if y is None:
                raise RuntimeError("Missing orthogonalized leaf in Muon update.")
            if adaptive:
                y = jnp.sum(x.conj() * y) * y
            scale = (
                jnp.sqrt(jnp.maximum(fan_in, fan_out)) * consistent_rms
                if consistent_rms is not None
                else jnp.sqrt(jnp.maximum(1, fan_out / fan_in))
            )
            scaled_leaves.append(scale * y)

        new_updates = jax.tree_util.tree_unflatten(treedef, scaled_leaves)
        mu = optax.tree.cast(mu, canonical_mu_dtype)
        return new_updates, optax.contrib.MuonState(
            count=count_inc,
            mu=mu,
            ns_coeffs=state.ns_coeffs,
        )

    return optax.GradientTransformation(init_fn, update_fn)


def _build_muon(
    learning_rate: optax.ScalarOrSchedule,
    weight_decay: float,
    wd_mask: optax.MaskOrFn,
    extra: Mapping[str, Any],
) -> optax.GradientTransformation:
    unknown = sorted(set(extra) - _MUON_ALLOWED_KEYS)
    if unknown:
        raise ValueError(
            f"Unsupported muon optimizer_args: {unknown}. "
            f"Allowed keys: {sorted(_MUON_ALLOWED_KEYS)}"
        )

    opts = dict(extra)
    raw_preconditioning = opts.pop("preconditioning", "aol")
    if (
        not isinstance(raw_preconditioning, str)
        or raw_preconditioning not in _MUON_PRECONDITIONINGS
    ):
        raise ValueError(f"Unknown preconditioning {raw_preconditioning}")
    preconditioning = _MUON_PRECONDITIONINGS[raw_preconditioning]

    ns_coeffs = opts.pop("ns_coeffs", "standard")
    ns_steps = int(
        opts.pop("ns_steps", 4 if isinstance(ns_coeffs, str) and ns_coeffs == "standard" else 5)
    )
    consistent_rms = opts.pop("consistent_rms", 0.2)
    beta = opts.pop("beta", 0.95)
    eps = opts.pop("eps", 1e-8)
    mu_dtype = opts.pop("mu_dtype", None)
    ns_dtype = opts.pop("ns_dtype", None)
    nesterov = bool(opts.pop("nesterov", True))
    adaptive = bool(opts.pop("adaptive", False))
    adam_lr_ratio = float(opts.pop("adam_lr_ratio", 1.0))
    adam_b1 = float(opts.pop("adam_b1", 0.9))
    adam_b2 = float(opts.pop("adam_b2", 0.999))
    adam_eps_root = float(opts.pop("adam_eps_root", 0.0))
    adam_weight_decay = float(opts.pop("adam_weight_decay", weight_decay))

    if isinstance(ns_coeffs, str):
        if ns_coeffs not in _MUON_NS_COEFFS_PRESETS:
            raise ValueError(f"Unknown ns_coeff preset string: {ns_coeffs}")
        if ns_coeffs == "dion" and ns_steps < 5:
            raise ValueError(
                f"muon 'dion' ns_coeffs preset requires ns_steps >= 5; got ns_steps={ns_steps}."
            )
        resolved_ns_coeffs: Any = _MUON_NS_COEFFS_PRESETS[ns_coeffs]
    else:
        resolved_ns_coeffs = ns_coeffs

    adam_lr: optax.ScalarOrSchedule
    if adam_lr_ratio == 1.0:
        adam_lr = learning_rate
    elif isinstance(learning_rate, (int, float, jax.Array)):
        adam_lr = learning_rate * adam_lr_ratio
    else:
        base_schedule = learning_rate

        def adam_lr(count: jax.typing.ArrayLike) -> jax.Array:
            return jnp.asarray(base_schedule(count)) * adam_lr_ratio

    # Route hidden 2D/4D kernels to batched Muon and final_dense + 0D/1D parameters to masked NAdamW.
    # Avoid optax.contrib.muon's inner partition so the masked Adam branch is not duplicated.
    return optax.partition(
        {
            "muon": optax.chain(
                _scale_by_batched_muon(
                    ns_coeffs=resolved_ns_coeffs,
                    ns_steps=ns_steps,
                    beta=beta,
                    eps=eps,
                    mu_dtype=mu_dtype,
                    ns_dtype=ns_dtype,
                    nesterov=nesterov,
                    adaptive=adaptive,
                    preconditioning=preconditioning,
                    consistent_rms=consistent_rms,
                ),
                optax.add_decayed_weights(weight_decay, wd_mask),
                optax.scale_by_learning_rate(learning_rate),
            ),
            "adam": optax.nadamw(
                learning_rate=adam_lr,
                b1=adam_b1,
                b2=adam_b2,
                eps_root=adam_eps_root,
                weight_decay=adam_weight_decay,
                mask=wd_mask,
            ),
        },
        _muon_partition_labels,
    )


def _masked_wd_builder(
    factory: Callable[..., optax.GradientTransformation],
    *,
    mask_kwarg: str = "mask",
) -> OptimizerBuilder:
    def _builder(
        learning_rate: optax.ScalarOrSchedule,
        weight_decay: float,
        wd_mask: optax.MaskOrFn,
        extra: Mapping[str, Any],
    ) -> optax.GradientTransformation:
        return factory(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            **{mask_kwarg: wd_mask},
            **extra,
        )

    return _builder


def _build_adopt(*, nesterov: bool) -> OptimizerBuilder:
    def _builder(
        learning_rate: optax.ScalarOrSchedule,
        weight_decay: float,
        wd_mask: optax.MaskOrFn,
        extra: Mapping[str, Any],
    ) -> optax.GradientTransformation:
        transforms: list[optax.GradientTransformation] = [
            optax.contrib.scale_by_adopt(nesterov=nesterov, **extra)
        ]
        if weight_decay > 0.0:
            transforms.append(optax.add_decayed_weights(weight_decay, wd_mask))
        transforms.append(optax.scale_by_learning_rate(learning_rate))
        return optax.chain(*transforms)

    return _builder


def _build_schedule_free_adamw(
    learning_rate: optax.ScalarOrSchedule,
    weight_decay: float,
    wd_mask: optax.MaskOrFn,
    extra: Mapping[str, Any],
) -> optax.GradientTransformation:
    opts = dict(extra)
    b1 = float(opts.pop("b1", 0.9))
    b2 = float(opts.pop("b2", 0.999))
    eps = float(opts.pop("eps", 1e-8))
    weight_lr_power = float(opts.pop("weight_lr_power", 2.0))
    state_dtype = opts.pop("state_dtype", None)
    if opts:
        raise ValueError(f"Unknown schedule_free_adamw optimizer_args: {sorted(opts)}")

    # Mirrors optax.contrib.schedule_free_adamw while applying weight_decay only to wd_mask.
    base_transforms: list[optax.GradientTransformation] = [
        optax.scale_by_rms(decay=b2, eps=eps, eps_in_sqrt=False, bias_correction=True)
    ]
    if weight_decay > 0.0:
        base_transforms.append(optax.add_decayed_weights(weight_decay, wd_mask))
    base_transforms.append(optax.scale_by_learning_rate(learning_rate))
    return optax.contrib.schedule_free(
        optax.chain(*base_transforms),
        learning_rate=learning_rate,
        b1=b1,
        weight_lr_power=weight_lr_power,
        state_dtype=state_dtype,
    )


def _build_rmsprop(
    learning_rate: optax.ScalarOrSchedule,
    weight_decay: float,
    wd_mask: optax.MaskOrFn,
    extra: Mapping[str, Any],
) -> optax.GradientTransformation:
    if weight_decay <= 0.0:
        return optax.rmsprop(learning_rate=learning_rate, **extra)
    opts = dict(extra)
    decay = float(opts.pop("decay", 0.9))
    eps = float(opts.pop("eps", 1e-8))
    initial_scale = float(opts.pop("initial_scale", 0.0))
    eps_in_sqrt = bool(opts.pop("eps_in_sqrt", True))
    centered = bool(opts.pop("centered", False))
    momentum = opts.pop("momentum", None)
    nesterov = bool(opts.pop("nesterov", False))
    bias_correction = bool(opts.pop("bias_correction", False))
    if opts:
        raise ValueError(f"Unknown rmsprop optimizer_args: {sorted(opts)}")

    scaler = (
        optax.scale_by_stddev(
            decay=decay,
            eps=eps,
            initial_scale=initial_scale,
            eps_in_sqrt=eps_in_sqrt,
            bias_correction=bias_correction,
        )
        if centered
        else optax.scale_by_rms(
            decay=decay,
            eps=eps,
            initial_scale=initial_scale,
            eps_in_sqrt=eps_in_sqrt,
            bias_correction=bias_correction,
        )
    )
    transforms: list[optax.GradientTransformation] = [
        scaler,
        optax.add_decayed_weights(weight_decay, wd_mask),
        optax.scale_by_learning_rate(learning_rate),
    ]
    if momentum is not None:
        transforms.append(optax.trace(decay=float(momentum), nesterov=nesterov))
    return optax.chain(*transforms)


_OPTIMIZER_SPECS: dict[str, _OptimizerSpec] = {
    "muon": _OptimizerSpec(_build_muon),
    "adam": _OptimizerSpec(_masked_wd_builder(optax.adamw)),
    "nadam": _OptimizerSpec(_masked_wd_builder(optax.nadamw)),
    "adopt": _OptimizerSpec(_build_adopt(nesterov=False)),
    "nadopt": _OptimizerSpec(_build_adopt(nesterov=True)),
    "ademamix": _OptimizerSpec(_masked_wd_builder(optax.contrib.ademamix)),
    "simplified_ademamix": _OptimizerSpec(_masked_wd_builder(optax.contrib.simplified_ademamix)),
    "lion": _OptimizerSpec(_masked_wd_builder(optax.lion)),
    "schedule_free_adamw": _OptimizerSpec(_build_schedule_free_adamw, constant_schedule=True),
    "prodigy": _OptimizerSpec(
        _masked_wd_builder(optax.contrib.prodigy, mask_kwarg="weight_decay_mask"),
        constant_schedule=True,
        unit_base_lr=True,
    ),
    "lamb_adam": _OptimizerSpec(_masked_wd_builder(optax.lamb)),
    "rmsprop": _OptimizerSpec(_build_rmsprop),
}

OPTIMIZERS: dict[str, OptimizerBuilder] = {
    name: spec.builder for name, spec in _OPTIMIZER_SPECS.items()
}


def init_optimizer_state(tx: optax.GradientTransformation, params: PyTree) -> optax.OptState:
    # Prodigy retains its initial parameters, which must outlive updates to donated weights.
    return tx.init(jax.tree.map(jnp.copy, params))


def _build_lr_schedule(
    *,
    peak_lr: float,
    warmup_steps: int,
    schedule_name: LRScheduleName,
    min_lr_ratio: float | None,
) -> optax.Schedule:
    init_value = min(1e-6, peak_lr * 1e-3)

    if schedule_name == "constant":
        if warmup_steps <= 0:
            return optax.constant_schedule(peak_lr)
        return optax.schedules.warmup_constant_schedule(
            init_value=init_value,
            peak_value=peak_lr,
            warmup_steps=warmup_steps,
        )

    if schedule_name == "exponential":
        exp_end_value = None if min_lr_ratio is None else peak_lr * min_lr_ratio
        if warmup_steps <= 0:
            return optax.schedules.exponential_decay(
                init_value=peak_lr,
                transition_steps=5000,
                decay_rate=0.995,
                end_value=exp_end_value,
            )
        return optax.schedules.warmup_exponential_decay_schedule(
            init_value=init_value,
            peak_value=peak_lr,
            warmup_steps=warmup_steps,
            transition_steps=5000,
            decay_rate=0.995,
            end_value=exp_end_value,
        )

    raise ValueError(f"Unsupported lr_schedule: {schedule_name!r}")


def setup_optimizer(
    params: PyTree,
    steps: int,
    one_iter_size: int,
    optimizer_name: str,
    lr_init: float = 1e-3,
    weight_decay_size: float | None = 0.001,
    *,
    replay_ratio: int = 1,
    lr_schedule: LRScheduleName = "exponential",
    min_lr_ratio: float | None = None,
    agc_clip: float | None = None,
    optimizer_args: Mapping[str, Any] | None = None,
) -> tuple[optax.GradientTransformation, optax.OptState]:
    if optimizer_name not in _OPTIMIZER_SPECS:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    if steps <= 0 or one_iter_size <= 0 or replay_ratio <= 0:
        raise ValueError(
            f"steps ({steps}), one_iter_size ({one_iter_size}), and replay_ratio ({replay_ratio}) "
            "must all be positive."
        )
    if lr_init <= 0.0:
        raise ValueError(f"lr_init must be positive, got {lr_init}")
    weight_decay = 0.0 if weight_decay_size is None else float(weight_decay_size)
    if weight_decay < 0.0:
        raise ValueError(f"weight_decay_size must be non-negative, got {weight_decay}")
    if min_lr_ratio is not None and not (0.0 <= min_lr_ratio <= 1.0):
        raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}")
    if agc_clip is not None and agc_clip <= 0.0:
        raise ValueError(f"agc_clip must be positive when set, got {agc_clip}")

    spec = _OPTIMIZER_SPECS[optimizer_name]
    peak_lr = 1.0 if spec.unit_base_lr else lr_init
    total_grad_steps = max(1, steps * one_iter_size * replay_ratio)
    warmup_steps = (
        0
        if total_grad_steps <= 1
        else min(one_iter_size, max(1, int(total_grad_steps * 0.05)), total_grad_steps - 1)
    )
    effective_schedule: LRScheduleName = "constant" if spec.constant_schedule else lr_schedule
    if effective_schedule == "constant" and min_lr_ratio is not None:
        raise ValueError(
            "min_lr_ratio is only supported with lr_schedule='exponential' "
            f"(optimizer={optimizer_name!r}, lr_schedule={lr_schedule!r})."
        )
    schedule = _build_lr_schedule(
        peak_lr=peak_lr,
        warmup_steps=warmup_steps,
        schedule_name=effective_schedule,
        min_lr_ratio=min_lr_ratio,
    )

    extra_args = dict(optimizer_args or {})

    def optimizer_fn(learning_rate: optax.ScalarOrSchedule) -> optax.GradientTransformation:
        tx = spec.builder(learning_rate, weight_decay, _decay_weight_mask, extra_args)
        if agc_clip is not None:
            return optax.chain(optax.adaptive_grad_clip(agc_clip), tx)
        return tx

    optimizer = optax.apply_if_finite(
        optax.inject_hyperparams(optimizer_fn)(schedule),
        max_consecutive_errors=_MAX_CONSECUTIVE_NONFINITE,
    )
    opt_state = init_optimizer_state(optimizer, params)

    eval_params = get_eval_params(opt_state, params)
    assert eval_params is not None, "eval_params is None"
    return optimizer, opt_state


def _unwrap_hyperparams_state(
    optimizer_state: optax.OptState,
) -> optax.InjectStatefulHyperparamsState:
    state: Any = (
        optimizer_state.inner_state
        if isinstance(optimizer_state, optax.ApplyIfFiniteState)
        else optimizer_state
    )
    if not isinstance(state, optax.InjectStatefulHyperparamsState):
        raise TypeError(
            "Expected InjectStatefulHyperparamsState inside optimizer state, "
            f"got {type(state).__name__}"
        )
    return state


@jax.jit
def get_learning_rate(optimizer_state: optax.OptState) -> jax.Array:
    estim_lr = optax.tree.get(optimizer_state, "estim_lr")
    if estim_lr is not None:
        return jnp.asarray(estim_lr)
    return jnp.asarray(_unwrap_hyperparams_state(optimizer_state).hyperparams["learning_rate"])


def get_skipped_nonfinite_steps(optimizer_state: optax.OptState) -> jax.Array:
    if isinstance(optimizer_state, optax.ApplyIfFiniteState):
        return jnp.asarray(optimizer_state.total_notfinite)
    return jnp.zeros((), dtype=jnp.int32)


def get_eval_params(optimizer_state: optax.OptState, params: PyTree) -> PyTree:
    inner: Any = optimizer_state
    if isinstance(inner, optax.ApplyIfFiniteState):
        inner = inner.inner_state
    if isinstance(inner, optax.InjectStatefulHyperparamsState):
        inner = inner.inner_state
    if isinstance(inner, optax.contrib.ScheduleFreeState):
        return optax.contrib.schedule_free_eval_params(inner, params)
    if isinstance(inner, tuple):
        for substate in inner:
            if isinstance(substate, optax.contrib.ScheduleFreeState):
                return optax.contrib.schedule_free_eval_params(substate, params)
    return params
