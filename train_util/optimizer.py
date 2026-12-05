from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
import optax

PyTree = Any
LRScheduleName = Literal["exponential", "cosine", "constant"]
OptimizerBuilder = Callable[
    [optax.ScalarOrSchedule, float, optax.MaskOrFn, Mapping[str, Any]],
    optax.GradientTransformation,
]

_MIN_MUON_DIM = 4
_MUON_EXCLUDED_SUBTREES = frozenset({"final_dense"})
_MUON_PASSTHROUGH_KEYS = frozenset({"beta", "eps", "mu_dtype", "nesterov", "adaptive"})
_DEFAULT_MAX_CONSECUTIVE_NONFINITE = 10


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


def _build_muon(
    learning_rate: optax.ScalarOrSchedule,
    weight_decay: float,
    wd_mask: optax.MaskOrFn,
    extra: Mapping[str, Any],
) -> optax.GradientTransformation:
    opts = dict(extra)
    preconditioning = opts.pop("preconditioning", "aol")
    ns_coeffs = opts.pop("ns_coeffs", "standard")
    ns_steps = int(opts.pop("ns_steps", 4 if ns_coeffs == "standard" else 5))
    consistent_rms = opts.pop("consistent_rms", 0.2)
    adam_lr_ratio = float(opts.pop("adam_lr_ratio", 1.0))
    adam_b1 = float(opts.pop("adam_b1", 0.9))
    adam_b2 = float(opts.pop("adam_b2", 0.999))
    adam_eps_root = float(opts.pop("adam_eps_root", 0.0))
    adam_weight_decay = float(opts.pop("adam_weight_decay", weight_decay))

    unknown = sorted(set(opts) - _MUON_PASSTHROUGH_KEYS)
    if unknown:
        raise ValueError(
            f"Unsupported muon optimizer_args: {unknown}. "
            f"Allowed keys: {sorted(_MUON_PASSTHROUGH_KEYS | {'preconditioning', 'ns_coeffs', 'ns_steps', 'consistent_rms', 'adam_lr_ratio', 'adam_b1', 'adam_b2', 'adam_eps_root', 'adam_weight_decay'})}"
        )
    if ns_coeffs == "dion" and ns_steps < 5:
        raise ValueError(
            "optax 0.2.9 'dion' ns_coeffs preset requires ns_steps >= 5; "
            f"got ns_steps={ns_steps}."
        )

    adam_lr = (
        learning_rate * adam_lr_ratio
        if not callable(learning_rate)
        else (lambda count: learning_rate(count) * adam_lr_ratio)
    )
    # Route hidden 2D/4D kernels to Muon and output heads + 0D/1D parameters to masked NAdamW.
    # optax.contrib.muon's internal Adam branch applies adam_weight_decay unmasked.
    return optax.partition(
        {
            "muon": optax.contrib.muon(
                learning_rate=learning_rate,
                ns_coeffs=ns_coeffs,
                ns_steps=ns_steps,
                preconditioning=preconditioning,
                weight_decay=weight_decay,
                weight_decay_mask=wd_mask,
                consistent_rms=consistent_rms,
                muon_weight_dimension_numbers=_muon_dimension_numbers,
                **opts,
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
    total_grad_steps: int,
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

    if schedule_name == "cosine":
        cosine_min_ratio = 0.1 if min_lr_ratio is None else min_lr_ratio
        if warmup_steps <= 0 or warmup_steps >= total_grad_steps:
            return optax.cosine_decay_schedule(
                init_value=peak_lr,
                decay_steps=total_grad_steps,
                alpha=cosine_min_ratio,
            )
        return optax.schedules.warmup_cosine_decay_schedule(
            init_value=init_value,
            peak_value=peak_lr,
            warmup_steps=warmup_steps,
            decay_steps=total_grad_steps,
            end_value=peak_lr * cosine_min_ratio,
        )

    if schedule_name == "exponential":
        exp_end_value = None if min_lr_ratio is None else peak_lr * min_lr_ratio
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
    num_devices: int,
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
    max_consecutive_nonfinite: int = _DEFAULT_MAX_CONSECUTIVE_NONFINITE,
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
    if max_consecutive_nonfinite <= 0:
        raise ValueError(
            f"max_consecutive_nonfinite must be positive, got {max_consecutive_nonfinite}"
        )

    spec = _OPTIMIZER_SPECS[optimizer_name]
    peak_lr = 1.0 if spec.unit_base_lr else lr_init * num_devices
    total_grad_steps = max(1, steps * one_iter_size * replay_ratio)
    warmup_steps = (
        0
        if total_grad_steps <= 1
        else min(one_iter_size, max(1, int(total_grad_steps * 0.05)), total_grad_steps - 1)
    )
    effective_schedule: LRScheduleName = "constant" if spec.constant_schedule else lr_schedule
    schedule = _build_lr_schedule(
        peak_lr=peak_lr,
        total_grad_steps=total_grad_steps,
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
        max_consecutive_errors=max_consecutive_nonfinite,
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
