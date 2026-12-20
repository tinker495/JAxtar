from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax

PyTree = Any
LRScheduleName = Literal["exponential", "constant"]
OptimizerBuilder = Callable[
    [optax.ScalarOrSchedule, float, optax.MaskOrFn, Mapping[str, Any]],
    optax.GradientTransformation,
]

_MIN_MUON_DIM = 4
_MUON_EXCLUDED_SUBTREES = frozenset({"final_dense"})
_MUON_PASSTHROUGH_KEYS = frozenset({"eps", "mu_dtype", "nesterov", "adaptive"})
_MUON_EXTRA_KEYS = frozenset(
    {
        "beta",
        "preconditioning",
        "ns_coeffs",
        "ns_steps",
        "ns_dtype",
        "consistent_rms",
        "adam_lr_ratio",
        "adam_b1",
        "adam_b2",
        "adam_eps_root",
        "adam_weight_decay",
        "normuon",
        "normuon_beta2",
        "normuon_eps",
    }
)
_MUON_ALLOWED_KEYS = _MUON_PASSTHROUGH_KEYS | _MUON_EXTRA_KEYS
_MUON_DTYPE_ALIASES: dict[str, Any] = {
    "bfloat16": jnp.bfloat16,
    "bf16": jnp.bfloat16,
    "float16": jnp.float16,
    "fp16": jnp.float16,
    "float32": jnp.float32,
    "fp32": jnp.float32,
    "float64": jnp.float64,
    "fp64": jnp.float64,
}
_MUON_MU_SUPPORTED_DTYPES = frozenset(
    {
        jnp.dtype(jnp.bfloat16),
        jnp.dtype(jnp.float16),
        jnp.dtype(jnp.float32),
        jnp.dtype(jnp.float64),
    }
)
# optax.contrib.muon's AOL/Schatten step-0 rescaling clamps at 1e-8 and squares X @ X^T,
# which underflows/overflows float16; bfloat16 preserves float32's exponent range.
_MUON_NS_SUPPORTED_DTYPES = frozenset(
    {
        jnp.dtype(jnp.bfloat16),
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


@dataclass(frozen=True)
class _MuonPackGroup:
    name: str
    indices: tuple[int, ...]
    dim_nums: optax.contrib.MuonDimensionNumbers | None
    weight_decay: bool


def _shift_muon_axis(axis: int) -> int:
    return axis + 1 if axis >= 0 else axis


def _shift_muon_dim_nums(
    dim_nums: optax.contrib.MuonDimensionNumbers,
) -> optax.contrib.MuonDimensionNumbers:
    red = (
        _shift_muon_axis(dim_nums.reduction_axis)
        if isinstance(dim_nums.reduction_axis, int)
        else tuple(_shift_muon_axis(ax) for ax in dim_nums.reduction_axis)
    )
    out = (
        _shift_muon_axis(dim_nums.output_axis)
        if isinstance(dim_nums.output_axis, int)
        else tuple(_shift_muon_axis(ax) for ax in dim_nums.output_axis)
    )
    return optax.contrib.MuonDimensionNumbers(reduction_axis=red, output_axis=out)


def _resolve_wd_leaves(wd_mask: optax.MaskOrFn, tree: PyTree) -> list[bool]:
    resolved = wd_mask(tree) if callable(wd_mask) else wd_mask
    expanded = jax.tree_util.tree_map(
        lambda mask_val, subtree: jax.tree_util.tree_map(lambda _: bool(mask_val), subtree),
        resolved,
        tree,
        is_leaf=lambda node: isinstance(node, bool),
    )
    return jax.tree_util.tree_leaves(expanded)


def _build_muon_pack_plan(
    tree: PyTree,
    dim_nums_fn: Callable[[PyTree], PyTree],
    wd_mask: optax.MaskOrFn,
) -> tuple[jax.tree_util.PyTreeDef, int, list[_MuonPackGroup], bool]:
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    dim_leaves = jax.tree_util.tree_leaves(
        dim_nums_fn(tree),
        is_leaf=lambda node: node is None or isinstance(node, optax.contrib.MuonDimensionNumbers),
    )
    wd_leaves = _resolve_wd_leaves(wd_mask, tree)

    grouped_indices: dict[tuple[Any, ...], list[int]] = {}
    grouped_meta: dict[tuple[Any, ...], tuple[optax.contrib.MuonDimensionNumbers | None, bool]] = {}
    for idx, (leaf, dim_num, wd_flag) in enumerate(zip(leaves, dim_leaves, wd_leaves, strict=True)):
        if isinstance(dim_num, optax.contrib.MuonDimensionNumbers):
            key: tuple[Any, ...] = ("batched", leaf.shape, leaf.dtype, dim_num, wd_flag)
            grouped_indices.setdefault(key, []).append(idx)
            grouped_meta[key] = (dim_num, wd_flag)
        else:
            single_key: tuple[Any, ...] = ("single", idx)
            grouped_indices[single_key] = [idx]
            grouped_meta[single_key] = (dim_num, wd_flag)

    has_stacked = any(len(indices) > 1 for indices in grouped_indices.values())
    plan: list[_MuonPackGroup] = []
    for group_idx, (key, indices) in enumerate(grouped_indices.items()):
        dim_num, wd_flag = grouped_meta[key]
        packed_dim_nums = (
            _shift_muon_dim_nums(dim_num)
            if len(indices) > 1 and isinstance(dim_num, optax.contrib.MuonDimensionNumbers)
            else dim_num
        )
        plan.append(
            _MuonPackGroup(
                name=f"g{group_idx}",
                indices=tuple(indices),
                dim_nums=packed_dim_nums,
                weight_decay=wd_flag,
            )
        )
    return treedef, len(leaves), plan, has_stacked


def _pack_muon_tree(tree: PyTree, plan: list[_MuonPackGroup]) -> dict[str, jax.Array]:
    leaves = jax.tree_util.tree_leaves(tree)
    return {
        group.name: (
            jnp.stack([leaves[idx] for idx in group.indices], axis=0)
            if len(group.indices) > 1
            else leaves[group.indices[0]]
        )
        for group in plan
    }


def _unpack_muon_tree(
    packed: optax.Updates,
    treedef: jax.tree_util.PyTreeDef,
    num_leaves: int,
    plan: list[_MuonPackGroup],
) -> PyTree:
    if not isinstance(packed, Mapping):
        raise TypeError(f"Expected packed Muon updates Mapping, got {type(packed).__name__}")
    out_leaves: list[Any] = [None] * num_leaves
    for group in plan:
        arr = packed[group.name]
        if len(group.indices) > 1:
            if not isinstance(arr, jax.Array):
                raise TypeError(
                    f"Expected stacked jax.Array for Muon group {group.name!r}, "
                    f"got {type(arr).__name__}"
                )
            for offset, idx in enumerate(group.indices):
                out_leaves[idx] = arr[offset]
        else:
            out_leaves[group.indices[0]] = arr
    return jax.tree_util.tree_unflatten(treedef, out_leaves)


def _batch_same_shape_muon(
    make_muon_tx: Callable[[Any, optax.MaskOrFn], optax.GradientTransformation],
    *,
    dim_nums_fn: Callable[[PyTree], PyTree],
    wd_mask: optax.MaskOrFn,
) -> optax.GradientTransformation:
    """Stack identical-shape Muon leaves along a leading batch axis for optax.contrib.muon.

    optax.contrib.muon treats axes outside MuonDimensionNumbers as implicit vmap batch axes,
    turning per-layer Newton-Schulz matmuls into batched GEMMs without duplicating optax's
    internal Muon implementation.
    """

    def init_fn(params: optax.Params) -> optax.OptState:
        _, _, plan, has_stacked = _build_muon_pack_plan(params, dim_nums_fn, wd_mask)
        if not has_stacked:
            return make_muon_tx(dim_nums_fn, wd_mask).init(params)
        dim_map = {group.name: group.dim_nums for group in plan}
        wd_map = {group.name: group.weight_decay for group in plan}
        return make_muon_tx(dim_map, wd_map).init(_pack_muon_tree(params, plan))

    def update_fn(
        updates: optax.Updates,
        state: optax.OptState,
        params: optax.Params | None = None,
    ) -> tuple[optax.Updates, optax.OptState]:
        ref = params if params is not None else updates
        treedef, num_leaves, plan, has_stacked = _build_muon_pack_plan(ref, dim_nums_fn, wd_mask)
        if not has_stacked:
            return make_muon_tx(dim_nums_fn, wd_mask).update(updates, state, params)
        dim_map = {group.name: group.dim_nums for group in plan}
        wd_map = {group.name: group.weight_decay for group in plan}
        packed_updates = _pack_muon_tree(updates, plan)
        packed_params = _pack_muon_tree(params, plan) if params is not None else None
        packed_out, new_state = make_muon_tx(dim_map, wd_map).update(
            packed_updates, state, packed_params
        )
        return _unpack_muon_tree(packed_out, treedef, num_leaves, plan), new_state

    return optax.GradientTransformation(init_fn, update_fn)


def _canonicalize_muon_dtype(
    raw_dtype: Any,
    *,
    arg_name: str,
    supported_dtypes: frozenset[jnp.dtype],
) -> jnp.dtype | None:
    if raw_dtype is None:
        return None
    if isinstance(raw_dtype, jax.Array):
        raise ValueError(
            f"Unsupported muon {arg_name}: expected a dtype or string name, got jax.Array."
        )
    if isinstance(raw_dtype, str):
        normalized = raw_dtype.strip().lower()
        if normalized not in _MUON_DTYPE_ALIASES:
            raise ValueError(
                f"Unsupported muon {arg_name}: {raw_dtype!r}. "
                f"Allowed string names: {sorted(_MUON_DTYPE_ALIASES)}."
            )
        canonical = jnp.dtype(jax.dtypes.canonicalize_dtype(_MUON_DTYPE_ALIASES[normalized]))
    else:
        try:
            canonical = jnp.dtype(jax.dtypes.canonicalize_dtype(jnp.dtype(raw_dtype)))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Unsupported muon {arg_name}: {raw_dtype!r}. "
                f"Expected one of {sorted(_MUON_DTYPE_ALIASES)} or a floating-point dtype."
            ) from exc
    if canonical not in supported_dtypes:
        allowed_names = sorted(dt.name for dt in supported_dtypes)
        raise ValueError(
            f"Unsupported muon {arg_name}: {raw_dtype!r} (resolved to {canonical}). "
            f"Supported dtypes for {arg_name}: {allowed_names}."
        )
    return canonical


def _cast_muon_ns_dtype(
    inner_tx: optax.GradientTransformation,
    *,
    ns_dtype: jnp.dtype,
) -> optax.GradientTransformation:
    """Cast updates to ``ns_dtype`` around ``optax.contrib.muon`` when ``mu_dtype == ns_dtype``."""

    def update_fn(
        updates: optax.Updates,
        state: optax.OptState,
        params: optax.Params | None = None,
    ) -> tuple[optax.Updates, optax.OptState]:
        cast_updates = jax.tree.map(lambda leaf: leaf.astype(ns_dtype), updates)
        out, new_state = inner_tx.update(cast_updates, state, params)
        restored = jax.tree.map(lambda leaf, orig: leaf.astype(orig.dtype), out, updates)
        return restored, new_state

    return optax.GradientTransformation(inner_tx.init, update_fn)


class _NorMuonState(NamedTuple):
    v: tuple[jax.Array | optax.EmptyState, ...]


def _as_axis_tuple(axis: int | Sequence[int]) -> tuple[int, ...]:
    return (axis,) if isinstance(axis, int) else tuple(axis)


def _is_muon_dim_leaf(node: Any) -> bool:
    return node is None or isinstance(node, optax.contrib.MuonDimensionNumbers)


def _scale_by_normuon(
    *,
    beta2: float,
    eps: float,
    dim_nums: Any,
) -> optax.GradientTransformation:
    """Post-NS neuron-wise second-moment normalization (NorMuon, arXiv:2510.05491).

    Reduces along each leaf's ``MuonDimensionNumbers.reduction_axis`` (Flax ``fan_in``)
    and rescales each matrix to preserve its Frobenius norm over
    ``reduction_axis + output_axis``, keeping stacked ``(K, ...)`` leaves invariant.
    """

    def _resolve_dims(tree: Any) -> list[optax.contrib.MuonDimensionNumbers | None]:
        resolved = dim_nums(tree) if callable(dim_nums) else dim_nums
        return jax.tree_util.tree_leaves(resolved, is_leaf=_is_muon_dim_leaf)

    def init_fn(params: optax.Params) -> optax.OptState:
        leaves = jax.tree_util.tree_leaves(params)
        dim_leaves = _resolve_dims(params)
        v_leaves: list[jax.Array | optax.EmptyState] = []
        for leaf, dim_num in zip(leaves, dim_leaves, strict=True):
            if dim_num is None:
                v_leaves.append(optax.EmptyState())
                continue
            red_axes = {ax % leaf.ndim for ax in _as_axis_tuple(dim_num.reduction_axis)}
            v_shape = tuple(1 if ax in red_axes else size for ax, size in enumerate(leaf.shape))
            v_leaves.append(jnp.zeros(v_shape, dtype=jnp.float32))
        return _NorMuonState(v=tuple(v_leaves))

    def update_fn(
        updates: optax.Updates,
        state: optax.OptState,
        params: optax.Params | None = None,
    ) -> tuple[optax.Updates, optax.OptState]:
        del params
        if not isinstance(state, _NorMuonState):
            raise TypeError(f"Expected _NorMuonState for NorMuon, got {type(state).__name__}")
        leaves_u, treedef = jax.tree_util.tree_flatten(updates)
        dim_leaves = _resolve_dims(updates)
        out_u: list[Any] = []
        out_v: list[jax.Array | optax.EmptyState] = []
        for u, v, dim_num in zip(leaves_u, state.v, dim_leaves, strict=True):
            if dim_num is None or isinstance(v, optax.EmptyState):
                out_u.append(u)
                out_v.append(v)
                continue
            red_axes = _as_axis_tuple(dim_num.reduction_axis)
            mat_axes = red_axes + _as_axis_tuple(dim_num.output_axis)
            u_f32 = u.astype(jnp.float32)
            mean_sq = jnp.mean(jnp.square(u_f32), axis=red_axes, keepdims=True)
            new_v = beta2 * v + (1.0 - beta2) * mean_sq
            u_hat = u_f32 / (jnp.sqrt(new_v) + eps)
            # Bias correction on new_v cancels under Frobenius-norm rescaling (arXiv:2510.05491).
            norm_before = jnp.sqrt(jnp.sum(jnp.square(u_f32), axis=mat_axes, keepdims=True))
            norm_after = jnp.sqrt(jnp.sum(jnp.square(u_hat), axis=mat_axes, keepdims=True))
            out_u.append((u_hat * (norm_before / (norm_after + eps))).astype(u.dtype))
            out_v.append(new_v)
        return jax.tree_util.tree_unflatten(treedef, out_u), _NorMuonState(v=tuple(out_v))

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
    mu_dtype = _canonicalize_muon_dtype(
        opts.pop("mu_dtype", None),
        arg_name="mu_dtype",
        supported_dtypes=_MUON_MU_SUPPORTED_DTYPES,
    )
    ns_dtype = _canonicalize_muon_dtype(
        opts.pop("ns_dtype", None),
        arg_name="ns_dtype",
        supported_dtypes=_MUON_NS_SUPPORTED_DTYPES,
    )
    raw_beta = opts.pop("beta", 0.85)
    if isinstance(raw_beta, bool) or not isinstance(raw_beta, (int, float)):
        raise ValueError(f"muon 'beta' must be a float in [0, 1), got {raw_beta!r}.")
    beta = float(raw_beta)
    if not (math.isfinite(beta) and 0.0 <= beta < 1.0):
        raise ValueError(f"muon 'beta' must be in [0, 1), got {beta!r}.")
    preconditioning = opts.pop("preconditioning", "aol")
    ns_coeffs = opts.pop("ns_coeffs", "standard")
    ns_steps = int(opts.pop("ns_steps", 4 if ns_coeffs == "standard" else 5))
    consistent_rms = opts.pop("consistent_rms", 0.2)
    adam_lr_ratio = float(opts.pop("adam_lr_ratio", 1.0))
    adam_b1 = float(opts.pop("adam_b1", 0.9))
    adam_b2 = float(opts.pop("adam_b2", 0.95))
    adam_eps_root = float(opts.pop("adam_eps_root", 0.0))
    adam_weight_decay = float(opts.pop("adam_weight_decay", 0.0))

    has_normuon_beta2 = "normuon_beta2" in opts
    has_normuon_eps = "normuon_eps" in opts
    raw_normuon = opts.pop("normuon", True)
    if not isinstance(raw_normuon, bool):
        raise ValueError(f"muon 'normuon' must be a bool, got {raw_normuon!r}.")
    normuon = raw_normuon
    raw_normuon_beta2 = opts.pop("normuon_beta2", 0.95)
    raw_normuon_eps = opts.pop("normuon_eps", 1e-10)
    if not normuon and (has_normuon_beta2 or has_normuon_eps):
        raise ValueError("muon 'normuon_beta2' and 'normuon_eps' require normuon=True.")
    if isinstance(raw_normuon_beta2, bool) or not isinstance(raw_normuon_beta2, (int, float)):
        raise ValueError(
            f"muon 'normuon_beta2' must be a float in [0, 1), got {raw_normuon_beta2!r}."
        )
    normuon_beta2 = float(raw_normuon_beta2)
    if not (math.isfinite(normuon_beta2) and 0.0 <= normuon_beta2 < 1.0):
        raise ValueError(f"muon 'normuon_beta2' must be in [0, 1), got {normuon_beta2!r}.")
    if isinstance(raw_normuon_eps, bool) or not isinstance(raw_normuon_eps, (int, float)):
        raise ValueError(f"muon 'normuon_eps' must be a positive float, got {raw_normuon_eps!r}.")
    normuon_eps = float(raw_normuon_eps)
    if not (math.isfinite(normuon_eps) and normuon_eps > 0.0):
        raise ValueError(f"muon 'normuon_eps' must be positive and finite, got {normuon_eps!r}.")

    if ns_coeffs == "dion" and ns_steps < 5:
        raise ValueError(
            f"muon 'dion' ns_coeffs preset requires ns_steps >= 5; got ns_steps={ns_steps}."
        )
    if (
        preconditioning == "spectral"
        and ns_dtype is not None
        and ns_dtype not in _MUON_SPECTRAL_SUPPORTED_DTYPES
    ):
        raise ValueError(
            "Muon preconditioning='spectral' requires float32 or float64 ns_dtype "
            f"(lax.linalg.svd does not support {ns_dtype})."
        )
    if ns_dtype is not None:
        if mu_dtype is not None and mu_dtype != ns_dtype:
            raise ValueError(
                f"Muon ns_dtype ({ns_dtype}) must match mu_dtype ({mu_dtype}) when both are set; "
                "optax.contrib.muon owns momentum and Newton-Schulz precision jointly."
            )
        if ns_dtype == jnp.dtype(jnp.bfloat16) and mu_dtype is None:
            raise ValueError(
                "Muon ns_dtype='bfloat16' requires mu_dtype='bfloat16' so optax.contrib.muon "
                "keeps ownership of momentum and executes Newton-Schulz in bfloat16 without "
                "promoting back to float32."
            )

    adam_lr: optax.ScalarOrSchedule
    if adam_lr_ratio == 1.0:
        adam_lr = learning_rate
    elif isinstance(learning_rate, (int, float, jax.Array)):
        adam_lr = learning_rate * adam_lr_ratio
    else:
        base_schedule = learning_rate

        def adam_lr(count: jax.typing.ArrayLike) -> jax.Array:
            return jnp.asarray(base_schedule(count)) * adam_lr_ratio

    def _make_muon_tx(
        dim_nums: Any,
        branch_wd_mask: optax.MaskOrFn,
    ) -> optax.GradientTransformation:
        if not normuon:
            inner_tx = optax.contrib.muon(
                learning_rate=learning_rate,
                ns_coeffs=ns_coeffs,
                ns_steps=ns_steps,
                beta=beta,
                mu_dtype=mu_dtype,
                preconditioning=preconditioning,
                weight_decay=weight_decay,
                weight_decay_mask=branch_wd_mask,
                consistent_rms=consistent_rms,
                muon_weight_dimension_numbers=dim_nums,
                **opts,
            )
            if ns_dtype is None:
                return inner_tx
            return _cast_muon_ns_dtype(inner_tx, ns_dtype=ns_dtype)

        # optax.contrib.muon(lr=1.0, wd=0.0) outputs negated scaled orthogonal updates u = -s * O_t.
        # Wrap only the inner Muon NS transform with ns_dtype casting so NorMuon, post-negation WD,
        # and LR scaling run on restored float32 updates.
        base_muon_tx = optax.contrib.muon(
            learning_rate=1.0,
            ns_coeffs=ns_coeffs,
            ns_steps=ns_steps,
            beta=beta,
            mu_dtype=mu_dtype,
            preconditioning=preconditioning,
            weight_decay=0.0,
            weight_decay_mask=None,
            consistent_rms=consistent_rms,
            muon_weight_dimension_numbers=dim_nums,
            **opts,
        )
        if ns_dtype is not None:
            base_muon_tx = _cast_muon_ns_dtype(base_muon_tx, ns_dtype=ns_dtype)
        transforms: list[optax.GradientTransformation] = [
            base_muon_tx,
            _scale_by_normuon(
                beta2=normuon_beta2,
                eps=normuon_eps,
                dim_nums=dim_nums,
            ),
        ]
        if weight_decay > 0.0:
            transforms.append(optax.add_decayed_weights(-weight_decay, branch_wd_mask))
        transforms.append(optax.scale_by_learning_rate(learning_rate, flip_sign=False))
        return optax.chain(*transforms)

    # optax.contrib.scale_by_muon's adaptive=True sums dual norms across all axes of each leaf,
    # so bypass cross-layer stacking when adaptive scaling is enabled.
    adaptive = bool(opts["adaptive"]) if "adaptive" in opts else False
    muon_tx = (
        _make_muon_tx(_muon_dimension_numbers, wd_mask)
        if adaptive
        else _batch_same_shape_muon(
            _make_muon_tx,
            dim_nums_fn=_muon_dimension_numbers,
            wd_mask=wd_mask,
        )
    )

    # Route hidden 2D/4D kernels to Muon and final_dense + 0D/1D parameters to masked NAdamW.
    # optax.contrib.muon's internal Adam branch applies adam_weight_decay unmasked.
    return optax.partition(
        {
            "muon": muon_tx,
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
    lr_step_offset: int = 0,
) -> optax.Schedule:
    init_value = min(1e-6, peak_lr * 1e-3)

    if schedule_name == "constant":
        if lr_step_offset > 0 or warmup_steps <= 0:
            return optax.constant_schedule(peak_lr)
        return optax.schedules.warmup_constant_schedule(
            init_value=init_value,
            peak_value=peak_lr,
            warmup_steps=warmup_steps,
        )

    if schedule_name == "exponential":
        exp_end_value = None if min_lr_ratio is None else peak_lr * min_lr_ratio
        if lr_step_offset > 0:
            # Skip linear warmup and continue exponential decay from the integrated schedule point.
            decay_offset = max(0, lr_step_offset - warmup_steps)
            base_decay = optax.schedules.exponential_decay(
                init_value=peak_lr,
                transition_steps=5000,
                decay_rate=0.995,
                end_value=exp_end_value,
            )
            if decay_offset == 0:
                return base_decay

            def _shifted_exponential(count: jax.typing.ArrayLike) -> jax.Array:
                step = jnp.asarray(count)
                return jnp.asarray(base_decay(step + jnp.asarray(decay_offset, dtype=step.dtype)))

            return _shifted_exponential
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
    lr_step_offset: int = 0,
) -> tuple[optax.GradientTransformation, optax.OptState]:
    if optimizer_name not in _OPTIMIZER_SPECS:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    if steps <= 0 or one_iter_size <= 0 or replay_ratio <= 0:
        raise ValueError(
            f"steps ({steps}), one_iter_size ({one_iter_size}), and replay_ratio ({replay_ratio}) "
            "must all be positive."
        )
    if (
        isinstance(lr_step_offset, bool)
        or not isinstance(lr_step_offset, int)
        or lr_step_offset < 0
    ):
        raise ValueError(f"lr_step_offset must be a non-negative integer, got {lr_step_offset!r}")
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
    total_grad_steps = max(1, lr_step_offset + steps * one_iter_size * replay_ratio)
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
        lr_step_offset=lr_step_offset,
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
