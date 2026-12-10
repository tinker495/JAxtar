from functools import partial
from typing import Any, Callable

import flax.linen as nn
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from .dtypes import DTYPE, PARAM_DTYPE
from .norm import BatchReNorm, DyTan

DEFAULT_NORM_FN = partial(nn.BatchNorm, param_dtype=PARAM_DTYPE)


# Norm application helper to handle BatchNorm/BatchReNorm running stats.
def apply_norm(norm_fn, x, training, mask=None):
    if norm_fn is None:
        return x
    fn = norm_fn.func if isinstance(norm_fn, partial) else norm_fn
    if isinstance(fn, type) and issubclass(fn, (nn.BatchNorm, BatchReNorm)):
        if mask is None:
            return norm_fn()(x, use_running_average=not training)
        norm_mask = jnp.asarray(mask, dtype=jnp.bool_).reshape((x.shape[0],) + (1,) * (x.ndim - 1))
        return norm_fn()(x, use_running_average=not training, mask=norm_mask)
    return norm_fn()(x)


# Norm function registry for config-driven selection
NORM_FN_REGISTRY = {
    "batch": partial(nn.BatchNorm, param_dtype=PARAM_DTYPE),
    "batch0999": partial(nn.BatchNorm, momentum=0.999, param_dtype=PARAM_DTYPE),
    "batchrenorm": partial(BatchReNorm, param_dtype=PARAM_DTYPE),
    "batchrenorm0999": partial(BatchReNorm, momentum=0.999, param_dtype=PARAM_DTYPE),
    "instance": partial(nn.InstanceNorm, param_dtype=PARAM_DTYPE),
    "layer": partial(nn.LayerNorm, param_dtype=PARAM_DTYPE),
    "group": partial(nn.GroupNorm, param_dtype=PARAM_DTYPE),
    "rms": partial(nn.RMSNorm, param_dtype=PARAM_DTYPE),
    "dytan": partial(DyTan, param_dtype=PARAM_DTYPE),
}


def get_norm_fn(norm_name_or_fn=None):
    if norm_name_or_fn is None:
        return DEFAULT_NORM_FN
    if callable(norm_name_or_fn):
        return norm_name_or_fn
    if isinstance(norm_name_or_fn, str):
        key = norm_name_or_fn.lower()
        if key in NORM_FN_REGISTRY:
            return NORM_FN_REGISTRY[key]
        raise ValueError(
            f"Unknown norm_fn: {norm_name_or_fn}. Available: {list(NORM_FN_REGISTRY.keys())}"
        )
    raise TypeError(f"norm_fn must be a string or callable, got {type(norm_name_or_fn)}")


class Trueswish(nn.Module):
    @nn.compact
    def __call__(self, x, training=False):
        Beta = self.param("beta", nn.initializers.ones, (x.shape[-1],))
        Beta = Beta.astype(x.dtype)
        return x * nn.sigmoid(x * Beta)


class Swiglu(nn.Module):
    node_size: int | None = None
    param_size_equal: bool = True
    norm_fn: Callable[[], nn.Module] | None = None
    dtype: DTypeLike = DTYPE
    param_dtype: DTypeLike | None = None
    dot_general_cls: Any = None

    @nn.compact
    def __call__(self, x, training=False, mask=None):
        dtype = self.dtype
        param_dtype = self.param_dtype if self.param_dtype is not None else PARAM_DTYPE
        if self.node_size is None:
            node_size = x.shape[-1]
        else:
            node_size = self.node_size
        # Parameter-count matching with a 2-layer MLP (Dense -> Dense) of width H:
        # MLP params ~ d*H + H*d = 2*d*H (bias ignored)
        # SwiGLU params ~ d*(2*h) + h*d = 3*d*h  => h = (2/3)*H
        if self.param_size_equal:
            node_size = max(1, int(round(node_size * 2.0 / 3.0)))
        x = nn.Dense(
            2 * node_size,
            dtype=dtype,
            param_dtype=param_dtype,
            dot_general_cls=self.dot_general_cls,
        )(x)
        x, gate = jnp.split(x, 2, axis=-1)
        if self.norm_fn is not None:
            gate = apply_norm(self.norm_fn, gate, training, mask=mask)
        return x * Trueswish()(gate)


ACTIVATION_FN_REGISTRY = {
    "relu": nn.relu,
    "leaky_relu": nn.leaky_relu,
    "gelu": nn.gelu,
    "swish": lambda x: Trueswish()(x),
    "hard_swish": nn.hard_swish,
    "silu": nn.silu,
    "tanh": nn.tanh,
    "relu6": nn.relu6,
}


def get_activation_fn(activation_name_or_fn=None):
    if activation_name_or_fn is None:
        return nn.relu
    if callable(activation_name_or_fn):
        return activation_name_or_fn
    if isinstance(activation_name_or_fn, str):
        key = activation_name_or_fn.lower()
        if key in ACTIVATION_FN_REGISTRY:
            return ACTIVATION_FN_REGISTRY[key]
        raise ValueError(
            f"Unknown activation_fn: {activation_name_or_fn}. Available: {list(ACTIVATION_FN_REGISTRY.keys())}"
        )
    raise TypeError(
        f"activation_fn must be a string or callable, got {type(activation_name_or_fn)}"
    )


def get_resblock_fn(resblock_name_or_fn=None):
    if resblock_name_or_fn is None:
        return ResBlock
    if callable(resblock_name_or_fn):
        return resblock_name_or_fn
    if isinstance(resblock_name_or_fn, str):
        key = resblock_name_or_fn.lower()
        if key in RESBLOCK_REGISTRY:
            return RESBLOCK_REGISTRY[key]
        raise ValueError(
            f"Unknown resblock_fn: {resblock_name_or_fn}. Available: {list(RESBLOCK_REGISTRY.keys())}"
        )
    raise TypeError(f"resblock_fn must be a string or callable, got {type(resblock_name_or_fn)}")


# Multi-layer Perceptron
class MLP(nn.Module):
    hidden_dim: int = 1000
    norm_fn: Callable[[], nn.Module] | None = DEFAULT_NORM_FN
    activation: Callable[[jax.Array], jax.Array] = nn.relu
    param_dtype: DTypeLike = PARAM_DTYPE
    dot_general_cls: Any = None

    @nn.compact
    def __call__(self, x, training=False, mask=None):
        x = nn.Dense(
            self.hidden_dim,
            dtype=DTYPE,
            param_dtype=self.param_dtype,
            dot_general_cls=self.dot_general_cls,
        )(x)
        x = apply_norm(self.norm_fn, x, training, mask=mask)
        x = self.activation(x)
        return x


# Pre-activation Multi-layer Perceptron
class preactivation_MLP(nn.Module):
    hidden_dim: int = 1000
    norm_fn: Callable[[], nn.Module] | None = DEFAULT_NORM_FN
    activation: Callable[[jax.Array], jax.Array] = nn.relu
    dtype: DTypeLike = jnp.float32
    dot_general_cls: Any = None

    @nn.compact
    def __call__(self, x, training=False, mask=None):
        x = apply_norm(self.norm_fn, x, training, mask=mask)
        x = self.activation(x)
        x = nn.Dense(
            self.hidden_dim,
            dtype=self.dtype,
            kernel_init=nn.initializers.normal(stddev=0.01),
            dot_general_cls=self.dot_general_cls,
        )(x)
        return x


# Residual Block
class ResBlock(nn.Module):
    node_size: int
    hidden_N: int = 1
    norm_fn: Callable[[], nn.Module] | None = DEFAULT_NORM_FN
    activation: Callable[[jax.Array], jax.Array] = nn.relu
    use_swiglu: bool = False
    dtype: DTypeLike = DTYPE
    param_dtype: DTypeLike | None = None
    dot_general_cls: Any = None

    @nn.compact
    def __call__(self, x0, training=False, mask=None):
        dtype = self.dtype
        param_dtype = self.param_dtype if self.param_dtype is not None else PARAM_DTYPE
        x0_cast = x0.astype(dtype)
        x = x0_cast
        out_dim = x0.shape[-1]
        for _ in range(self.hidden_N):
            if self.use_swiglu:
                x = Swiglu(
                    self.node_size,
                    norm_fn=self.norm_fn,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    dot_general_cls=self.dot_general_cls,
                )(x, training, mask=mask)
            else:
                x = MLP(
                    self.node_size,
                    norm_fn=self.norm_fn,
                    activation=self.activation,
                    dot_general_cls=self.dot_general_cls,
                )(x, training, mask=mask)
        x = nn.Dense(
            out_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            dot_general_cls=self.dot_general_cls,
        )(x)
        x = apply_norm(self.norm_fn, x, training, mask=mask)
        return self.activation(x + x0_cast)


# Pre-activation Residual Block (improved version)
class PreActivationResBlock(nn.Module):
    node_size: int
    hidden_N: int = 1
    norm_fn: Callable[[], nn.Module] | None = DEFAULT_NORM_FN
    activation: Callable[[jax.Array], jax.Array] = nn.relu
    use_swiglu: bool = False
    zero_init_last: bool = True
    dtype: DTypeLike = DTYPE
    param_dtype: DTypeLike | None = None
    dot_general_cls: Any = None

    @nn.compact
    def __call__(self, x0, training=False, mask=None):
        dtype = self.dtype
        param_dtype = self.param_dtype if self.param_dtype is not None else PARAM_DTYPE
        x0_cast = x0.astype(dtype)
        out_dim = x0.shape[-1]
        # Pre-activation: Norm -> Activation -> Dense
        x = apply_norm(self.norm_fn, x0_cast, training, mask=mask)
        x = self.activation(x)
        for _ in range(self.hidden_N):
            if self.use_swiglu:
                x = Swiglu(
                    self.node_size,
                    norm_fn=self.norm_fn,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    dot_general_cls=self.dot_general_cls,
                )(x, training, mask=mask)
            else:
                x = MLP(
                    self.node_size,
                    norm_fn=self.norm_fn,
                    activation=self.activation,
                    dot_general_cls=self.dot_general_cls,
                )(x, training, mask=mask)

        if self.zero_init_last:
            x = nn.Dense(
                out_dim,
                dtype=dtype,
                param_dtype=param_dtype,
                kernel_init=nn.initializers.zeros,
                dot_general_cls=self.dot_general_cls,
            )(x)
        else:
            x = nn.Dense(
                out_dim,
                dtype=dtype,
                param_dtype=param_dtype,
                dot_general_cls=self.dot_general_cls,
            )(x)
        # Identity shortcut connection
        return x0_cast + x


# Delta Residual Block (Deep Delta Learning)
class DeltaResBlock(nn.Module):
    node_size: int
    hidden_N: int = 1
    norm_fn: Callable[[], nn.Module] | None = DEFAULT_NORM_FN
    activation: Callable[[jax.Array], jax.Array] = nn.relu
    use_swiglu: bool = False
    gate_hidden_dim: int = 128
    eps_k: float = 1e-6
    dtype: DTypeLike = DTYPE
    param_dtype: DTypeLike | None = None
    dot_general_cls: Any = None

    def _branch_mlp(self, x, out_dim, training, mask=None):
        dtype = self.dtype
        param_dtype = self.param_dtype if self.param_dtype is not None else PARAM_DTYPE
        for _ in range(self.hidden_N):
            if self.use_swiglu:
                x = Swiglu(
                    self.node_size,
                    norm_fn=self.norm_fn,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    dot_general_cls=self.dot_general_cls,
                )(x, training, mask=mask)
            else:
                x = MLP(
                    self.node_size,
                    norm_fn=self.norm_fn,
                    activation=self.activation,
                    dot_general_cls=self.dot_general_cls,
                )(x, training, mask=mask)
        x = nn.Dense(
            out_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            dot_general_cls=self.dot_general_cls,
        )(x)
        return x

    @nn.compact
    def __call__(self, x0, training=False, mask=None):
        dtype = self.dtype
        x = x0.astype(dtype)
        if x.ndim == 2:
            pool_d = x
            pool_v = jnp.mean(x, axis=-1, keepdims=True)
            dv = 1
        elif x.ndim == 3:
            pool_d = jnp.mean(x, axis=-1)
            pool_v = jnp.mean(x, axis=-2)
            dv = x.shape[-1]
        else:
            raise ValueError(f"DeltaResBlock expects 2D or 3D input, got shape {x.shape}")

        k = self._branch_mlp(
            pool_d, x.shape[-2] if x.ndim == 3 else x.shape[-1], training, mask=mask
        )
        k = k / (jnp.linalg.norm(k, axis=-1, keepdims=True) + self.eps_k)

        v = self._branch_mlp(pool_v, dv, training, mask=mask)

        param_dtype = self.param_dtype if self.param_dtype is not None else PARAM_DTYPE
        beta_hidden = nn.Dense(
            self.gate_hidden_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            dot_general_cls=self.dot_general_cls,
        )(pool_d)
        beta_hidden = jnp.tanh(beta_hidden)
        beta = nn.Dense(
            1,
            dtype=dtype,
            param_dtype=param_dtype,
            dot_general_cls=self.dot_general_cls,
        )(beta_hidden)
        beta = 2.0 * nn.sigmoid(beta).squeeze(-1)

        if x.ndim == 2:
            proj = jnp.sum(k * x, axis=-1, keepdims=True)
            update = k * (v - proj)
            x = x + beta[:, None] * update
        else:
            proj = jnp.einsum("bd,bdv->bv", k, x)
            update = k[:, :, None] * (v - proj)[:, None, :]
            x = x + beta[:, None, None] * update

        return self.activation(x)


# Keel Residual Block (Post-LayerNorm Is Back: Stable, ExpressivE, and Deep)
class KeelResBlock(nn.Module):
    node_size: int
    hidden_N: int = 1
    norm_fn: Callable[[], nn.Module] | None = DEFAULT_NORM_FN
    activation: Callable[[jax.Array], jax.Array] = nn.relu
    use_swiglu: bool = False
    dtype: DTypeLike = DTYPE
    param_dtype: DTypeLike | None = None
    dot_general_cls: Any = None

    # Keel specific arguments
    total_layers: int = 1

    @nn.compact
    def __call__(self, x0, training=False, mask=None):
        dtype = self.dtype
        param_dtype = self.param_dtype if self.param_dtype is not None else PARAM_DTYPE
        x0_cast = x0.astype(dtype)
        out_dim = x0.shape[-1]

        # Branch function F(x)
        # In Keel, input to F is always LN(x) (Residual Branch Normalization)
        def branch_fn(x):
            for _ in range(self.hidden_N):
                if self.use_swiglu:
                    x = Swiglu(
                        self.node_size,
                        norm_fn=self.norm_fn,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        dot_general_cls=self.dot_general_cls,
                    )(x, training, mask=mask)
                else:
                    x = MLP(
                        self.node_size,
                        norm_fn=self.norm_fn,
                        activation=self.activation,
                        dot_general_cls=self.dot_general_cls,
                    )(x, training, mask=mask)

            x = nn.Dense(
                out_dim,
                dtype=dtype,
                param_dtype=param_dtype,
                dot_general_cls=self.dot_general_cls,
            )(x)
            return x

        # Standard Keel sub-layer logic (Simplified: applied to ALL layers)
        # x_{l+1} = LN_out(alpha * x_l + F(LN_in(x_l)))

        # 1. LN_in
        x_norm = apply_norm(self.norm_fn, x0_cast, training, mask=mask)

        # 2. F(LN_in(x))
        fx = branch_fn(x_norm)

        # 3. alpha * x + F
        alpha = self.total_layers
        x_combined = alpha * x0_cast + fx

        # 4. LN_out
        return apply_norm(self.norm_fn, x_combined, training, mask=mask)


# ResBlock type registry for config-driven selection
RESBLOCK_REGISTRY = {
    "standard": ResBlock,
    "preactivation": PreActivationResBlock,
    "delta": DeltaResBlock,
    "keel": KeelResBlock,
}


# New registry entries require a separate review before allowing evaluation regrouping.
_ROW_INDEPENDENT_NORM_FNS = (
    None,
    DEFAULT_NORM_FN,
    NORM_FN_REGISTRY["batch"],
    NORM_FN_REGISTRY["batch0999"],
    NORM_FN_REGISTRY["batchrenorm"],
    NORM_FN_REGISTRY["batchrenorm0999"],
    NORM_FN_REGISTRY["instance"],
    NORM_FN_REGISTRY["layer"],
    NORM_FN_REGISTRY["group"],
    NORM_FN_REGISTRY["rms"],
    NORM_FN_REGISTRY["dytan"],
)
_ROW_INDEPENDENT_ACTIVATION_FNS = (
    ACTIVATION_FN_REGISTRY["relu"],
    ACTIVATION_FN_REGISTRY["leaky_relu"],
    ACTIVATION_FN_REGISTRY["gelu"],
    ACTIVATION_FN_REGISTRY["swish"],
    ACTIVATION_FN_REGISTRY["hard_swish"],
    ACTIVATION_FN_REGISTRY["silu"],
    ACTIVATION_FN_REGISTRY["tanh"],
    ACTIVATION_FN_REGISTRY["relu6"],
)
_ROW_INDEPENDENT_RESBLOCK_FNS = (ResBlock, PreActivationResBlock, DeltaResBlock, KeelResBlock)


def is_row_independent_mlp(norm_fn: object, activation: object, resblock_fn: object) -> bool:
    return (
        any(norm_fn is fn for fn in _ROW_INDEPENDENT_NORM_FNS)
        and any(activation is fn for fn in _ROW_INDEPENDENT_ACTIVATION_FNS)
        and any(resblock_fn is fn for fn in _ROW_INDEPENDENT_RESBLOCK_FNS)
    )


# Conv Residual Block
class ConvResBlock(nn.Module):
    filters: int
    kernel_size: int | tuple[int, ...]
    strides: int
    hidden_N: int = 1
    norm_fn: Callable[[], nn.Module] | None = DEFAULT_NORM_FN
    activation: Callable[[jax.Array], jax.Array] = nn.relu
    param_dtype: DTypeLike = PARAM_DTYPE

    @nn.compact
    def __call__(self, x0, training=False, mask=None):
        x = x0
        for _ in range(self.hidden_N):
            x = nn.Conv(
                self.filters,
                self.kernel_size,
                strides=self.strides,
                padding="SAME",
                dtype=DTYPE,
                param_dtype=self.param_dtype,
            )(x)
            x = apply_norm(self.norm_fn, x, training, mask=mask)
            x = self.activation(x)
        x = nn.Conv(
            self.filters,
            self.kernel_size,
            strides=self.strides,
            padding="SAME",
            dtype=DTYPE,
            param_dtype=self.param_dtype,
        )(x)
        x = apply_norm(self.norm_fn, x, training, mask=mask)
        return self.activation(x + x0)
