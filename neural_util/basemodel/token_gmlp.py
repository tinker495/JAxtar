"""Row-independent BatchNorm-free SwiGLU and discrete-variable Token-gMLP distance models."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import linen as nn
from jax.experimental import checkify

from neural_util.basemodel.base import DistanceModel
from neural_util.blueprint import SwiGLUResMLPSpec, TokenGMLPSpec
from neural_util.dtypes import DTYPE, HEAD_DTYPE, PARAM_DTYPE


class _PreRMSNormSwiGLUResBlock(nn.Module):
    """Row-independent Pre-RMSNorm SwiGLU residual block with bias-free bf16 projections."""

    dim: int
    ff_dim: int
    dot_general_cls: Any = None

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        h = nn.RMSNorm(dtype=DTYPE, param_dtype=PARAM_DTYPE, name="norm")(x)
        gate_up = nn.Dense(
            2 * self.ff_dim,
            use_bias=False,
            dtype=DTYPE,
            param_dtype=PARAM_DTYPE,
            dot_general_cls=self.dot_general_cls,
            name="gate_up",
        )(h)
        gate, up = jnp.split(gate_up, 2, axis=-1)
        out = nn.Dense(
            self.dim,
            use_bias=False,
            dtype=DTYPE,
            param_dtype=PARAM_DTYPE,
            dot_general_cls=self.dot_general_cls,
            name="down",
        )(nn.silu(gate) * up)
        return (x + out).astype(DTYPE)


class _GatedTokenMixBlock(nn.Module):
    """O(T^2 * d_e) spatial-gating mixer across fixed-length discrete variable slots."""

    num_tokens: int
    d_e: int
    dot_general_cls: Any = None

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        h = nn.RMSNorm(dtype=DTYPE, param_dtype=PARAM_DTYPE, name="norm")(x)
        u, v = jnp.split(
            nn.Dense(
                2 * self.d_e,
                use_bias=False,
                dtype=DTYPE,
                param_dtype=PARAM_DTYPE,
                dot_general_cls=self.dot_general_cls,
                name="in",
            )(h),
            2,
            axis=-1,
        )
        v = nn.RMSNorm(dtype=DTYPE, param_dtype=PARAM_DTYPE, name="gate_norm")(v)
        w_tok = self.param(
            "w_tok",
            nn.initializers.normal(stddev=0.02),
            (self.num_tokens, self.num_tokens),
            PARAM_DTYPE,
        ).astype(DTYPE)
        b_tok = self.param("b_tok", nn.initializers.ones, (self.num_tokens, 1), PARAM_DTYPE).astype(
            DTYPE
        )
        gate = jnp.einsum("btd,ts->bsd", v, w_tok) + b_tok[None, :, :]
        out = nn.Dense(
            self.d_e,
            use_bias=False,
            dtype=DTYPE,
            param_dtype=PARAM_DTYPE,
            dot_general_cls=self.dot_general_cls,
            name="out",
        )(nn.silu(u) * gate)
        return (x + out).astype(DTYPE)


class SwiGLUResMLPModel(DistanceModel):
    """Flat BatchNorm-free Pre-RMSNorm SwiGLU residual MLP."""

    cfg: SwiGLUResMLPSpec = SwiGLUResMLPSpec()

    @property
    def supports_row_independent_inference(self) -> bool:
        return self.aqt_cfg is None

    @nn.compact
    def get_logits(self, x: jax.Array, training: bool = False) -> jax.Array:
        del training
        if x.ndim != 2:
            raise ValueError(f"SwiGLUResMLPModel expects 2D input (B, D), got {x.shape}.")
        cfg = self.cfg
        aqt_dg = self.aqt_dot_general()
        h = nn.Dense(
            cfg.dim,
            use_bias=False,
            dtype=DTYPE,
            param_dtype=PARAM_DTYPE,
            dot_general_cls=aqt_dg,
            name="in",
        )(x.astype(DTYPE))
        for i in range(cfg.num_blocks):
            h = _PreRMSNormSwiGLUResBlock(
                dim=cfg.dim, ff_dim=cfg.ff_dim, dot_general_cls=aqt_dg, name=f"block_{i}"
            )(h)
        h = nn.RMSNorm(dtype=HEAD_DTYPE, param_dtype=PARAM_DTYPE, name="head_norm")(h)
        return self.head_logits(
            nn.Dense(
                self.out_features,
                dtype=HEAD_DTYPE,
                param_dtype=PARAM_DTYPE,
                kernel_init=nn.initializers.normal(stddev=0.01),
                name="head",
            )(h)
        )


class _TokenGMLPSwiGLUCore(nn.Module):
    cfg: TokenGMLPSpec
    out_features: int
    vocab_size: int
    dot_general_cls: Any = None

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        bsz, num_tokens = x.shape
        # The position-wise contraction avoids scatter-add contention in the embedding gradient.
        oh = jax.nn.one_hot(x, self.vocab_size, dtype=DTYPE)
        w_emb = self.param(
            "w_emb",
            nn.initializers.normal(stddev=0.02),
            (num_tokens, self.vocab_size, self.cfg.d_e),
            PARAM_DTYPE,
        ).astype(DTYPE)
        h = jnp.einsum("btv,tvd->btd", oh, w_emb)
        for i in range(self.cfg.mixer_layers):
            h = _GatedTokenMixBlock(
                num_tokens=num_tokens,
                d_e=self.cfg.d_e,
                dot_general_cls=self.dot_general_cls,
                name=f"mixer_{i}",
            )(h)
        h = nn.RMSNorm(dtype=DTYPE, param_dtype=PARAM_DTYPE, name="flat_norm")(h)
        v = h.reshape((bsz, num_tokens * self.cfg.d_e))
        v = nn.Dense(
            self.cfg.dim,
            use_bias=False,
            dtype=DTYPE,
            param_dtype=PARAM_DTYPE,
            dot_general_cls=self.dot_general_cls,
            name="in",
        )(v)
        for i in range(self.cfg.num_blocks):
            v = _PreRMSNormSwiGLUResBlock(
                dim=self.cfg.dim,
                ff_dim=self.cfg.ff_dim,
                dot_general_cls=self.dot_general_cls,
                name=f"block_{i}",
            )(v)
        v = nn.RMSNorm(dtype=HEAD_DTYPE, param_dtype=PARAM_DTYPE, name="head_norm")(v)
        return nn.Dense(
            self.out_features,
            dtype=HEAD_DTYPE,
            param_dtype=PARAM_DTYPE,
            kernel_init=nn.initializers.normal(stddev=0.01),
            name="head",
        )(v)


class TokenGMLPSwiGLUModel(DistanceModel):
    """Predict from integer IDs in [0, vocab_size).

    Out-of-range IDs raise eagerly or through checkify. Under ordinary JIT their rows return NaN.
    """

    cfg: TokenGMLPSpec = TokenGMLPSpec()
    # Derived from the puzzle by the token encoder, so it is not part of the blueprint.
    vocab_size: int = 6

    @property
    def supports_row_independent_inference(self) -> bool:
        return self.aqt_cfg is None

    @nn.compact
    def get_logits(self, x: jax.Array, training: bool = False) -> jax.Array:
        if x.ndim != 2:
            raise ValueError(
                f"TokenGMLPSwiGLUModel expects 2D integer tokens (B, T), got {x.shape}."
            )
        if not jnp.issubdtype(x.dtype, jnp.integer):
            raise TypeError(f"Token IDs must have integer dtype, got {x.dtype}.")
        cfg = self.cfg

        if self.vocab_size > jnp.iinfo(x.dtype).max:
            x = x.astype(jnp.promote_types(x.dtype, jnp.int32))
        valid = jnp.all((x >= 0) & (x < self.vocab_size), axis=1, keepdims=True)
        all_valid = jnp.all(valid)
        if not isinstance(all_valid, jax.core.Tracer) and not bool(all_valid):
            raise ValueError(f"Token IDs must be in [0, {self.vocab_size}).")
        checkify.debug_check(all_valid, "Token ID outside the model vocabulary")

        core = _TokenGMLPSwiGLUCore(
            cfg=cfg,
            out_features=self.out_features,
            vocab_size=self.vocab_size,
            dot_general_cls=self.aqt_dot_general(),
            name="core",
        )

        bsz = x.shape[0]
        chunk = cfg.eval_chunk_size
        # Regroup rows only when predictions are independent of batch composition and RNG.
        if not training and self.supports_row_independent_inference and 0 < chunk < bsz:
            n_full = bsz // chunk
            rem = bsz % chunk
            chunks = x[: n_full * chunk].reshape((n_full, chunk, x.shape[1]))
            parts = [core(chunks[0])]
            if n_full > 1:
                _, rest = jax.lax.scan(lambda _, c: (None, core(c)), None, chunks[1:])
                parts.append(rest.reshape(((n_full - 1) * chunk, self.out_features)))
            if rem > 0:
                parts.append(core(x[n_full * chunk :]))
            raw = jnp.concatenate(parts, axis=0)
        else:
            raw = core(x)
        logits = self.head_logits(raw)
        mask = valid.reshape(valid.shape + (1,) * (logits.ndim - 2))
        return jnp.where(mask, logits, jnp.nan)
