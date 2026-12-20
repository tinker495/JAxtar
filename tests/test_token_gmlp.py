"""Token-gMLP dispatch purity and out-of-range token contract specifications requested and approved by tinker495."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import pytest
from jax.experimental import checkify

from neural_util.basemodel.token_gmlp import TokenGMLPSwiGLUModel
from neural_util.blueprint import TokenGMLPSpec
from neural_util.heads import HLGHead, ScalarHead

_VOCAB_SIZE = 6
_HEAD_CASES = [
    pytest.param(ScalarHead(), id="scalar"),
    pytest.param(HLGHead(), id="hlg"),
]


def _build_small_model(
    head: ScalarHead | HLGHead,
) -> tuple[TokenGMLPSwiGLUModel, Any, jax.Array]:
    model = TokenGMLPSwiGLUModel(
        cfg=TokenGMLPSpec(d_e=8, mixer_layers=1, dim=32, ff_dim=32, num_blocks=1),
        head=head,
        action_size=12,
        vocab_size=_VOCAB_SIZE,
    )
    x_valid = jnp.array([[0, 1, 2, 3], [5, 4, 3, 2]], dtype=jnp.uint8)
    params = model.init(jax.random.PRNGKey(0), x_valid)
    return model, params, x_valid


# Author: tinker495.
# checkify.debug_check injects an unconditional ErrorEffect into the traced jaxpr even when
# debug=True, forcing single jax.jit(model.apply) host calls off JAX's C++ fast-path dispatch.
# Asserting an empty effect set locks in pure, effect-free JIT dispatch for both heads.
@pytest.mark.parametrize("head", _HEAD_CASES)
def test_token_gmlp_jit_has_no_effects(head: ScalarHead | HLGHead) -> None:
    model, params, x_valid = _build_small_model(head)
    traced = jax.jit(lambda p, x: model.apply(p, x, training=False)).trace(params, x_valid)
    assert traced.jaxpr.effects == set()


# Author: tinker495.
# Outside JIT, out-of-range token IDs (< 0 or >= vocab_size) must fail fast with a ValueError
# instead of silently collapsing to zero one-hot rows or returning masked NaN predictions.
@pytest.mark.parametrize("head", _HEAD_CASES)
def test_token_gmlp_eager_oor_raises_value_error(head: ScalarHead | HLGHead) -> None:
    model, params, _ = _build_small_model(head)
    x_neg = jnp.array([[0, -1, 2, 3], [5, 4, 3, 2]], dtype=jnp.int32)
    x_hi = jnp.array([[0, _VOCAB_SIZE, 2, 3], [5, 4, 3, 2]], dtype=jnp.uint8)

    with pytest.raises(ValueError, match=rf"\[0, {_VOCAB_SIZE}\)"):
        model.apply(params, x_neg, training=False)
    with pytest.raises(ValueError, match=rf"\[0, {_VOCAB_SIZE}\)"):
        model.apply(params, x_hi, training=False)


# Author: tinker495.
# Under JIT, Python exceptions cannot fire on runtime values; out-of-range rows must therefore
# return all-NaN so invalid tokens are never mistaken for valid distance predictions, while
# sibling valid rows remain bit-identical to a clean batch and yield finite gradients.
@pytest.mark.parametrize("head", _HEAD_CASES)
def test_token_gmlp_jit_oor_returns_nan_and_preserves_valid_rows(
    head: ScalarHead | HLGHead,
) -> None:
    model, params, x_valid = _build_small_model(head)
    jitted_apply = jax.jit(lambda p, x: model.apply(p, x, training=False))
    out_valid = jitted_apply(params, x_valid)
    assert bool(jnp.all(jnp.isfinite(out_valid)))

    x_mixed_cases = (
        jnp.array([[0, -1, 2, 3], [5, 4, 3, 2]], dtype=jnp.int32),
        jnp.array([[0, _VOCAB_SIZE, 2, 3], [5, 4, 3, 2]], dtype=jnp.uint8),
    )
    for x_mixed in x_mixed_cases:
        out_mixed = jitted_apply(params, x_mixed)
        assert bool(jnp.all(jnp.isnan(out_mixed[0])))
        assert bool(jnp.array_equal(out_mixed[1], out_valid[1]))

        grads = jax.jit(jax.grad(lambda p: model.apply(p, x_mixed, training=False)[1].sum()))(
            params
        )
        assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree_util.tree_leaves(grads))


# Author: tinker495.
# JAX's checkify.nan_checks has no check rule for select_n (jnp.where), so bare NaN masking
# would return Error(None) for ScalarHead (identity decode) and get_logits. Routing masked logits
# through an IEEE-754 identity add_p ensures checkify.nan_checks catches OOR rows across both
# ScalarHead and HLGHead (and get_logits) under both jit(checkify) and checkify(jit).
@pytest.mark.parametrize("head", _HEAD_CASES)
def test_token_gmlp_checkify_nan_checks_catches_oor(head: ScalarHead | HLGHead) -> None:
    model, params, x_valid = _build_small_model(head)
    x_mixed_cases = (
        jnp.array([[0, -1, 2, 3], [5, 4, 3, 2]], dtype=jnp.int32),
        jnp.array([[0, _VOCAB_SIZE, 2, 3], [5, 4, 3, 2]], dtype=jnp.uint8),
    )
    callables = (
        lambda p, x: model.apply(p, x, training=False),
        lambda p, x: model.apply(p, x, training=False, method=model.get_logits),
    )

    for fn in callables:
        wrapped_variants = (
            jax.jit(checkify.checkify(fn, errors=checkify.nan_checks)),
            checkify.checkify(jax.jit(fn), errors=checkify.nan_checks),
        )
        for checked in wrapped_variants:
            err_ok, out_ok = checked(params, x_valid)
            err_ok.throw()
            assert bool(jnp.all(jnp.isfinite(out_ok)))

            for x_mixed in x_mixed_cases:
                err_bad, out_bad = checked(params, x_mixed)
                assert bool(jnp.all(jnp.isnan(out_bad[0])))
                with pytest.raises(checkify.JaxRuntimeError, match="(?i)nan"):
                    err_bad.throw()
