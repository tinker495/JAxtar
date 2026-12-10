import jax.numpy as jnp
from flax import linen as nn

from neural_util.basemodel import DistanceModel
from neural_util.blueprint import ConvResSpec
from neural_util.dtypes import DTYPE, PARAM_DTYPE
from neural_util.modules import ConvResBlock, ResBlock, apply_norm, get_norm_fn


class ConvResModel(DistanceModel):
    """Conv stem and residual block over a 2D board, then a dense residual block."""

    cfg: ConvResSpec = ConvResSpec()

    @nn.compact
    def get_logits(self, x, training=False, mask=None):
        cfg = self.cfg
        norm_fn = get_norm_fn(cfg.norm_fn)
        block_norm_fn = get_norm_fn(cfg.block_norm_fn or cfg.norm_fn)
        x = nn.Conv(
            cfg.channels, (3, 3), strides=1, padding="SAME", dtype=DTYPE, param_dtype=PARAM_DTYPE
        )(x)
        x = apply_norm(norm_fn, x, training, mask=mask)
        x = nn.relu(x)
        x = ConvResBlock(cfg.channels, (3, 3), strides=1, norm_fn=block_norm_fn)(
            x, training, mask=mask
        )
        x = jnp.reshape(x, (x.shape[0], -1))
        x = nn.Dense(cfg.dense_dim, dtype=DTYPE, param_dtype=PARAM_DTYPE)(x)
        x = apply_norm(norm_fn, x, training, mask=mask)
        x = nn.relu(x)
        x = ResBlock(cfg.dense_dim, norm_fn=block_norm_fn)(x, training, mask=mask)
        return self.head_logits(
            nn.Dense(self.out_features, dtype=DTYPE, param_dtype=PARAM_DTYPE)(x)
        )
