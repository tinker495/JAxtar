from functools import partial

from flax import linen as nn

from neural_util.basemodel.base import DistanceModel
from neural_util.blueprint import ResMLPSpec
from neural_util.dtypes import DTYPE, HEAD_DTYPE, PARAM_DTYPE
from neural_util.modules import (
    MLP,
    KeelResBlock,
    PreActivationResBlock,
    Swiglu,
    get_activation_fn,
    get_norm_fn,
    get_resblock_fn,
    is_row_independent_mlp,
    preactivation_MLP,
)


class ResMLPModel(DistanceModel):
    cfg: ResMLPSpec = ResMLPSpec()

    @property
    def supports_row_independent_inference(self) -> bool:
        return self.aqt_cfg is None and is_row_independent_mlp(
            get_norm_fn(self.cfg.norm_fn),
            get_activation_fn(self.cfg.activation),
            get_resblock_fn(self.cfg.resblock_fn),
        )

    def setup(self):
        cfg = self.cfg
        norm_fn = get_norm_fn(cfg.norm_fn)
        activation = get_activation_fn(cfg.activation)
        resblock_fn = get_resblock_fn(cfg.resblock_fn)
        aqt_dg = self.aqt_dot_general()

        def projection(dim):
            if cfg.use_swiglu:
                return Swiglu(
                    dim,
                    norm_fn=norm_fn,
                    dtype=DTYPE,
                    param_dtype=PARAM_DTYPE,
                    dot_general_cls=aqt_dg,
                )
            return MLP(dim, norm_fn=norm_fn, activation=activation, dot_general_cls=aqt_dg)

        self.initial_mlp = projection(cfg.initial_dim)
        self.second_mlp = (
            projection(cfg.hidden_dim)
            if resblock_fn != PreActivationResBlock
            else nn.Dense(
                cfg.hidden_dim, dtype=DTYPE, param_dtype=PARAM_DTYPE, dot_general_cls=aqt_dg
            )
        )

        block_kwargs = {}
        fn = resblock_fn.func if isinstance(resblock_fn, partial) else resblock_fn
        if isinstance(fn, type) and issubclass(fn, KeelResBlock):
            block_kwargs["total_layers"] = cfg.Res_N
        if cfg.residual_swiglu_dim is not None:
            block_kwargs["swiglu_dim"] = cfg.residual_swiglu_dim

        def resblock(**dtype_kwargs):
            return resblock_fn(
                cfg.hidden_dim * cfg.hidden_node_multiplier,
                norm_fn=norm_fn,
                hidden_N=cfg.hidden_N,
                activation=activation,
                use_swiglu=cfg.use_swiglu,
                dot_general_cls=aqt_dg,
                **dtype_kwargs,
                **block_kwargs,
            )

        self.resblocks = [resblock() for _ in range(cfg.Res_N - cfg.tail_head_precision)]
        self.tail_head_resblocks = [
            resblock(dtype=HEAD_DTYPE, param_dtype=HEAD_DTYPE)
            for _ in range(cfg.tail_head_precision)
        ]
        # Head stays unquantized: cuBLASLt int8 GEMMs require 4-aligned dims and
        # action_size (e.g. 18) isn't, which crashes compilation on GPUs where XLA
        # can't fall back to Triton. The head is a negligible share of FLOPs anyway.
        self.final_dense = (
            preactivation_MLP(self.out_features, dtype=HEAD_DTYPE)
            if resblock_fn == PreActivationResBlock
            else nn.Dense(
                self.out_features, dtype=HEAD_DTYPE, kernel_init=nn.initializers.normal(stddev=0.01)
            )
        )
        self.logit_scale = self.make_logit_scale()

    def get_logits(self, x, training=False):
        x = self.initial_mlp(x, training)
        if isinstance(self.second_mlp, nn.Dense):
            x = self.second_mlp(x)
        else:
            x = self.second_mlp(x, training)

        for resblock in self.resblocks:
            x = resblock(x, training)
        for resblock in self.tail_head_resblocks:
            x = resblock(x, training)

        if isinstance(self.final_dense, nn.Dense):
            x = self.final_dense(x.astype(HEAD_DTYPE))
        else:
            x = self.final_dense(x, training)
        return self.head.shape_logits(x, self.action_size, self.logit_scale)
