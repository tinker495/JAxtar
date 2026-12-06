from abc import ABC, abstractmethod
from typing import Any

import jax
from aqt.jax.v2.flax import aqt_flax
from flax import linen as nn

from neural_util.aqt_utils import build_aqt_dot_general
from neural_util.dtypes import HEAD_DTYPE
from neural_util.heads import HLGHead, ScalarHead
from train_util.losses import LossName


class DistanceModel(ABC, nn.Module):
    """Backbone network whose output layer is sized, shaped and decoded by ``head``."""

    head: ScalarHead | HLGHead = ScalarHead()
    action_size: int = 1
    aqt_cfg: Any = None
    quant_mode: Any = None

    @property
    def supports_row_independent_inference(self) -> bool:
        """Whether regrouping evaluation rows preserves each prediction; opt in explicitly."""
        return False

    @property
    def out_features(self) -> int:
        return self.head.out_features(self.action_size)

    def aqt_dot_general(self):
        if self.aqt_cfg is None:
            return None
        mode = self.quant_mode if self.quant_mode is not None else aqt_flax.QuantMode.TRAIN
        return build_aqt_dot_general(self.aqt_cfg, mode)

    def make_logit_scale(self) -> jax.Array | None:
        if not self.head.uses_logit_scale:
            return None
        return self.param("logit_scale", nn.initializers.constant(1.0), (1,), HEAD_DTYPE)

    def head_logits(self, raw: jax.Array) -> jax.Array:
        """Shape the output layer from a compact ``get_logits``."""
        return self.head.shape_logits(raw, self.action_size, self.make_logit_scale())

    @abstractmethod
    def get_logits(self, x, training=False) -> jax.Array:
        pass

    def __call__(self, x, training=False) -> jax.Array:
        return self.head.decode(self.get_logits(x, training))

    def train_loss(
        self, x, target, actions=None, loss_type: LossName = "mse", loss_args=None, **kwargs
    ):
        logits = self.get_logits(x, training=True)
        return self.head.train_loss(logits, target, actions, loss_type, loss_args)

    def train_loss_and_values(
        self, x, target, actions=None, loss_type: LossName = "mse", loss_args=None, **kwargs
    ):
        """Run one forward pass to return per-sample loss, log infos, and decoded values."""
        logits = self.get_logits(x, training=True)
        loss, log_infos = self.head.train_loss(logits, target, actions, loss_type, loss_args)
        return loss, log_infos, self.head.decode(logits)
