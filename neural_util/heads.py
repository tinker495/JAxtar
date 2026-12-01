"""Distance heads: the width, decoding and training loss of a backbone's output layer."""

from __future__ import annotations

from abc import abstractmethod
from typing import Annotated, ClassVar, Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax
from pydantic import BaseModel, ConfigDict, Field

from train_util.losses import LossName, loss_from_diff
from train_util.train_logs import TrainLogInfo


class Head(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    # Backbones create a learned ``logit_scale`` parameter for heads that ask for one.
    uses_logit_scale: ClassVar[bool] = False

    @abstractmethod
    def out_features(self, action_size: int) -> int:
        pass

    @abstractmethod
    def shape_logits(
        self, raw: jax.Array, action_size: int, logit_scale: jax.Array | None
    ) -> jax.Array:
        pass

    @abstractmethod
    def decode(self, logits: jax.Array) -> jax.Array:
        """Map shaped logits to one distance per action, ``[B, action_size]``."""

    @abstractmethod
    def train_loss(
        self, logits, target, actions, loss_type: LossName, loss_args
    ) -> tuple[jax.Array, tuple[TrainLogInfo, ...]]:
        pass


class ScalarHead(Head):
    kind: Literal["scalar"] = "scalar"

    def out_features(self, action_size: int) -> int:
        return action_size

    def shape_logits(self, raw, action_size, logit_scale):
        return raw

    def decode(self, logits):
        return logits

    def train_loss(self, logits, target, actions, loss_type, loss_args):
        if actions is not None:
            pred = jnp.take_along_axis(logits, actions, axis=1)
        else:
            pred = logits.squeeze(1)

        diff = target - pred
        loss = loss_from_diff(diff, loss=loss_type, loss_args=loss_args)
        log_infos = (
            TrainLogInfo("Metrics/pred", pred),
            TrainLogInfo("Losses/diff", diff, log_mean=False),
            TrainLogInfo("Losses/mae", jnp.abs(diff), log_histogram=False),
            TrainLogInfo("Losses/mse", jnp.mean(diff**2), log_histogram=False),
            TrainLogInfo("Losses/loss", loss, log_histogram=False),
        )
        return loss, log_infos


class HLGHead(Head):
    """Histogram loss with Gaussian targets over evenly spaced distance bins."""

    uses_logit_scale: ClassVar[bool] = True
    kind: Literal["hlg"] = "hlg"
    categorial_n: int = 100
    vmin: float = -1.0
    vmax: float = 30.0
    sigma: float = 1.5

    def _support(self) -> tuple[np.ndarray, np.ndarray, float]:
        bins = np.linspace(self.vmin, self.vmax, self.categorial_n + 1)
        centers = ((bins[:-1] + bins[1:]) / 2).reshape(1, 1, -1)
        return bins, centers, self.sigma * (bins[1] - bins[0])

    def out_features(self, action_size: int) -> int:
        return action_size * self.categorial_n

    def shape_logits(self, raw, action_size, logit_scale):
        if logit_scale is None:
            raise ValueError("HLG heads need the backbone's logit_scale parameter.")
        return raw.reshape(raw.shape[0], action_size, self.categorial_n) * logit_scale

    def decode(self, logits):
        _, centers, _ = self._support()
        return jnp.sum(jax.nn.softmax(logits, axis=-1) * centers, axis=-1)

    def train_loss(self, logits, target, actions, loss_type, loss_args):
        categorial_bins, categorial_centers, sigma = self._support()

        def f(target):
            # Clamp to the reachable range; epsilon guards against boundary noise.
            min_center = categorial_centers[0, 0, 0]
            max_center = categorial_centers[0, 0, -1]
            target = jnp.clip(target, min_center + 1e-4, max_center - 1e-4)

            def get_expectation(mu):
                cdf_evals = jax.scipy.special.erf((categorial_bins - mu) / (jnp.sqrt(2) * sigma))
                z = cdf_evals[-1] - cdf_evals[0]
                bin_probs = (cdf_evals[1:] - cdf_evals[:-1]) / z
                return jnp.sum(bin_probs * categorial_centers)

            # One Newton step shifts the Gaussian so the truncated mean equals the target.
            exp = get_expectation(target)
            diff = exp - target
            grad = jax.grad(get_expectation)(target)
            grad = jnp.where(jnp.abs(grad) < 1e-6, 1.0, grad)
            mu_new = target - diff / grad

            cdf_evals = jax.scipy.special.erf((categorial_bins - mu_new) / (jnp.sqrt(2) * sigma))
            z = cdf_evals[-1] - cdf_evals[0]
            bin_probs = cdf_evals[1:] - cdf_evals[:-1]
            return bin_probs / z

        pred_actions = self.decode(logits)

        if actions is None:
            logits = logits.squeeze(1)
            pred = pred_actions.squeeze(1)
        else:
            actions = actions.reshape(logits.shape[0])
            target = target.reshape(logits.shape[0])
            logits = jnp.take_along_axis(logits, actions[:, None, None], axis=1).squeeze(1)
            pred = jnp.take_along_axis(pred_actions, actions[:, None], axis=1).squeeze(1)

        target_probs = jax.vmap(f)(target)
        sce = optax.softmax_cross_entropy(logits, target_probs)
        diff = target - pred
        log_infos = (
            TrainLogInfo("Metrics/pred", pred),
            TrainLogInfo("Losses/sce", sce, log_histogram=False),
            TrainLogInfo("Losses/loss", sce, log_histogram=False),
            TrainLogInfo("Losses/diff", diff, log_mean=False),
            TrainLogInfo("Losses/mae", jnp.abs(diff), log_histogram=False),
            TrainLogInfo("Losses/mse", jnp.mean(diff**2), log_histogram=False),
        )
        return sce, log_infos


HeadSpec = Annotated[ScalarHead | HLGHead, Field(discriminator="kind")]
