from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

# Training log keys shared across heads, distance_train_builder, and CLI runners.
LOSS_DIFF_LOG_NAME = "Losses/diff"
PRED_LOG_NAME = "Metrics/pred"
TARGET_GAP_BEFORE_TAG = "Diagnostics/target_gap/before_update"


@jax.tree_util.register_pytree_node_class
class TrainLogInfo:
    def __init__(
        self,
        name: str,
        data: Any,
        log_mean: bool = True,
        log_histogram: bool = True,
        *,
        mean_value: jax.Array | None = None,
        var_value: jax.Array | None = None,
    ):
        self.name = name
        self.data = data
        self.log_mean = log_mean
        self.log_histogram = log_histogram
        self._mean_value = mean_value
        self._var_value = var_value

    @property
    def short_name(self) -> str:
        return self.name.split("/")[-1]

    @property
    def mean_name(self) -> str:
        return f"{self.name}/mean" if self.log_histogram else self.name

    @property
    def histogram_name(self) -> str:
        return f"{self.name}/dist" if self.log_mean else self.name

    def tree_flatten(self):
        return (self.data, self._mean_value, self._var_value), (
            self.name,
            self.log_mean,
            self.log_histogram,
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        name, log_mean, log_histogram = aux_data
        data, mean_value, var_value = children
        return cls(
            name,
            data,
            log_mean,
            log_histogram,
            mean_value=mean_value,
            var_value=var_value,
        )

    @property
    def mean(self) -> jax.Array:
        if self._mean_value is not None:
            return jnp.mean(self._mean_value)
        return jnp.mean(self.data)

    @property
    def variance(self) -> jax.Array:
        if self._mean_value is None:
            return jnp.var(self.data)
        if self._var_value is None:
            raise ValueError(
                f"Second-moment statistics were not accumulated for TrainLogInfo({self.name!r})."
            )
        global_mean = jnp.mean(self._mean_value)
        # Law of total variance aggregates equal-size per-device shards without losing accuracy.
        return jnp.maximum(
            jnp.mean(self._var_value + jnp.square(self._mean_value - global_mean)),
            0.0,
        )

    @property
    def std(self) -> jax.Array:
        return jnp.sqrt(self.variance)

    @property
    def rms(self) -> jax.Array:
        if self._mean_value is None:
            return jnp.sqrt(jnp.mean(jnp.square(self.data)))
        if self._var_value is None:
            raise ValueError(
                f"Second-moment statistics were not accumulated for TrainLogInfo({self.name!r})."
            )
        # var + mean^2 sums non-negative terms and matches E[x^2] across equal-size device shards.
        return jnp.sqrt(jnp.maximum(jnp.mean(self._var_value + jnp.square(self._mean_value)), 0.0))
