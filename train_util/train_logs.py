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
        data,
        log_mean: bool = True,
        log_histogram: bool = True,
    ):
        self.name = name
        self.data = data
        self.log_mean = log_mean
        self.log_histogram = log_histogram

    @property
    def short_name(self):
        return self.name.split("/")[-1]

    @property
    def mean_name(self):
        return f"{self.name}/mean" if self.log_histogram else self.name

    @property
    def histogram_name(self):
        return f"{self.name}/dist" if self.log_mean else self.name

    def tree_flatten(self):
        return (self.data,), (
            self.name,
            self.log_mean,
            self.log_histogram,
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        name, log_mean, log_histogram = aux_data
        return cls(
            name,
            children[0],
            log_mean,
            log_histogram,
        )

    @property
    def mean(self):
        return jnp.mean(self.data)
