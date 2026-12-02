from typing import Any, Literal, Optional

import jax
import jax.numpy as jnp
import optax

PyTree = Any


def adamw(**kwargs: Any) -> optax.GradientTransformation:
    learning_rate = kwargs.pop("learning_rate", None)
    weight_decay = kwargs.pop("weight_decay", None)
    weight_decay_mask = kwargs.pop("weight_decay_mask", None)
    transforms = [optax.scale_by_adam(**kwargs)]
    if weight_decay is not None:
        transforms.append(optax.add_decayed_weights(weight_decay, weight_decay_mask))
    transforms.append(optax.scale_by_learning_rate(learning_rate))
    return optax.chain(*transforms)


def adoptw(
    learning_rate: float,
    weight_decay: float | None = None,
    weight_decay_mask: Optional[PyTree] = None,
    **adopt_kwargs: Any,
) -> optax.GradientTransformation:
    if weight_decay is not None:
        return optax.chain(
            optax.contrib.scale_by_adopt(
                **adopt_kwargs,
            ),
            optax.add_decayed_weights(weight_decay, weight_decay_mask),
            optax.scale_by_learning_rate(learning_rate),
        )
    else:
        return optax.chain(
            optax.contrib.scale_by_adopt(
                **adopt_kwargs,
            ),
            optax.scale_by_learning_rate(learning_rate),
        )


OPTIMIZERS = {
    "adam": adamw,
    "schedule_free_adamw": optax.contrib.schedule_free_adamw,
    "nadam": lambda **kwargs: adamw(
        nesterov=True,
        **kwargs,
    ),
    "adopt": adoptw,
    "nadopt": lambda **kwargs: adoptw(nesterov=True, **kwargs),
    "muon": optax.contrib.muon,
    "rmsprop": optax.rmsprop,
    "prodigy": optax.contrib.prodigy,
    "lamb_adam": optax.lamb,
}


LrScheduleType = Literal["exponential", "cosine", "constant"]


def resolve_lr_schedule_type(optimizer_name: str, label: str) -> LrScheduleType:
    """Resolve the default LR schedule from the optimizer and target generation label."""
    if "schedule_free" in optimizer_name:
        return "constant"
    return "cosine" if label == "diffusion" else "exponential"


def init_optimizer_state(tx: optax.GradientTransformation, params: PyTree) -> optax.OptState:
    # Prodigy retains its initial parameters, which must outlive updates to donated weights.
    return tx.init(jax.tree.map(jnp.copy, params))


def setup_optimizer(
    params: PyTree,
    num_devices: int,
    steps: int,
    one_iter_size: int,
    optimizer_name: str,
    lr_init: float = 1e-3,
    weight_decay_size: float = 1e-3,
    replay_ratio: int = 1,
    lr_schedule_type: LrScheduleType = "exponential",
) -> tuple[optax.GradientTransformation, optax.OptState]:
    # Create the main decay schedule, making it conditional
    is_no_wd = weight_decay_size == 0.0
    in_prodigy = "prodigy" in optimizer_name
    if "schedule_free" in optimizer_name:
        lr_schedule_type = "constant"

    # Add warmup to the learning rate schedule
    lr = lr_init * num_devices if not in_prodigy else 1.0

    warmup_steps = max(1, one_iter_size)

    # Create a warmup schedule that linearly increases from 0 to init_value
    warmup_schedule = optax.linear_schedule(
        init_value=1e-6, end_value=lr, transition_steps=warmup_steps
    )

    if lr_schedule_type == "cosine":
        total_opt_steps = max(1, steps * max(1, one_iter_size) * max(1, replay_ratio))
        decay_steps = max(1, total_opt_steps - warmup_steps)
        decay_schedule = optax.schedules.cosine_decay_schedule(
            init_value=lr,
            decay_steps=decay_steps,
            alpha=1e-3,
        )
    elif lr_schedule_type == "exponential":
        decay_schedule = optax.schedules.exponential_decay(
            lr,
            5000,
            0.995,
        )
    elif lr_schedule_type == "constant":
        decay_schedule = optax.constant_schedule(lr)
    else:
        raise ValueError(
            f"Unknown lr_schedule_type '{lr_schedule_type}'. "
            "Expected 'exponential', 'cosine', or 'constant'."
        )
    lr_schedule = optax.join_schedules(
        schedules=[warmup_schedule, decay_schedule], boundaries=[warmup_steps]
    )

    def mask_batch_stat_or_bias(params):
        def mask_fn(path, value):
            # Check if 'batch_stats' is part of any dictionary key in the path
            is_batch_stat = any(
                isinstance(entry, jax.tree_util.DictKey) and "batch_stats" in entry.key
                for entry in path
            )
            is_no_wd_param = (
                path
                and isinstance(path[-1], jax.tree_util.DictKey)
                and path[-1].key in ("bias", "scale", "beta", "b_tok")
            )
            return not (is_batch_stat or is_no_wd_param)

        return jax.tree_util.tree_map_with_path(mask_fn, params)

    mask_tree = None if is_no_wd else mask_batch_stat_or_bias(params)

    def optimizer_fn(learning_rate):
        if optimizer_name not in OPTIMIZERS:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
        if is_no_wd:
            scaler = OPTIMIZERS[optimizer_name](learning_rate=learning_rate)
        else:
            scaler = OPTIMIZERS[optimizer_name](
                learning_rate=learning_rate,
                weight_decay=weight_decay_size,
                weight_decay_mask=mask_tree,
            )
        return scaler

    optimizer = optax.inject_hyperparams(optimizer_fn)(lr_schedule)
    opt_state = init_optimizer_state(optimizer, params)

    # test get eval params
    eval_params = get_eval_params(opt_state, params)
    assert eval_params is not None, "eval_params is None"
    return optimizer, opt_state


@jax.jit
def get_learning_rate(optimizer_state: optax.InjectStatefulHyperparamsState):
    estim_lr = optax.tree_utils.tree_get(optimizer_state, "estim_lr")
    if estim_lr is not None:
        return estim_lr
    return optimizer_state.hyperparams["learning_rate"]


def get_eval_params(optimizer_state: optax.OptState, params: PyTree):
    inner_state = getattr(optimizer_state, "inner_state", None)
    if inner_state is None:
        return params
    b1 = getattr(inner_state, "b1", None)
    z = getattr(inner_state, "z", None)
    if b1 is None or z is None:
        return params
    params_for_eval = optax.contrib.schedule_free_eval_params(inner_state, params)
    return params_for_eval
