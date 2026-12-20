from .pydantic_models import DistTrainOptions

_shared_diffusion_presets = {
    "quality": DistTrainOptions(
        steps=int(1e4),
        update_interval=128,
    ),
    "largebatch": DistTrainOptions(
        dataset_batch_size=32768 * 256,
        dataset_minibatch_size=32768,
        train_minibatch_size=32768,
    ),
    "diffusion_distance": DistTrainOptions(
        dataset_batch_size=8192 * 8 * 256,
        dataset_minibatch_size=8192 * 32,
        steps=1250,
        update_interval=16,
        label="diffusion",
    ),
    "diffusion_warmup": DistTrainOptions(
        dataset_batch_size=8192 * 8 * 256,
        dataset_minibatch_size=8192 * 32,
        steps=500,
        update_interval=16,
        label="diffusion",
        eval_count=2,
        accuracy_eval_count=10,
        experiment_stage="diffusion_warmup",
    ),
}

_TD_FROM_WARMUP_PRESET = DistTrainOptions(
    dataset_batch_size=8192 * 8 * 256,
    dataset_minibatch_size=8192 * 32,
    steps=750,
    update_interval=16,
    label="td",
    eval_count=3,
    accuracy_eval_count=15,
    experiment_stage="td_from_warmup",
)

train_presets = {
    "heuristic_train": {
        "davi": DistTrainOptions(),
        **_shared_diffusion_presets,
        "diffusion_distance_warmup_davi": DistTrainOptions(
            dataset_batch_size=8192 * 8 * 256,
            dataset_minibatch_size=8192 * 32,
            steps=1250,
            update_interval=16,
            label="warmup_td",
            warmup_ratio=0.4,
        ),
        "td_from_warmup_davi": _TD_FROM_WARMUP_PRESET.model_copy(),
    },
    "qfunction_train": {
        "qlearning": DistTrainOptions(),
        **_shared_diffusion_presets,
        "diffusion_distance_warmup_qlearning": DistTrainOptions(
            dataset_batch_size=8192 * 8 * 256,
            dataset_minibatch_size=8192 * 32,
            steps=1250,
            update_interval=16,
            label="warmup_td",
            warmup_ratio=0.4,
        ),
        "td_from_warmup_qlearning": _TD_FROM_WARMUP_PRESET.model_copy(),
    },
}
