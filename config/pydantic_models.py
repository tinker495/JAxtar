import unicodedata
from typing import Any, Callable, ClassVar, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from helpers.metrics import (
    GPU_WORKLOAD_MIN_BATCH_SIZE,
    GPU_WORKLOAD_STANDARD_BATCH_SIZES,
)
from heuristic import EmptyHeuristic
from qfunction import EmptyQFunction
from train_util.optimizer import LRScheduleName


class PuzzleOptions(BaseModel):
    puzzle: str = "n-puzzle"
    puzzle_args: str = ""
    hard: bool = False
    seeds: str = "0"

    def get_seed_list(self) -> List[int]:
        try:
            return [int(s) for s in self.seeds.split(",")]
        except ValueError as e:
            raise ValueError("Invalid seeds") from e


class SearchOptions(BaseModel):
    batch_size: int = Field(10000, gt=0, description="Batch size for search.")
    max_node_size: int = Field(2000000, gt=0, description="Maximum number of nodes to search.")
    cost_weight: float = Field(0.6, description="Weight for cost in search.")
    bound_step: float = Field(
        1.0,
        description=(
            "ID{}* only: rounds each iterative-deepening threshold up onto a grid of this "
            "size. 0 restores the exact ladder, which under a real-valued heuristic advances "
            "by one float16 ULP per pass and re-derives the whole tree each time."
        ),
    )
    max_path_len: int = Field(
        256,
        description=(
            "ID{}* only: per-node action-history length and hard depth cutoff. Dominates "
            "stack memory; lower it only above the puzzle's solution depth."
        ),
    )
    expansion_margin: float = Field(
        float("inf"),
        description=(
            "Additive score slack above the best candidate in a batch (in path-cost units). "
            "Candidates scoring up to `best_score + expansion_margin` are expanded together "
            "(0.0 adds zero score slack while still respecting `min_expand_states` in Star "
            "searches; 'inf' disables margin filtering for fixed-batch expansion)."
        ),
    )
    vmap_size: int = Field(1, description="Size of vmap for search.")
    show_compile_time: bool = Field(False, description="Show compile time for search.")
    emit_workload_signature: bool = Field(
        False, description="Emit Xtructure workload signature (xtr_* metrics)."
    )
    profile: bool = Field(False, description="Profile search.")
    debug: bool = Field(False, description="Debug mode.")

    def get_max_node_size(self):
        return int(self.max_node_size) // int(self.batch_size) * int(self.batch_size)


class EvalOptions(BaseModel):
    DEFAULT_NUM_EVAL_WITHOUT_BENCHMARK: ClassVar[int] = 200

    batch_size: Union[int, List[int]] = Field(
        default=[10000],
        description="Batch size for search. Can be a single int or a list of ints.",
    )
    max_node_size: int = Field(int(2e7), gt=0, description="Maximum number of nodes to search.")
    show_compile_time: bool = Field(False, description="Show compile time for search.")
    emit_workload_signature: bool = Field(
        False, description="Emit Xtructure workload signature (xtr_* metrics)."
    )
    cost_weight: Union[float, List[float]] = Field(
        0.6,
        description="Weight for cost in search. Can be a single float or a list of floats.",
    )
    bound_step: float = Field(
        1.0,
        description=(
            "ID{}* only: rounds each iterative-deepening threshold up onto a grid of this "
            "size. 0 restores the exact ladder."
        ),
    )
    max_path_len: int = Field(
        256,
        description=(
            "ID{}* only: per-node action-history length and hard depth cutoff. Dominates "
            "stack memory; lower it only above the puzzle's solution depth."
        ),
    )
    expansion_margin: Union[float, List[float]] = Field(
        float("inf"),
        description=(
            "Additive score slack above the best candidate in a batch (in path-cost units). "
            "Candidates scoring up to `best_score + expansion_margin` are expanded together "
            "(0.0 adds zero score slack while still respecting `min_expand_states` in Star "
            "searches; 'inf' disables margin filtering). "
            "Can be a single float or a list of floats for multiple evaluations."
        ),
    )
    num_eval: int = Field(-1, description="Number of puzzles to evaluate.")
    run_name: Optional[str] = Field(None, description="Name of the evaluation run.")
    use_early_stopping: bool = Field(
        False, description="Enable early stopping based on success rate threshold."
    )
    early_stop_patience: int = Field(
        10, description="Number of samples to check before considering early stopping."
    )
    early_stop_threshold: float = Field(
        0.5,
        description="Minimum success rate threshold for early stopping (0.0 to 1.0).",
    )

    def get_max_node_size(self, batch_size: int) -> int:
        return self.max_node_size // batch_size * batch_size

    def resolve_for_eval_setup(self, *, has_benchmark: bool) -> "EvalOptions":
        """Apply context-dependent defaults before evaluation setup."""
        if has_benchmark or self.num_eval >= 0:
            return self
        return self.model_copy(update={"num_eval": self.DEFAULT_NUM_EVAL_WITHOUT_BENCHMARK})

    @property
    def light_eval_options(self) -> "EvalOptions":
        def get_first(v):
            return v[0] if isinstance(v, list) else v

        return self.model_copy(
            update={
                "cost_weight": [get_first(self.cost_weight)],
                "expansion_margin": [get_first(self.expansion_margin)],
                "batch_size": [get_first(self.batch_size)],
            }
        )


class SearchDefaults(BaseModel):
    """Shared puzzle-level defaults used by both search and evaluation presets.

    Enforces the GPU container workload lower bound (`GPU_WORKLOAD_MIN_BATCH_SIZE`)
    for registered puzzle defaults while leaving explicit CLI overrides (`-b 1000`,
    `-b 128`, `--search-preset smoke`) unrestricted.
    """

    batch_size: int = Field(
        10000,
        ge=GPU_WORKLOAD_MIN_BATCH_SIZE,
        description=(
            "Default GPU search and evaluation batch size "
            f"(must be >= {GPU_WORKLOAD_MIN_BATCH_SIZE})."
        ),
    )
    cost_weight: float = Field(0.6, ge=0.0, allow_inf_nan=False)
    expansion_margin: float = Field(float("inf"), ge=0.0)
    max_node_size_search: int = Field(2_000_000, gt=0)
    max_node_size_eval: int = Field(int(2e7), gt=0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "SearchDefaults":
        if self.batch_size > self.max_node_size_search:
            raise ValueError(
                f"batch_size ({self.batch_size}) cannot exceed "
                f"max_node_size_search ({self.max_node_size_search})."
            )
        if self.batch_size > self.max_node_size_eval:
            raise ValueError(
                f"batch_size ({self.batch_size}) cannot exceed "
                f"max_node_size_eval ({self.max_node_size_eval})."
            )
        return self


class OptionOverrides(BaseModel):
    """Per-preset overrides for explicit paper or specialized configurations.

    Unlike ``SearchDefaults``, ``batch_size`` here only requires ``> 0`` so legacy paper
    settings below the 1,024 GPU floor (e.g., DeepCubeA LightsOut ``batch_size=1000``)
    remain reproducible as named presets.
    """

    batch_size: Optional[int] = Field(None, gt=0)
    max_node_size: Optional[int] = Field(None, gt=0)
    cost_weight: Optional[float] = Field(None, ge=0.0, allow_inf_nan=False)
    expansion_margin: Optional[float] = Field(None, ge=0.0)

    def to_update_dict(self) -> Dict[str, Any]:
        return self.model_dump(exclude_none=True)


DEFAULT_SEARCH_DEFAULTS = SearchDefaults()

# Named presets shared by SearchOptions and EvalOptions:
# - GPU presets (`default`, `small_batch`, `large_batch`, `gpu_sweep`) stay >= 1,024.
# - Paper presets (`deepcubea`, `cayleypy`) reproduce published benchmark configurations.
# - `smoke` stays explicitly separated for low-memory functional checks (128).
_SHARED_PRESET_OVERRIDES: dict[str, dict[str, Any]] = {
    "default": {},
    "small_batch": {"batch_size": GPU_WORKLOAD_MIN_BATCH_SIZE},
    "large_batch": {"batch_size": 262144, "max_node_size": int(2e8)},
    "deepcubea": {
        "batch_size": 10000,
        "cost_weight": 0.6,
        "expansion_margin": float("inf"),
    },
    "cayleypy": {
        "batch_size": 262144,
        "max_node_size": int(2e7),
        "cost_weight": 0.9,
        "expansion_margin": float("inf"),
    },
    "smoke": {"batch_size": 128},
}
_EVAL_ONLY_PRESET_OVERRIDES: dict[str, dict[str, Any]] = {
    "gpu_sweep": {"batch_size": list(GPU_WORKLOAD_STANDARD_BATCH_SIZES)},
}


def _merge_preset_overrides(
    base: dict[str, Any],
    preset_table: dict[str, dict[str, Any]],
    puzzle_overrides: Optional[Dict[str, OptionOverrides]],
) -> dict[str, dict[str, Any]]:
    resolved: dict[str, dict[str, Any]] = {}
    extra = puzzle_overrides or {}
    for name, overrides in preset_table.items():
        merged = base | overrides
        if name in extra:
            merged = merged | extra[name].to_update_dict()
        resolved[name] = merged
    for name, custom in extra.items():
        if name not in resolved:
            resolved[name] = base | custom.to_update_dict()
    return resolved


def build_search_option_presets(
    defaults: SearchDefaults = DEFAULT_SEARCH_DEFAULTS,
    preset_overrides: Optional[Dict[str, OptionOverrides]] = None,
) -> Dict[str, SearchOptions]:
    """Build named SearchOptions presets from shared puzzle defaults and paper overrides."""
    base: dict[str, Any] = {
        "batch_size": defaults.batch_size,
        "max_node_size": defaults.max_node_size_search,
        "cost_weight": defaults.cost_weight,
        "expansion_margin": defaults.expansion_margin,
    }
    merged = _merge_preset_overrides(base, _SHARED_PRESET_OVERRIDES, preset_overrides)
    return {name: SearchOptions(**values) for name, values in merged.items()}


def build_eval_option_presets(
    defaults: SearchDefaults = DEFAULT_SEARCH_DEFAULTS,
    preset_overrides: Optional[Dict[str, OptionOverrides]] = None,
) -> Dict[str, EvalOptions]:
    """Build named EvalOptions presets from shared puzzle defaults and paper overrides."""
    base: dict[str, Any] = {
        "batch_size": [defaults.batch_size],
        "max_node_size": defaults.max_node_size_eval,
        "cost_weight": defaults.cost_weight,
        "expansion_margin": defaults.expansion_margin,
    }
    presets = {**_SHARED_PRESET_OVERRIDES, **_EVAL_ONLY_PRESET_OVERRIDES}
    merged = _merge_preset_overrides(base, presets, preset_overrides)
    return {name: EvalOptions(**values) for name, values in merged.items()}


class VisualizeOptions(BaseModel):
    visualize_terminal: bool = Field(False, description="Visualize path in terminal.")
    visualize_imgs: bool = False
    max_animation_time: int = 10


class DistTrainOptions(BaseModel):
    steps: int = int(5e3)
    dataset_batch_size: int = 8192 * 256
    dataset_minibatch_size: int = 8192 * 16
    sampling_non_backtracking_steps: int = 1
    train_minibatch_size: int = 8192
    key: int = 0
    loss_threshold: float = float("inf")
    update_interval: int = 32
    force_update_interval: int = 2048
    use_soft_update: bool = False
    use_double_dqn: bool = False
    using_hindsight_target: bool = False
    using_triangular_sampling: bool = False
    label: Literal["td", "diffusion", "warmup_td"] = Field(
        "td",
        description=(
            "Training target generation: 'td' bootstrap targets (DAVI / Q-learning) "
            "min-capped by deduplicated trajectory (diffusion) distances, 'diffusion' "
            "pure trajectory Bellman propagation, or 'warmup_td' diffusion targets for "
            "the first warmup_ratio of steps, then td."
        ),
    )
    warmup_ratio: float = Field(
        0.2,
        gt=0.0,
        lt=1.0,
        description="Fraction of training steps using diffusion targets when label='warmup_td'.",
    )
    diffusion_cap_slack: float = Field(
        0.2,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "Additive noise slack added to the diffusion upper-bound cap on TD targets "
            "(min(td_target, diffusion + slack)). Default 0.2."
        ),
    )
    diffusion_subword_radius: int = Field(
        0,
        ge=0,
        description=(
            "Radius of the exact goal ball used to shorten trajectory subwords before "
            "diffusion. Requires a left-invariant group puzzle; 0 disables shortening."
        ),
    )
    diffusion_subword_window: int = Field(
        10,
        ge=2,
        description="Longest trajectory subword, in moves, tested for a shortcut.",
    )
    debug: bool = False
    multi_device: bool = True
    learning_rate: float = 1e-3
    lr_schedule: LRScheduleName = Field(
        "exponential",
        description=(
            "Learning-rate schedule over gradient steps: 'exponential' (default warmup + "
            "exponential decay) or 'constant' (warmup + constant LR)."
        ),
    )
    min_lr_ratio: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description=(
            "Optional lower bound as a fraction of peak learning_rate for exponential decay "
            "(defaults to unbounded when None)."
        ),
    )
    weight_decay_size: Optional[float] = 0.01
    agc_clip: Optional[float] = Field(
        None,
        gt=0.0,
        description="Optional Adaptive Gradient Clipping threshold (disabled when None).",
    )
    opt_state_reset: bool = False
    optimizer: str = "muon"
    optimizer_args: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional keyword arguments for the selected optimizer (JSON key/value).",
    )
    temperature: float = 0.33
    replay_ratio: int = Field(
        1, description="Number of gradient updates per generated dataset. Default is 1."
    )
    logger: str = Field(
        "aim", description="Logger to use. Can be 'aim', 'tensorboard', 'wandb', or 'none'."
    )
    logger_project: Optional[str] = Field(
        None,
        description=(
            "Optional logger project/experiment name and local runs/ directory prefix "
            "(defaults to '<puzzle>-<logger_suffix>')."
        ),
    )
    run_name: Optional[str] = Field(
        None,
        description=(
            "Optional display name for the training run (used by W&B/Aim and appended to "
            "the local runs/ directory prefix)."
        ),
    )
    loss: str = Field(
        "mse",
        description=(
            "Training loss: 'mse', 'huber', 'logcosh', 'asymmetric_huber', or 'asymmetric_logcosh'."
        ),
    )
    loss_args: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional keyword arguments for the selected loss (JSON key/value).",
    )
    eval_count: int = Field(5, description="Number of evaluations to perform during training.")
    accuracy_eval_count: int = Field(
        25,
        ge=0,
        description=(
            "Number of periodic JIT accuracy evaluations on the in-memory DistanceEvalSet "
            "during training (0 disables)."
        ),
    )
    eval_options: EvalOptions = Field(
        EvalOptions(
            num_eval=20,
            cost_weight=[0.6, 0.9, 0.3],
            expansion_margin=[float("inf"), 2.0, 1.0],
            batch_size=[10000],
            use_early_stopping=False,
        ),
        description="Options for evaluation during training.",
    )
    eval_search_metric: Optional[str] = Field(
        None,
        description=(
            "Evaluation search algorithm used during training (e.g. 'astar', 'astar_d', "
            "'beam', 'qstar', 'qbeam'). If not provided, a sensible default is chosen per command."
        ),
    )
    experiment_stage: Literal["integrated", "diffusion_warmup", "td_from_warmup"] = Field(
        "integrated",
        description="Training stage tag used for lineage tracking and preset stage behavior.",
    )
    log_step_offset: Optional[int] = Field(
        None,
        ge=0,
        description=(
            "Optional non-negative outer-loop step offset applied to all loggers, evaluations, "
            "and checkpoints (None auto-inherits Stage-1 completed_steps in td_from_warmup; 0 disables)."
        ),
    )
    lr_step_offset: Optional[int] = Field(
        None,
        ge=0,
        description=(
            "Optional non-negative gradient-update offset applied to the optimizer LR schedule "
            "(None auto-inherits Stage-1 completed_grad_updates in td_from_warmup; 0 disables)."
        ),
    )
    output_checkpoint: Optional[str] = Field(
        None,
        description=(
            "Optional deterministic output path (.pkl) to atomically save the final checkpoint "
            "(fails before training if the path already exists unless overwrite_checkpoint=True)."
        ),
    )
    overwrite_checkpoint: bool = Field(
        False,
        description="Allow overwriting an existing file at output_checkpoint.",
    )
    save_warmup_checkpoint: bool = Field(
        False,
        description=(
            "When label='warmup_td', atomically save a pure diffusion checkpoint right after "
            "the final warmup target sync before TD step 0."
        ),
    )

    @field_validator("output_checkpoint")
    @classmethod
    def _validate_output_checkpoint(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("output_checkpoint must be a non-empty path.")
        return stripped

    @field_validator("logger_project", "run_name")
    @classmethod
    def _validate_logger_label(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("must be a non-empty string.")
        if (
            stripped == "."
            or "/" in stripped
            or "\\" in stripped
            or ".." in stripped
            or any(unicodedata.category(ch) == "Cc" for ch in stripped)
        ):
            raise ValueError(
                f"invalid logger identifier {value!r}: must not be '.', or contain path separators, '..', or control characters."
            )
        return stripped

    @model_validator(mode="after")
    def _validate_schedule_options(self) -> "DistTrainOptions":
        if self.lr_schedule == "constant" and self.min_lr_ratio is not None:
            raise ValueError("min_lr_ratio is only supported with lr_schedule='exponential'.")
        if self.save_warmup_checkpoint and self.label != "warmup_td":
            raise ValueError("save_warmup_checkpoint is only supported with label='warmup_td'.")
        if self.experiment_stage == "diffusion_warmup" and self.label != "diffusion":
            raise ValueError("experiment_stage='diffusion_warmup' requires label='diffusion'.")
        if self.experiment_stage == "td_from_warmup" and self.label != "td":
            raise ValueError("experiment_stage='td_from_warmup' requires label='td'.")
        return self


class PretrainedCheckpoint(BaseModel):
    """Catalog entry pointing to a pretrained checkpoint path and optional legacy fallback."""

    path: str
    legacy_blueprint: Optional[str] = None
    legacy_overrides: tuple[str, ...] = ()


class PuzzleConfig(BaseModel):
    callable: Callable
    initial_shuffle: Optional[int] = None
    kwargs: Dict[str, Any] = Field(default_factory=dict)


class PuzzleBundle(BaseModel):
    puzzle: Optional[Union[Callable, PuzzleConfig]] = None
    puzzle_hard: Optional[Union[Callable, PuzzleConfig]] = None
    eval_benchmark: Optional[str] = None
    default_blueprint: Optional[str] = None
    heuristic: Callable = EmptyHeuristic
    heuristic_checkpoints: Dict[str, PretrainedCheckpoint] = Field(default_factory=dict)
    q_function: Callable = EmptyQFunction
    q_function_checkpoints: Dict[str, PretrainedCheckpoint] = Field(default_factory=dict)
    k_max: int = 50
    search_defaults: SearchDefaults = Field(default_factory=SearchDefaults)
    preset_overrides: Dict[str, OptionOverrides] = Field(default_factory=dict)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def eval_options_configs(self) -> Dict[str, EvalOptions]:
        return build_eval_option_presets(self.search_defaults, self.preset_overrides)

    @property
    def search_options_configs(self) -> Dict[str, SearchOptions]:
        return build_search_option_presets(self.search_defaults, self.preset_overrides)


class BenchmarkBundle(BaseModel):
    benchmark: Callable
    puzzle_name: str
    benchmark_args: Dict[str, Any] = Field(default_factory=dict)
    default_heuristic_model: str = "default"
    default_q_function_model: str = "default"

    model_config = ConfigDict(arbitrary_types_allowed=True)
