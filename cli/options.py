"""Typed CLI inputs and explicit runtime configuration resolution."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import jax
import tyro

from config.pydantic_models import (
    BenchmarkBundle,
    DistTrainOptions,
    EvalOptions,
    PretrainedCheckpoint,
    PuzzleBundle,
    PuzzleConfig,
    PuzzleOptions,
    SearchOptions,
    VisualizeOptions,
)
from helpers.formatting import human_format_to_float, parse_human_int
from helpers.param_stats import attach_runtime_metadata
from helpers.util import compute_file_sha256, map_kwargs_to_pydantic
from heuristic.neuralheuristic import NeuralHeuristic
from neural_util.blueprint import Blueprint, resolve_blueprint_for_puzzle
from neural_util.param_manager import CheckpointTrainingMetadata
from neural_util.util import download_model, is_model_downloaded, resolve_model_path
from qfunction.neuralq import NeuralQFunction
from train_util.optimizer import LRScheduleName, OPTIMIZERS


def parse_bool(value: str) -> bool:
    """Accept the existing CLI's case-insensitive boolean values."""
    if value.lower() in ("1", "true", "t", "yes", "y", "on"):
        return True
    if value.lower() in ("0", "false", "f", "no", "n", "off"):
        return False
    raise ValueError(f"{value!r} is not a valid boolean")


def _json_object(value: str, option: str) -> dict:
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError(f"{option} must be a JSON object.")
    return parsed


HumanInt = Annotated[
    int,
    tyro.constructors.PrimitiveConstructorSpec(
        nargs=1,
        metavar="INT",
        instance_from_str=lambda values: parse_human_int(values[0]),
        is_instance=lambda value: type(value) is int,
        str_from_instance=lambda value: [str(value)],
    ),
]
HumanFloat = Annotated[
    float,
    tyro.constructors.PrimitiveConstructorSpec(
        nargs=1,
        metavar="FLOAT",
        instance_from_str=lambda values: human_format_to_float(values[0]),
        is_instance=lambda value: isinstance(value, (int, float)) and not isinstance(value, bool),
        str_from_instance=lambda value: [str(value)],
    ),
]
BoolValue = Annotated[
    bool,
    tyro.constructors.PrimitiveConstructorSpec(
        nargs=1,
        metavar="BOOL",
        instance_from_str=lambda values: parse_bool(values[0]),
        is_instance=lambda value: type(value) is bool,
        str_from_instance=lambda value: [str(value)],
    ),
]


PuzzleName = Annotated[
    str,
    tyro.conf.arg(
        constructor_factory=lambda: tyro.extras.literal_type_from_choices(_puzzle_bundles())
    ),
]


@dataclass
class PuzzleArgs:
    puzzle: Annotated[PuzzleName, tyro.conf.arg(aliases=["-p"], help="Puzzle to solve")] = (
        "n-puzzle"
    )
    hard: Annotated[bool, tyro.conf.arg(aliases=["-h"], help="Use the hard puzzle")] = False
    puzzle_args: Annotated[
        str, tyro.conf.arg(aliases=["-pargs"], help="Arguments for the puzzle")
    ] = ""
    seeds: Annotated[str, tyro.conf.arg(aliases=["-s"], help="Seed for the random puzzle")] = "0"


@dataclass
class TrainPuzzleArgs:
    puzzle: Annotated[PuzzleName, tyro.conf.arg(aliases=["-p"], help="Puzzle to solve")] = (
        "rubikscube"
    )
    puzzle_args: Annotated[
        str, tyro.conf.arg(aliases=["-pargs"], help="Arguments for the puzzle")
    ] = ""


@dataclass
class BenchmarkArgs:
    benchmark_key: Annotated[
        str | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            name="benchmark",
            help="Exact benchmark dataset. Defaults to 'rubikscube-deepcubea' unless --puzzle is set.",
        ),
    ] = None
    puzzle_key: Annotated[
        PuzzleName | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            name="puzzle",
            aliases=["-p"],
            help="Generate benchmark samples from a puzzle without an exact dataset.",
        ),
    ] = None
    puzzle_args: Annotated[
        str, tyro.conf.arg(aliases=["-pargs"], help="Arguments for the generated puzzle.")
    ] = ""
    benchmark_args: Annotated[
        str, tyro.conf.arg(help="JSON string with keyword arguments for the benchmark constructor.")
    ] = ""
    sample_limit: Annotated[
        int | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(help="Maximum number of samples to evaluate from the benchmark dataset."),
    ] = None
    sample_ids: Annotated[
        str,
        tyro.conf.arg(
            help="Comma-separated list of sample IDs to evaluate. Overrides sample-limit when provided."
        ),
    ] = ""


@dataclass
class SearchArgs:
    max_node_size: Annotated[
        HumanInt | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(aliases=["-m"], help="Maximum number of nodes to search."),
    ] = None
    batch_size: Annotated[
        HumanInt | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            aliases=["-b"],
            help=(
                "Search batch size. Suffixes are decimal (1K=1000, 10K=10000); use exact "
                "integers or powers (2^10=1024) for binary sizes. GPU workload validation "
                "starts at 1024 (sweep: 1024, 4096, 16384); 129-1023 is below_gpu_floor "
                "(e.g. legacy 1K paper runs) and <=128 is smoke."
            ),
        ),
    ] = None
    cost_weight: Annotated[
        HumanFloat | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(aliases=["-w"], help="Weight for the search cost."),
    ] = None
    expansion_margin: Annotated[
        HumanFloat | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            aliases=["-em"],
            help=(
                "Additive score margin above the best candidate in a batch (cost units; "
                "0 adds zero score slack while still respecting min_expand_states, "
                "'inf' disables filtering)."
            ),
        ),
    ] = None
    bound_step: Annotated[
        HumanFloat | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(help="ID{}* threshold grid size. 0 uses the exact next_bound ladder."),
    ] = None
    max_path_len: Annotated[
        HumanInt | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            help="ID{}* action-history length; also caps search depth. Dominates stack memory."
        ),
    ] = None
    vmap_size: Annotated[
        HumanInt | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(aliases=["-vm"], help="Size for the vmap"),
    ] = None
    debug: Annotated[bool | None, tyro.conf.DisallowNone, tyro.conf.arg(help="Debug mode")] = None
    profile: Annotated[bool | None, tyro.conf.DisallowNone, tyro.conf.arg(help="Profile mode")] = (
        None
    )
    show_compile_time: Annotated[
        bool | None, tyro.conf.DisallowNone, tyro.conf.arg(help="Show compile time")
    ] = None
    emit_workload_signature: Annotated[
        bool | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(help="Emit Xtructure workload signature (xtr_* metrics)."),
    ] = None
    search_preset: Annotated[
        str | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            help=(
                "Search preset name ('default', 'small_batch' [1024], 'large_batch' [262144], "
                "'deepcubea' [paper setting: LightsOut 1000/0.2, others 10000/0.6], "
                "'cayleypy' [2^18=262144, cw=0.9], or 'smoke' [128, functional check])."
            )
        ),
    ] = None


@dataclass
class EvalArgs:
    batch_size: Annotated[
        str | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            aliases=["-b"],
            help=(
                "Batch size(s) for search. Decimal suffixes (1K=1000, 10K=10000), powers "
                "(2^10=1024), and comma-separated sweeps (e.g. '1024,4096,16384' or '10K,20K'). "
                "GPU workload validation starts at 1024; 129-1023 is below_gpu_floor and <=128 is smoke."
            ),
        ),
    ] = None
    show_compile_time: Annotated[
        bool | None, tyro.conf.DisallowNone, tyro.conf.arg(help="Show compile time")
    ] = None
    emit_workload_signature: Annotated[
        bool | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(help="Emit Xtructure workload signature (xtr_* metrics)."),
    ] = None
    max_node_size: Annotated[
        HumanInt | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(aliases=["-m"], help="Maximum number of nodes to search."),
    ] = None
    cost_weight: Annotated[
        str | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            aliases=["-w"],
            help="Weight(s) for cost in search. Supports single float or comma-separated sweep values (e.g., '0.6' or '0.6,0.9,0.3').",
        ),
    ] = None
    expansion_margin: Annotated[
        str | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            aliases=["-em"],
            help=(
                "Additive score margin(s) above the best candidate in a batch (cost units). "
                "Accepts a single float, 'inf', or a comma-separated list (e.g., 'inf,2.0,1.0')."
            ),
        ),
    ] = None
    bound_step: Annotated[
        HumanFloat | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(help="ID{}* threshold grid size. 0 uses the exact next_bound ladder."),
    ] = None
    max_path_len: Annotated[
        HumanInt | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            help="ID{}* action-history length; also caps search depth. Dominates stack memory."
        ),
    ] = None
    num_eval: Annotated[
        HumanInt | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(aliases=["-ne"], help="Number of puzzles to evaluate."),
    ] = None
    run_name: Annotated[
        str | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(aliases=["-rn"], help="Name of the evaluation run."),
    ] = None
    use_early_stopping: Annotated[
        BoolValue | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(help="Enable early stopping based on success rate threshold."),
    ] = None
    early_stop_patience: Annotated[
        HumanInt | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(help="Number of samples to check before considering early stopping."),
    ] = None
    early_stop_threshold: Annotated[
        HumanFloat | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(help="Minimum success rate threshold for early stopping (0.0 to 1.0)."),
    ] = None
    eval_preset: Annotated[
        str | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            help=(
                "Evaluation preset name ('default', 'small_batch' [1024], "
                "'gpu_sweep' [1024,4096,16384], 'large_batch' [262144], "
                "'deepcubea' [paper setting: LightsOut 1000/0.2, others 10000/0.6], "
                "'cayleypy' [2^18=262144, cw=0.9], or 'smoke' [128, functional check])."
            )
        ),
    ] = None


@dataclass
class BenchmarkModelArgs:
    model: Annotated[
        str | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            help="Registered pretrained model alias (e.g. default, 4M, hlg, conv) or local checkpoint path (.pkl)."
        ),
    ] = None
    use_quantize: Annotated[
        bool, tyro.conf.arg(aliases=["-q"], help="Use quantization (defaults to int8).")
    ] = False
    quant_type: Annotated[
        Literal["int8", "int4", "int4_w8a", "int8_w_only"],
        tyro.conf.arg(help="Specific AQT quantization configuration to use."),
    ] = "int8"


@dataclass
class SearchModelArgs(BenchmarkModelArgs):
    neural: Annotated[
        bool,
        tyro.conf.arg(aliases=["-nn"], help="Use neural model (shorthand for --model default)."),
    ] = False


@dataclass
class VisualizeArgs:
    visualize_terminal: Annotated[
        bool, tyro.conf.arg(aliases=["-vt"], help="Visualize the path in terminal")
    ] = False
    visualize_imgs: Annotated[
        bool, tyro.conf.arg(aliases=["-vi"], help="Visualize the path with gif images")
    ] = False
    max_animation_time: Annotated[
        int, tyro.conf.arg(aliases=["-mt"], help="Max animation time")
    ] = 10


@dataclass
class TrainArgs:
    steps: Annotated[HumanInt | None, tyro.conf.DisallowNone, tyro.conf.arg(aliases=["-s"])] = None
    dataset_batch_size: Annotated[
        HumanInt | None, tyro.conf.DisallowNone, tyro.conf.arg(aliases=["-db"])
    ] = None
    dataset_minibatch_size: Annotated[
        HumanInt | None, tyro.conf.DisallowNone, tyro.conf.arg(aliases=["-dmb"])
    ] = None
    sampling_non_backtracking_steps: Annotated[
        HumanInt | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            help="Number of previous states to avoid revisiting during dataset sampling."
        ),
    ] = None
    train_minibatch_size: Annotated[
        HumanInt | None, tyro.conf.DisallowNone, tyro.conf.arg(aliases=["-tmb"])
    ] = None
    key: Annotated[int | None, tyro.conf.DisallowNone, tyro.conf.arg(aliases=["-k"])] = None
    loss_threshold: Annotated[
        HumanFloat | None, tyro.conf.DisallowNone, tyro.conf.arg(aliases=["-lt"])
    ] = None
    update_interval: Annotated[
        HumanInt | None, tyro.conf.DisallowNone, tyro.conf.arg(aliases=["-ui"])
    ] = None
    force_update_interval: Annotated[
        HumanInt | None, tyro.conf.DisallowNone, tyro.conf.arg(aliases=["-fui"])
    ] = None
    use_soft_update: Annotated[
        bool | None, tyro.conf.DisallowNone, tyro.conf.arg(aliases=["-su"])
    ] = None
    use_double_dqn: Annotated[
        bool | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(aliases=["-ddn"], help="Enable Double DQN target computation."),
    ] = None
    using_hindsight_target: Annotated[
        bool | None, tyro.conf.DisallowNone, tyro.conf.arg(aliases=["-her"])
    ] = None
    using_triangular_sampling: Annotated[
        bool | None, tyro.conf.DisallowNone, tyro.conf.arg(aliases=["-ts"])
    ] = None
    label: Annotated[
        Literal["td", "diffusion", "warmup_td"] | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            help="Training target generation: 'td' bootstrap targets (DAVI / Q-learning) min-capped by diffusion trajectory distances, 'diffusion' trajectory Bellman propagation, or 'warmup_td' diffusion targets for the first --warmup_ratio of steps before switching to td. Default: 'td'."
        ),
    ] = None
    warmup_ratio: Annotated[
        HumanFloat | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            help="Fraction of training steps using diffusion targets with --label warmup_td."
        ),
    ] = None
    diffusion_cap_slack: Annotated[
        HumanFloat | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            help=(
                "Additive noise slack on the diffusion upper-bound cap for TD targets "
                "(min(td_target, diffusion + slack)); default 0.2."
            )
        ),
    ] = None
    temperature: Annotated[
        HumanFloat | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(aliases=["-tp"], help="Boltzmann temperature for action selection."),
    ] = None
    debug: Annotated[bool | None, tyro.conf.DisallowNone, tyro.conf.arg(aliases=["-d"])] = None
    multi_device: Annotated[
        BoolValue | None, tyro.conf.DisallowNone, tyro.conf.arg(aliases=["-md"])
    ] = None
    opt_state_reset: Annotated[
        BoolValue | None, tyro.conf.DisallowNone, tyro.conf.arg(aliases=["-osr"])
    ] = None
    optimizer: Annotated[str, tyro.conf.arg(help="Optimizer to use")] = "muon"
    optimizer_args: Annotated[
        str | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            help='JSON object of additional keyword arguments for the optimizer, e.g. \'{"preconditioning":"aol","ns_steps":4}\'.'
        ),
    ] = None
    learning_rate: Annotated[
        HumanFloat | None, tyro.conf.DisallowNone, tyro.conf.arg(aliases=["-lr"])
    ] = None
    lr_schedule: Annotated[
        LRScheduleName | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(help="Learning-rate schedule: 'exponential' (default) or 'constant'."),
    ] = None
    min_lr_ratio: Annotated[
        float | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            help="Optional minimum LR ratio floor for exponential decay (default: unbounded)."
        ),
    ] = None
    weight_decay_size: Annotated[
        HumanFloat | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(aliases=["-wd"], help="Weight decay size for regularization."),
    ] = None
    agc_clip: Annotated[
        float | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(help="Optional Adaptive Gradient Clipping threshold (e.g. 0.01)."),
    ] = None
    loss: Annotated[
        Literal["mse", "huber", "logcosh", "asymmetric_huber", "asymmetric_logcosh"] | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(help="Select training loss."),
    ] = None
    loss_args: Annotated[
        str | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            help='JSON object of additional keyword arguments for the selected loss, e.g. \'{"huber_delta":0.2,"asymmetric_tau":0.1}\'.'
        ),
    ] = None
    eval_count: Annotated[
        HumanInt | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            aliases=["-ec"], help="Number of evaluations to perform during training (default: 5)."
        ),
    ] = None
    accuracy_eval_count: Annotated[
        HumanInt | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            help="Number of periodic JIT accuracy evaluations during training (default: 25; 0 disables)."
        ),
    ] = None
    eval_search_metric: Annotated[
        Literal["astar", "astar_d", "bi_astar", "bi_astar_d", "beam", "qstar", "bi_qstar", "qbeam"]
        | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            help="Search algorithm to use for evaluation during training (heuristic: astar/astar_d/bi_astar/bi_astar_d/beam, qfunction: qstar/bi_qstar/qbeam)."
        ),
    ] = None
    k_max: Annotated[
        HumanInt | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            aliases=["-km"], help="Override puzzle's default k_max (formerly shuffle_length)."
        ),
    ] = None
    logger: Annotated[
        Literal["aim", "tensorboard", "wandb", "none"] | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(help="Logger to use."),
    ] = None
    logger_project: Annotated[
        str | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            help="Override logger project/experiment name and local runs/ directory prefix."
        ),
    ] = None
    run_name: Annotated[
        str | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            aliases=["-rn"],
            help="Optional display name for the training run (W&B/Aim run name and local runs/ folder label).",
        ),
    ] = None
    output_checkpoint: Annotated[
        str | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            help=(
                "Deterministic output path (.pkl) to atomically save the final checkpoint "
                "(fails before training if the file already exists unless --overwrite-checkpoint is set)."
            )
        ),
    ] = None
    overwrite_checkpoint: Annotated[
        bool | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(help="Allow overwriting an existing file at --output-checkpoint."),
    ] = None
    save_warmup_checkpoint: Annotated[
        bool | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            help=(
                "For --label warmup_td, save a pure diffusion checkpoint right after the final "
                "warmup target sync before TD step 0."
            )
        ),
    ] = None
    log_step_offset: Annotated[
        HumanInt | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            help=(
                "Outer-loop step offset applied to all loggers, evaluations, and checkpoints "
                "(auto-inherits Stage-1 completed_steps on Stage-2 presets; pass 0 to disable)."
            )
        ),
    ] = None
    lr_step_offset: Annotated[
        HumanInt | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            help=(
                "Cumulative gradient-update offset for continuous LR scheduling "
                "(auto-inherits Stage-1 completed_grad_updates on Stage-2 presets; pass 0 to disable)."
            )
        ),
    ] = None
    preset: Annotated[
        str,
        tyro.conf.arg(aliases=["-pre"], help="Training configuration preset."),
    ] = "davi"


@dataclass
class TrainModelArgs:
    blueprint: Annotated[
        str | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            aliases=["-bp"],
            help="Blueprint preset name or YAML path for fresh training.",
        ),
    ] = None
    blueprint_override: Annotated[
        tuple[str, ...],
        tyro.conf.UseAppendAction,
        tyro.conf.arg(
            aliases=["-bo"],
            help="Repeatable dotlist override applied to the blueprint, e.g. -bo backbone.hidden_dim=512.",
        ),
    ] = ()
    checkpoint: Annotated[
        str | None,
        tyro.conf.DisallowNone,
        tyro.conf.arg(
            help="Local checkpoint path (.pkl) to warm-start weights and restore architecture from."
        ),
    ] = None


@dataclass
class HeuristicSearchArgs(PuzzleArgs, SearchArgs, VisualizeArgs, SearchModelArgs):
    """Puzzle, search, visualization and heuristic settings."""


@dataclass
class QFunctionSearchArgs(PuzzleArgs, SearchArgs, VisualizeArgs, SearchModelArgs):
    """Puzzle, search, visualization and Q-function settings."""


@dataclass
class HeuristicBenchmarkArgs(BenchmarkArgs, EvalArgs, BenchmarkModelArgs):
    output_dir: Path | None = None


@dataclass
class QFunctionBenchmarkArgs(BenchmarkArgs, EvalArgs, BenchmarkModelArgs):
    output_dir: Path | None = None


@dataclass
class HeuristicTrainArgs(TrainPuzzleArgs, TrainArgs, TrainModelArgs):
    """Train a neural heuristic. Unspecified values come from the preset."""


@dataclass
class QFunctionTrainArgs(TrainPuzzleArgs, TrainArgs, TrainModelArgs):
    """Train a neural Q-function. Unspecified values come from the preset."""

    preset: Annotated[str, tyro.conf.arg(aliases=["-pre"])] = "qlearning"


def _puzzle_bundles():
    from config import puzzle_bundles

    return puzzle_bundles


def _benchmark_bundles():
    from config import benchmark_bundles

    return benchmark_bundles


def _train_presets():
    from config import train_presets

    return train_presets


ModelRole = Literal["heuristic", "qfunction"]
_NEURAL_CONFIG_KEYS: dict[ModelRole, str] = {
    "heuristic": "heuristic_config",
    "qfunction": "q_config",
}
_COMPONENT_CLASSES = {
    "heuristic": NeuralHeuristic,
    "qfunction": NeuralQFunction,
}


@dataclass(frozen=True)
class LocalCheckpointRef:
    path: Path
    fallback_blueprint: Blueprint | None = None

    def resolve(self, puzzle: Any) -> tuple[Path, Blueprint | None]:
        if not self.path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: '{self.path}'")
        return self.path, self.fallback_blueprint


@dataclass(frozen=True)
class RegistryModelRef:
    alias: str
    path_template: str
    legacy_blueprint: str | None = None
    legacy_overrides: tuple[str, ...] = ()

    def resolve(self, puzzle: Any) -> tuple[Path, Blueprint | None]:
        resolved_str = resolve_model_path(self.path_template)
        if not is_model_downloaded(resolved_str):
            resolved_str = download_model(resolved_str)
        fallback_bp = (
            resolve_blueprint_for_puzzle(self.legacy_blueprint, self.legacy_overrides, puzzle)
            if self.legacy_blueprint is not None
            else None
        )
        return Path(resolved_str), fallback_bp


def _resolve_source_puzzle_bundle(bundle: PuzzleBundle | BenchmarkBundle) -> PuzzleBundle:
    if isinstance(bundle, BenchmarkBundle):
        return _puzzle_bundles()[bundle.puzzle_name]
    return bundle


def resolve_checkpoint_catalog(
    bundle: PuzzleBundle | BenchmarkBundle, role: ModelRole
) -> dict[str, PretrainedCheckpoint]:
    """Return the unformatted pretrained checkpoint catalog for a bundle and role."""
    source_bundle = _resolve_source_puzzle_bundle(bundle)
    if role == "heuristic":
        return dict(source_bundle.heuristic_checkpoints)
    return dict(source_bundle.q_function_checkpoints)


def _is_explicit_local_path(value: str) -> bool:
    return value.endswith(".pkl") or "/" in value or "\\" in value or value.startswith((".", "~"))


def _default_fallback_blueprint(
    bundle: PuzzleBundle | BenchmarkBundle, puzzle: Any
) -> Blueprint | None:
    source_bundle = _resolve_source_puzzle_bundle(bundle)
    if source_bundle.default_blueprint is None:
        return None
    return resolve_blueprint_for_puzzle(source_bundle.default_blueprint, (), puzzle)


def resolve_model_ref(
    model: str,
    bundle: PuzzleBundle | BenchmarkBundle,
    role: ModelRole,
    puzzle: Any,
) -> LocalCheckpointRef | RegistryModelRef:
    """Resolve an inference ``--model`` token to a local checkpoint or registered Hub alias."""
    if _is_explicit_local_path(model):
        return LocalCheckpointRef(
            path=Path(model).expanduser(),
            fallback_blueprint=_default_fallback_blueprint(bundle, puzzle),
        )

    catalog = resolve_checkpoint_catalog(bundle, role)
    entry = catalog.get(model)
    if entry is not None:
        formatted_path = (
            entry.path.format(size=puzzle.size) if "{size}" in entry.path else entry.path
        )
        return RegistryModelRef(
            alias=model,
            path_template=formatted_path,
            legacy_blueprint=entry.legacy_blueprint,
            legacy_overrides=entry.legacy_overrides,
        )

    available = sorted(catalog)
    raise ValueError(
        f"Unknown {role} model alias '{model}'. Available aliases: {available}. "
        "To load a local file, pass a path ending in '.pkl' or containing a path separator."
    )


def _build_puzzle(puzzle_opts: PuzzleOptions, *, default_hard: bool):
    puzzle_name = puzzle_opts.puzzle
    bundles = _puzzle_bundles()
    if puzzle_name not in bundles:
        raise ValueError(f"Unknown puzzle '{puzzle_name}'. Available: {list(bundles)}")
    puzzle_bundle = bundles[puzzle_name]

    input_args = (
        _json_object(puzzle_opts.puzzle_args, "--puzzle-args") if puzzle_opts.puzzle_args else {}
    )
    puzzle_opts.hard = default_hard or puzzle_opts.hard
    if puzzle_opts.hard and puzzle_bundle.puzzle_hard is not None:
        puzzle_callable = puzzle_bundle.puzzle_hard
    else:
        puzzle_callable = puzzle_bundle.puzzle

    if isinstance(puzzle_callable, PuzzleConfig):
        puzzle_kwargs = {**puzzle_callable.kwargs, **input_args}
        if puzzle_callable.initial_shuffle is not None and "initial_shuffle" not in puzzle_kwargs:
            puzzle_kwargs["initial_shuffle"] = puzzle_callable.initial_shuffle
        puzzle_instance = puzzle_callable.callable(**puzzle_kwargs)
    elif puzzle_callable is None:
        raise ValueError(
            f"Puzzle type for '{puzzle_name}'"
            f"{' (hard)' if puzzle_opts.hard else ''} is not defined."
        )
    else:
        puzzle_instance = puzzle_callable(**input_args)

    return puzzle_name, puzzle_bundle, puzzle_instance


def resolve_puzzle(
    kwargs: dict, *, default_hard: bool = False, use_seeds_flag: bool = True
) -> dict:
    puzzle_kwargs = map_kwargs_to_pydantic(PuzzleOptions, kwargs)
    puzzle_opts = PuzzleOptions(**puzzle_kwargs)
    puzzle_name, puzzle_bundle, puzzle_instance = _build_puzzle(
        puzzle_opts, default_hard=default_hard
    )
    kwargs["puzzle"] = puzzle_instance
    kwargs["puzzle_name"] = puzzle_name
    kwargs["puzzle_bundle"] = puzzle_bundle
    if use_seeds_flag:
        kwargs["seeds"] = puzzle_opts.get_seed_list()
    kwargs["puzzle_opts"] = puzzle_opts
    return kwargs


def resolve_benchmark(kwargs: dict) -> dict:
    bundles = _benchmark_bundles()
    if not bundles:
        raise ValueError("No benchmark bundles registered.")
    default_benchmark = next(iter(bundles))
    benchmark_key = kwargs.pop("benchmark_key")
    puzzle_key = kwargs.pop("puzzle_key")
    puzzle_args = kwargs.pop("puzzle_args")
    benchmark_args_override = kwargs.pop("benchmark_args")
    sample_ids_raw = kwargs.pop("sample_ids")
    sample_limit = kwargs.pop("sample_limit")
    if benchmark_key and puzzle_key:
        raise ValueError("Use either --benchmark or --puzzle, not both.")
    if puzzle_args and (not puzzle_key):
        raise ValueError("--puzzle-args requires --puzzle.")
    if puzzle_key:
        if benchmark_args_override or sample_ids_raw or sample_limit is not None:
            raise ValueError(
                "--benchmark-args, --sample-ids, and --sample-limit require --benchmark."
            )
        puzzle_opts = PuzzleOptions(puzzle=puzzle_key, puzzle_args=puzzle_args)
        puzzle_name, puzzle_bundle, puzzle_instance = _build_puzzle(puzzle_opts, default_hard=True)
        kwargs.update(
            benchmark=None,
            benchmark_name=None,
            benchmark_args=None,
            benchmark_bundle=None,
            benchmark_cli_options={},
            puzzle=puzzle_instance,
            puzzle_name=puzzle_name,
            puzzle_bundle=puzzle_bundle,
            puzzle_opts=puzzle_opts,
            k_max=puzzle_bundle.k_max,
        )
        return kwargs
    benchmark_key = benchmark_key or default_benchmark
    if benchmark_key not in bundles:
        raise ValueError(f"Unknown benchmark '{benchmark_key}'. Available: {list(bundles)}")
    benchmark_bundle = bundles[benchmark_key]
    benchmark_args = dict(benchmark_bundle.benchmark_args or {})
    if benchmark_args_override:
        try:
            benchmark_args.update(_json_object(benchmark_args_override, "--benchmark-args"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON provided to --benchmark-args: {exc}") from exc
    benchmark_instance = benchmark_bundle.benchmark(**benchmark_args)
    sample_ids = None
    if sample_ids_raw:
        try:
            sample_ids = [
                int(part.strip()) for part in sample_ids_raw.split(",") if part.strip() != ""
            ]
        except ValueError as exc:
            raise ValueError(
                "Invalid value in --sample-ids. Expected comma-separated integers."
            ) from exc
    linked_puzzle_bundle = _puzzle_bundles().get(benchmark_bundle.puzzle_name)
    kwargs["benchmark"] = benchmark_instance
    kwargs["benchmark_name"] = benchmark_key
    kwargs["benchmark_args"] = benchmark_args
    kwargs["benchmark_bundle"] = benchmark_bundle
    kwargs["benchmark_cli_options"] = {"sample_limit": sample_limit, "sample_ids": sample_ids}
    kwargs["puzzle"] = benchmark_instance.puzzle
    kwargs["puzzle_name"] = benchmark_key
    kwargs["puzzle_bundle"] = benchmark_bundle
    kwargs["puzzle_opts"] = PuzzleOptions(puzzle=benchmark_key)
    kwargs["k_max"] = linked_puzzle_bundle.k_max if linked_puzzle_bundle is not None else 50
    return kwargs


def resolve_search(kwargs: dict, *, variant: str = "default") -> dict:
    overrides = map_kwargs_to_pydantic(SearchOptions, kwargs)
    puzzle_bundle = kwargs["puzzle_bundle"]
    search_preset = kwargs.pop("search_preset")
    source_bundle = (
        _resolve_source_puzzle_bundle(puzzle_bundle)
        if isinstance(puzzle_bundle, (PuzzleBundle, BenchmarkBundle))
        else puzzle_bundle
    )
    search_options_configs = (
        source_bundle.search_options_configs if isinstance(source_bundle, PuzzleBundle) else None
    )
    if search_options_configs:
        if search_preset is not None:
            if search_preset not in search_options_configs:
                puzzle_name = kwargs.get("puzzle_name") or "unknown"
                raise ValueError(
                    f"Search preset '{search_preset}' not available for '{puzzle_name}'. Available: {list(search_options_configs.keys())}"
                )
            base_search_options = search_options_configs[search_preset]
        elif variant == "beam" and "beam" in search_options_configs:
            base_search_options = search_options_configs["beam"]
        else:
            base_search_options = search_options_configs.get("default", SearchOptions())
    elif search_preset is not None:
        puzzle_name = kwargs.get("puzzle_name") or "unknown"
        raise ValueError(f"Search preset '{search_preset}' not available for '{puzzle_name}'.")
    else:
        base_search_options = SearchOptions()
    search_opts = SearchOptions.model_validate(base_search_options.model_dump() | overrides)
    if search_opts.debug:
        print("Disabling JIT")
        jax.config.update("jax_disable_jit", True)
        search_opts.max_node_size = 10000
        search_opts.batch_size = 100
    if search_opts.batch_size > search_opts.max_node_size:
        raise ValueError(
            f"batch_size ({search_opts.batch_size}) cannot exceed max_node_size ({search_opts.max_node_size})."
        )
    kwargs["search_options"] = search_opts
    return kwargs


def resolve_eval(kwargs: dict, *, variant: str = "default") -> dict:
    overrides = map_kwargs_to_pydantic(EvalOptions, kwargs)
    puzzle_bundle = kwargs["puzzle_bundle"]
    eval_preset = kwargs.pop("eval_preset")
    source_bundle = (
        _resolve_source_puzzle_bundle(puzzle_bundle)
        if isinstance(puzzle_bundle, (PuzzleBundle, BenchmarkBundle))
        else puzzle_bundle
    )
    eval_options_configs = (
        source_bundle.eval_options_configs if isinstance(source_bundle, PuzzleBundle) else None
    )
    if eval_options_configs:
        if eval_preset is not None:
            if eval_preset not in eval_options_configs:
                puzzle_name = kwargs.get("puzzle_name") or kwargs.get("benchmark_name") or "unknown"
                raise ValueError(
                    f"Eval preset '{eval_preset}' not available for '{puzzle_name}'. Available: {list(eval_options_configs.keys())}"
                )
            base_eval_options = eval_options_configs[eval_preset]
        elif variant == "beam" and "beam" in eval_options_configs:
            base_eval_options = eval_options_configs["beam"]
        else:
            base_eval_options = eval_options_configs.get("default", EvalOptions())
    elif eval_preset is not None:
        puzzle_name = kwargs.get("puzzle_name") or kwargs.get("benchmark_name") or "unknown"
        raise ValueError(f"Eval preset '{eval_preset}' not available for '{puzzle_name}'.")
    else:
        base_eval_options = EvalOptions()

    def _parse_sweep_tokens(raw_val: Any, option_name: str, parser) -> Any:
        raw_str = str(raw_val)
        parts = [part.strip() for part in raw_str.split(",") if part.strip() != ""]
        if not parts:
            raise ValueError(f"Invalid {option_name} value: {raw_val!r}")
        parsed = [parser(part) for part in parts]
        return parsed[0] if len(parsed) == 1 else parsed

    def _parse_expansion_margin_token(token: str) -> float:
        if token.lower() == "inf":
            return float("inf")
        try:
            val = float(token)
        except ValueError as exc:
            raise ValueError(f"Invalid expansion_margin value: {token}") from exc
        if val < 0.0 or val != val:
            raise ValueError(f"Invalid expansion_margin value: {token} (must be >= 0 or 'inf').")
        return val

    def _parse_batch_size_token(token: str) -> int:
        val = parse_human_int(token)
        if val <= 0:
            raise ValueError(f"Invalid batch_size value: {token} (must be > 0).")
        return val

    def _parse_cost_weight_token(token: str) -> float:
        val = human_format_to_float(token)
        if val < 0.0 or val != val or val == float("inf"):
            raise ValueError(f"Invalid cost_weight value: {token} (must be finite and >= 0).")
        return val

    if "expansion_margin" in overrides and overrides["expansion_margin"] is not None:
        overrides["expansion_margin"] = _parse_sweep_tokens(
            overrides["expansion_margin"], "--expansion-margin", _parse_expansion_margin_token
        )
    if "batch_size" in overrides and overrides["batch_size"] is not None:
        overrides["batch_size"] = _parse_sweep_tokens(
            overrides["batch_size"], "--batch-size", _parse_batch_size_token
        )
    if "cost_weight" in overrides and overrides["cost_weight"] is not None:
        overrides["cost_weight"] = _parse_sweep_tokens(
            overrides["cost_weight"], "--cost-weight", _parse_cost_weight_token
        )
    eval_opts = EvalOptions.model_validate(
        base_eval_options.model_dump() | overrides
    ).resolve_for_eval_setup(has_benchmark=kwargs.get("benchmark") is not None)
    batch_sizes = (
        eval_opts.batch_size if isinstance(eval_opts.batch_size, list) else [eval_opts.batch_size]
    )
    for bs in batch_sizes:
        if bs > eval_opts.max_node_size:
            raise ValueError(
                f"batch_size ({bs}) cannot exceed max_node_size ({eval_opts.max_node_size})."
            )
    kwargs["eval_options"] = eval_opts
    return kwargs


def resolve_search_model(kwargs: dict, role: ModelRole, *, is_benchmark: bool) -> dict:
    """Resolve the heuristic or Q-function for ``test`` or ``benchmark`` commands."""
    model = kwargs.pop("model")
    neural = False if is_benchmark else kwargs.pop("neural")
    use_quantize = kwargs.pop("use_quantize")
    quant_type = kwargs.pop("quant_type")
    aqt_cfg = quant_type if use_quantize else None
    puzzle_bundle = kwargs.pop("puzzle_bundle")
    puzzle = kwargs["puzzle"]
    puzzle_name = kwargs["puzzle_name"]

    if is_benchmark:
        if model is None:
            if isinstance(puzzle_bundle, BenchmarkBundle):
                model = (
                    puzzle_bundle.default_heuristic_model
                    if role == "heuristic"
                    else puzzle_bundle.default_q_function_model
                )
            else:
                catalog = resolve_checkpoint_catalog(puzzle_bundle, role)
                if "default" not in catalog:
                    raise ValueError(
                        f"No default pretrained {role} checkpoint registered for puzzle "
                        f"'{puzzle_name}'. Pass --model <path>."
                    )
                model = "default"
    else:
        use_neural = neural or (model is not None)
        if not use_neural:
            if use_quantize:
                raise ValueError("--use-quantize (-q) requires --neural (-nn) or --model.")
            builder = puzzle_bundle.heuristic if role == "heuristic" else puzzle_bundle.q_function
            if builder is None:
                raise ValueError(f"{role} not available for puzzle '{puzzle_name}'.")
            kwargs[role] = builder(puzzle)
            return kwargs
        if model is None:
            model = "default"

    ref = resolve_model_ref(model, puzzle_bundle, role, puzzle)
    local_path, fallback_bp = ref.resolve(puzzle)
    component_cls = _COMPONENT_CLASSES[role]
    component = component_cls.from_checkpoint(
        puzzle, local_path, fallback_blueprint=fallback_bp
    ).to_inference(aqt_cfg=aqt_cfg)
    model_source = (
        f"alias:{ref.alias}"
        if isinstance(ref, RegistryModelRef)
        else f"checkpoint:{local_path.stem}"
    )
    attach_runtime_metadata(
        component,
        model_source=model_source,
        checkpoint_path=str(local_path),
        aqt_cfg=aqt_cfg,
    )
    kwargs[role] = component
    return kwargs


def resolve_visualize(kwargs: dict) -> dict:
    vis_kwargs = map_kwargs_to_pydantic(VisualizeOptions, kwargs)
    vis_opts = VisualizeOptions(**vis_kwargs)
    kwargs["visualize_options"] = vis_opts
    return kwargs


def validate_output_checkpoint_path(
    output_checkpoint: str | None, *, overwrite: bool
) -> Path | None:
    """Validate deterministic output checkpoint path and enforce no-clobber before training."""
    if output_checkpoint is None:
        return None
    target = Path(output_checkpoint).expanduser()
    if target.exists():
        if target.is_dir():
            raise IsADirectoryError(f"Output checkpoint path is a directory: '{target}'")
        if not overwrite:
            raise FileExistsError(
                f"Output checkpoint already exists: '{target}'. "
                "Pass --overwrite-checkpoint to replace it."
            )
    return target


def resolve_train(kwargs: dict, *, preset_category: str) -> dict:
    preset_map = _train_presets()[preset_category]
    puzzle_bundle = kwargs["puzzle_bundle"]
    user_kmax = kwargs.pop("k_max")
    final_kmax = user_kmax if user_kmax is not None else puzzle_bundle.k_max
    kwargs["k_max"] = final_kmax
    preset_name = kwargs.pop("preset")
    if preset_name not in preset_map:
        raise ValueError(f"Unknown training preset '{preset_name}'. Available: {list(preset_map)}")
    preset = preset_map[preset_name]
    if kwargs.get("optimizer") is not None and kwargs["optimizer"] not in OPTIMIZERS:
        raise ValueError(
            f"Unknown optimizer '{kwargs['optimizer']}'. Available: {list(OPTIMIZERS)}"
        )
    overrides = map_kwargs_to_pydantic(DistTrainOptions, kwargs)
    for key in list(kwargs.keys()):
        if key in DistTrainOptions.model_fields and kwargs[key] is None:
            kwargs.pop(key)
    if "loss_args" in overrides and isinstance(overrides["loss_args"], str):
        overrides["loss_args"] = _json_object(overrides["loss_args"], "--loss-args")
    if "optimizer_args" in overrides and isinstance(overrides["optimizer_args"], str):
        overrides["optimizer_args"] = _json_object(overrides["optimizer_args"], "--optimizer-args")
    train_opts = DistTrainOptions.model_validate(preset.model_dump() | overrides)
    validate_output_checkpoint_path(
        train_opts.output_checkpoint, overwrite=train_opts.overwrite_checkpoint
    )
    if train_opts.debug:
        print("Disabling JIT")
        jax.config.update("jax_disable_jit", True)
    kwargs["train_options"] = train_opts
    return kwargs


@dataclass(frozen=True)
class StageContinuationPlan:
    """Validated Stage-1 -> Stage-2 continuation offsets, lineage, and compatibility warnings."""

    log_step_offset: int
    lr_step_offset: int
    checkpoint_path: str | None
    checkpoint_sha256: str | None
    stage1_metadata: CheckpointTrainingMetadata | None
    compatibility_warnings: tuple[str, ...] = ()


def resolve_stage_continuation(
    *,
    train_options: DistTrainOptions,
    k_max: int,
    checkpoint_path: str | None,
    checkpoint_sha256: str | None,
    checkpoint_metadata: CheckpointTrainingMetadata | None,
) -> StageContinuationPlan:
    """Validate Stage-1 -> Stage-2 invariants and resolve effective step/LR offsets."""
    is_stage2 = train_options.experiment_stage == "td_from_warmup"
    if is_stage2 and not checkpoint_path:
        raise ValueError(
            "Stage-2 preset (experiment_stage='td_from_warmup') requires "
            "--checkpoint <stage1_warmup.pkl>."
        )

    warnings: list[str] = []
    if is_stage2 and checkpoint_metadata is not None:
        if checkpoint_metadata.k_max is not None and checkpoint_metadata.k_max != k_max:
            raise ValueError(
                f"Stage-1 checkpoint k_max ({checkpoint_metadata.k_max}) does not match "
                f"Stage-2 k_max ({k_max})."
            )
        if (
            checkpoint_metadata.using_hindsight_target is not None
            and checkpoint_metadata.using_hindsight_target != train_options.using_hindsight_target
        ):
            raise ValueError(
                "Stage-1 checkpoint using_hindsight_target "
                f"({checkpoint_metadata.using_hindsight_target}) does not match Stage-2 "
                f"using_hindsight_target ({train_options.using_hindsight_target})."
            )
        if (
            is_stage2
            and checkpoint_metadata.training_stage is not None
            and checkpoint_metadata.training_stage != "diffusion_warmup"
        ):
            warnings.append(
                f"Stage-2 checkpoint has training_stage={checkpoint_metadata.training_stage!r} "
                "(expected 'diffusion_warmup')."
            )
        if (
            checkpoint_metadata.dataset_batch_size is not None
            and checkpoint_metadata.dataset_batch_size != train_options.dataset_batch_size
        ):
            warnings.append(
                f"dataset_batch_size changed from Stage-1 ({checkpoint_metadata.dataset_batch_size}) "
                f"to Stage-2 ({train_options.dataset_batch_size})."
            )
        if (
            checkpoint_metadata.train_minibatch_size is not None
            and checkpoint_metadata.train_minibatch_size != train_options.train_minibatch_size
        ):
            warnings.append(
                f"train_minibatch_size changed from Stage-1 "
                f"({checkpoint_metadata.train_minibatch_size}) to Stage-2 "
                f"({train_options.train_minibatch_size})."
            )
        if (
            checkpoint_metadata.replay_ratio is not None
            and checkpoint_metadata.replay_ratio != train_options.replay_ratio
        ):
            warnings.append(
                f"replay_ratio changed from Stage-1 ({checkpoint_metadata.replay_ratio}) "
                f"to Stage-2 ({train_options.replay_ratio})."
            )
        if (
            checkpoint_metadata.sampling_non_backtracking_steps is not None
            and checkpoint_metadata.sampling_non_backtracking_steps
            != train_options.sampling_non_backtracking_steps
        ):
            warnings.append(
                "sampling_non_backtracking_steps changed from Stage-1 "
                f"({checkpoint_metadata.sampling_non_backtracking_steps}) to Stage-2 "
                f"({train_options.sampling_non_backtracking_steps})."
            )

    if train_options.log_step_offset is not None:
        log_step_offset = int(train_options.log_step_offset)
    elif (
        is_stage2
        and checkpoint_metadata is not None
        and checkpoint_metadata.completed_steps is not None
    ):
        log_step_offset = int(checkpoint_metadata.completed_steps)
    else:
        log_step_offset = 0
        if is_stage2:
            warnings.append(
                "Stage-2 checkpoint lacks Stage-1 completed_steps metadata; defaulting "
                "log_step_offset=0."
            )

    if train_options.lr_step_offset is not None:
        lr_step_offset = int(train_options.lr_step_offset)
    elif (
        is_stage2
        and checkpoint_metadata is not None
        and checkpoint_metadata.completed_grad_updates is not None
    ):
        lr_step_offset = int(checkpoint_metadata.completed_grad_updates)
    else:
        lr_step_offset = 0
        if is_stage2:
            warnings.append(
                "Stage-2 checkpoint lacks Stage-1 completed_grad_updates metadata; defaulting "
                "lr_step_offset=0."
            )

    if log_step_offset < 0:
        raise ValueError(f"log_step_offset must be non-negative, got {log_step_offset}.")
    if lr_step_offset < 0:
        raise ValueError(f"lr_step_offset must be non-negative, got {lr_step_offset}.")

    resolved_sha256 = checkpoint_sha256
    if checkpoint_path is not None and resolved_sha256 is None:
        ckpt_file = Path(checkpoint_path).expanduser()
        if ckpt_file.is_file():
            resolved_sha256 = compute_file_sha256(ckpt_file)

    return StageContinuationPlan(
        log_step_offset=log_step_offset,
        lr_step_offset=lr_step_offset,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=resolved_sha256,
        stage1_metadata=checkpoint_metadata,
        compatibility_warnings=tuple(warnings),
    )


def resolve_train_model(kwargs: dict, role: ModelRole) -> dict:
    """Build a fresh float32 blueprint model or warm-start from a local checkpoint."""
    blueprint = kwargs.pop("blueprint")
    blueprint_override = kwargs.pop("blueprint_override")
    checkpoint = kwargs.pop("checkpoint")

    if checkpoint is not None and (blueprint is not None or blueprint_override):
        raise ValueError(
            "--checkpoint cannot be combined with --blueprint (-bp) or --blueprint-override (-bo)."
        )

    puzzle_bundle = kwargs["puzzle_bundle"]
    puzzle = kwargs["puzzle"]
    puzzle_name = kwargs["puzzle_name"]
    train_options: DistTrainOptions = kwargs["train_options"]
    k_max = kwargs["k_max"] if "k_max" in kwargs else puzzle_bundle.k_max

    if train_options.using_hindsight_target and puzzle.fixed_target:
        raise ValueError(
            f"--using-hindsight-target (-her) is not supported for fixed-target puzzle "
            f"'{puzzle_name}'; use a '*-random' puzzle variant instead."
        )

    component_cls = _COMPONENT_CLASSES[role]
    if checkpoint is not None:
        ref = LocalCheckpointRef(
            path=Path(checkpoint).expanduser(),
            fallback_blueprint=_default_fallback_blueprint(puzzle_bundle, puzzle),
        )
        local_path, fallback_bp = ref.resolve(puzzle)
        component = component_cls.from_checkpoint(
            puzzle, local_path, fallback_blueprint=fallback_bp
        )
        checkpoint_sha256 = compute_file_sha256(local_path)
        continuation_plan = resolve_stage_continuation(
            train_options=train_options,
            k_max=k_max,
            checkpoint_path=str(local_path),
            checkpoint_sha256=checkpoint_sha256,
            checkpoint_metadata=component.training_metadata,
        )
        attach_runtime_metadata(
            component,
            model_source=f"checkpoint:{local_path.stem}",
            checkpoint_path=str(local_path),
            checkpoint_sha256=checkpoint_sha256,
        )
    else:
        continuation_plan = resolve_stage_continuation(
            train_options=train_options,
            k_max=k_max,
            checkpoint_path=None,
            checkpoint_sha256=None,
            checkpoint_metadata=None,
        )
        source = blueprint or puzzle_bundle.default_blueprint
        if source is None:
            raise ValueError(
                f"Puzzle '{puzzle_name}' has no default blueprint; pass --blueprint (-bp) explicitly."
            )
        resolved_bp = resolve_blueprint_for_puzzle(source, blueprint_override, puzzle)
        component = component_cls.from_blueprint(puzzle, resolved_bp)
        attach_runtime_metadata(
            component,
            model_source="fresh",
            blueprint_source=source,
            blueprint_overrides=blueprint_override,
        )

    kwargs[role] = component
    kwargs[_NEURAL_CONFIG_KEYS[role]] = component.blueprint.model_dump(mode="json")
    kwargs["continuation_plan"] = continuation_plan
    return kwargs
