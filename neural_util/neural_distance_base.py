from __future__ import annotations

import math
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

import chex
import flax.errors
import jax
import jax.numpy as jnp
import numpy as np
from puxle import Puzzle, PuzzleMetadata
from rich.console import Console

from neural_util.aqt_utils import convert_to_serving, get_aqt_cfg
from neural_util.basemodel import DistanceModel, ResMLPModel, TokenGMLPSwiGLUModel
from neural_util.blueprint import (
    Blueprint,
    ConvResSpec,
    ResMLPSpec,
    TokenGMLPSpec,
    blueprint_from_metadata,
)
from neural_util.conv_models import ConvResModel
from neural_util.dtypes import DTYPE, INFERENCE_PARAM_DTYPE, PARAM_DTYPE
from neural_util.hardware_specs import get_active_device, query_active_gpu_hardware_specs
from neural_util.param_manager import (
    CheckpointTrainingMetadata,
    align_params_dtype,
    load_params_with_metadata,
    merge_params,
    save_params_with_metadata,
)

_MODEL_CLASSES: dict[type[ResMLPSpec | TokenGMLPSpec | ConvResSpec], type[DistanceModel]] = {
    ResMLPSpec: ResMLPModel,
    TokenGMLPSpec: TokenGMLPSwiGLUModel,
    ConvResSpec: ConvResModel,
}
# Fallback GPU L2 working-set budget used when runtime GPU geometry is unavailable
# (e.g. CPU default_device scopes, Metal, or inaccessible driver attributes).
_GPU_L2_TARGET_BYTES = 62 * 1024 * 1024
_TPU_PREFERRED_EVAL_BATCH_SIZE = 16384
# Half-step {2^k, 3*2^k} ladder: every rung is 128-lane Tensor Core aligned and preserves
# exact mutual divisibility (r0 % r1 == 0, r1 % r2 == 0) in SL-MR3 eval radices.
_PREFERRED_EVAL_CAPS = (1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384)
_GEMM_TILE_SIZE = 128
_L2_USABLE_FRACTION = 0.90
_L2_PARAM_CONFLICT_FRACTION = 0.25
_L2_SNAP_MARGIN = 1.05
_SM_FLOOR_WAVES = 1.5


def _strip_fixed_target(puzzle_dict: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(puzzle_dict)
    cleaned.pop("fixed_target", None)
    cfg = cleaned.get("config")
    if isinstance(cfg, dict):
        cleaned_cfg = dict(cfg)
        cleaned_cfg.pop("fixed_target", None)
        cleaned["config"] = cleaned_cfg
    return cleaned


class NeuralDistanceBase:
    """Builds a distance network from a blueprint and owns its parameters and checkpoint."""

    role: ClassVar[Literal["heuristic", "qfunction"]]

    def __init__(
        self,
        puzzle: Puzzle,
        blueprint: Blueprint,
        *,
        path: str | None = None,
        metadata: dict[str, Any] | None = None,
        checkpoint_format: Literal["blueprint", "legacy_nn_args"] | None = None,
    ) -> None:
        self.puzzle = puzzle
        self.blueprint = blueprint
        self.is_fixed = blueprint.encoder.is_fixed
        self.path: str | None = path
        self.metadata: dict[str, Any] = dict(metadata or {})
        self.training_metadata: CheckpointTrainingMetadata | None = (
            CheckpointTrainingMetadata.from_metadata(self.metadata)
        )
        self.runtime_metadata: dict[str, Any] = {}
        self.checkpoint_format: Literal["blueprint", "legacy_nn_args"] | None = checkpoint_format
        self.aqt_cfg: str | None = None
        self.model_cls = _MODEL_CLASSES[type(blueprint.backbone)]
        self.model_kwargs: dict[str, Any] = {
            "cfg": blueprint.backbone,
            "head": blueprint.head,
            "action_size": self._action_size(puzzle),
            "aqt_cfg": None,
            **blueprint.encoder.model_kwargs(puzzle),
        }
        self.model = self.model_cls(**self.model_kwargs)
        self.params: Any = None

    @property
    def preferred_eval_batch_size(self) -> int | None:
        """Hardware-aware inference batch ceiling derived analytically from the blueprint."""
        active_device = get_active_device()
        if active_device is not None:
            if active_device.platform == "tpu":
                return _TPU_PREFERRED_EVAL_BATCH_SIZE
        elif jax.default_backend() == "tpu":
            return _TPU_PREFERRED_EVAL_BATCH_SIZE

        backbone = self.blueprint.backbone
        if isinstance(backbone, ResMLPSpec):
            # Peak live bf16 activation footprint per sample across the initial projection
            # and residual block skip/norm buffers (~2.6x initial_dim vs ~10x hidden_dim).
            hidden_dim = backbone.hidden_dim * backbone.hidden_node_multiplier
            bytes_per_sample = max(2.6 * backbone.initial_dim, 10.0 * hidden_dim)
        elif isinstance(backbone, TokenGMLPSpec):
            if not isinstance(self.model, TokenGMLPSwiGLUModel):
                raise TypeError(
                    f"Expected TokenGMLPSwiGLUModel for TokenGMLPSpec, got {type(self.model)!r}"
                )
            enc_spec = jax.eval_shape(
                self.pre_process,
                self.puzzle.SolveConfig.default(),
                self.puzzle.State.default(),
            )
            num_tokens = int(enc_spec.shape[0])
            # Peak live bf16 activation footprint per sample across embedding
            # one-hot contraction, optional token mixer (~4.5 live buffers after
            # XLA fusion of u/v/gate/out, keeping L2-resident headroom without
            # spilling wider token grids), and SwiGLU residual blocks
            # (skip + norm + gate_up + silu*up).
            bytes_per_sample = max(
                2.0 * num_tokens * (self.model.vocab_size + backbone.d_e),
                9.0 * num_tokens * backbone.d_e if backbone.mixer_layers > 0 else 0.0,
                4.0 * backbone.dim + 6.0 * backbone.ff_dim,
            )
            hidden_dim = backbone.dim
        elif isinstance(backbone, ConvResSpec):
            enc_spec = jax.eval_shape(
                self.pre_process,
                self.puzzle.SolveConfig.default(),
                self.puzzle.State.default(),
            )
            spatial_elems = math.prod(enc_spec.shape[:-1]) * backbone.channels
            # cuDNN kConvolution thunks break XLA command-buffer capture, so each extra
            # loop trip pays a host sync; allow ~2x larger chunk ceiling before splitting.
            bytes_per_sample = max(3.0 * spatial_elems, 10.0 * backbone.dense_dim)
            hidden_dim = max(backbone.dense_dim, backbone.channels)
        else:
            raise TypeError(f"Unsupported backbone spec for batch sizing: {type(backbone)!r}")

        param_bytes = 0
        if self.params is not None:
            # Body matmuls compute in DTYPE (bf16), so cap floating weight bytes at DTYPE
            # width even if master weights stay in fp32; preserve integer leaf widths
            # (e.g. AQT int8 qvalues).
            compute_itemsize = int(jnp.dtype(DTYPE).itemsize)
            param_bytes = sum(
                int(leaf.size)
                * (
                    min(int(leaf.dtype.itemsize), compute_itemsize)
                    if jnp.issubdtype(leaf.dtype, jnp.floating)
                    else int(leaf.dtype.itemsize)
                )
                for leaf in jax.tree_util.tree_leaves(self.params)
                if isinstance(leaf, (jax.Array, np.ndarray))
            )

        gpu_specs = query_active_gpu_hardware_specs()
        if gpu_specs is None:
            # Layers stream sequentially so only a fraction (~25%) of weights compete with
            # live activation buffers in L2 at any instant.
            available_bytes = max(
                16 * 1024 * 1024,
                _GPU_L2_TARGET_BYTES - int(_L2_PARAM_CONFLICT_FRACTION * param_bytes),
            )
            raw_cap = available_bytes / bytes_per_sample
            eligible = [cap for cap in _PREFERRED_EVAL_CAPS if cap <= raw_cap]
            return eligible[-1] if eligible else _PREFERRED_EVAL_CAPS[0]

        n_tiles_n = max(1, math.ceil(hidden_dim / _GEMM_TILE_SIZE))
        m_one_wave = math.ceil(gpu_specs.sm_count / n_tiles_n) * _GEMM_TILE_SIZE
        m_floor = math.ceil(_SM_FLOOR_WAVES * gpu_specs.sm_count / n_tiles_n) * _GEMM_TILE_SIZE
        m_l2 = (
            max(
                0.0,
                _L2_USABLE_FRACTION * gpu_specs.l2_cache_bytes
                - _L2_PARAM_CONFLICT_FRACTION * param_bytes,
            )
            / bytes_per_sample
        )
        if m_l2 < m_one_wave:
            # DRAM streaming regime: even a single SM wave exceeds L2 capacity, so
            # amortize weight reads and launches with the largest eval cap.
            return _PREFERRED_EVAL_CAPS[-1]

        c_floor = next(
            (cap for cap in _PREFERRED_EVAL_CAPS if cap >= m_floor),
            _PREFERRED_EVAL_CAPS[-1],
        )
        l2_eligible = [cap for cap in _PREFERRED_EVAL_CAPS if cap <= _L2_SNAP_MARGIN * m_l2]
        c_l2 = l2_eligible[-1] if l2_eligible else _PREFERRED_EVAL_CAPS[0]
        return max(c_floor, c_l2)

    @staticmethod
    def _validate_goal_compatibility(puzzle: Puzzle, blueprint: Blueprint) -> None:
        if blueprint.encoder.is_fixed and not puzzle.fixed_target:
            raise ValueError(
                f"encoder '{blueprint.encoder.kind}' omits the goal (goal: fixed) but "
                f"{type(puzzle).__name__} samples goals; set encoder.goal=random"
            )

    @classmethod
    def from_blueprint(cls, puzzle: Puzzle, blueprint: Blueprint) -> Self:
        """Construct a fresh float32 model from a validated blueprint."""
        cls._validate_goal_compatibility(puzzle, blueprint)
        instance = cls(puzzle, blueprint, path=None, metadata={}, checkpoint_format=None)
        instance.params = instance.get_new_params()
        return instance

    @classmethod
    def from_checkpoint(
        cls,
        puzzle: Puzzle,
        local_path: Path,
        *,
        fallback_blueprint: Blueprint | None = None,
    ) -> Self:
        """Load canonical float32 weights and blueprint strictly from a local checkpoint file."""
        params, metadata = load_params_with_metadata(str(local_path))
        if params is None:
            raise ValueError(f"Checkpoint '{local_path}' contains no parameters.")

        saved_puzzle = metadata.get("puzzle")
        if saved_puzzle is not None:
            if not isinstance(saved_puzzle, dict):
                raise ValueError(f"Checkpoint '{local_path}' has invalid 'puzzle' metadata.")
            try:
                trained_on = PuzzleMetadata.from_dict(_strip_fixed_target(saved_puzzle))
            except (KeyError, TypeError) as exc:
                raise ValueError(
                    f"Checkpoint '{local_path}' has malformed puzzle metadata: {exc}"
                ) from exc
            current = puzzle.export_metadata()
            current_cfg = dict(current.config)
            current_cfg.pop("fixed_target", None)
            comparable_current = PuzzleMetadata(
                name=current.name,
                action_size=current.action_size,
                config=current_cfg,
            )
            if trained_on != comparable_current:
                raise ValueError(
                    f"'{local_path}' was trained on {trained_on.to_dict()}, "
                    f"not on {comparable_current.to_dict()}"
                )

        saved_role = metadata.get("role")
        if saved_role is not None and saved_role != cls.role:
            raise ValueError(
                f"Checkpoint '{local_path}' has role '{saved_role}', expected '{cls.role}'."
            )

        blueprint, checkpoint_format = blueprint_from_metadata(metadata, fallback_blueprint)
        if checkpoint_format == "legacy_nn_args":
            Console(stderr=True).print(
                f"Notice: reconstructing legacy pre-blueprint checkpoint '{local_path}' "
                "using catalog/default blueprint fallback.",
                markup=False,
            )

        cls._validate_goal_compatibility(puzzle, blueprint)

        instance = cls(
            puzzle,
            blueprint,
            path=str(local_path),
            metadata=metadata,
            checkpoint_format=checkpoint_format,
        )
        aligned_params = align_params_dtype(params, PARAM_DTYPE)
        try:
            # The strict merge replaces every leaf. Trace the expected tree without
            # allocating random weights, then validate the loaded values with apply.
            merged_params = merge_params(jax.eval_shape(instance.get_new_params), aligned_params)
            instance.model.apply(
                merged_params,
                instance._sample_input(),
                training=False,
                rngs={"params": jax.random.PRNGKey(0)},
            )
        except (ValueError, TypeError, flax.errors.ScopeParamShapeError) as exc:
            if checkpoint_format == "legacy_nn_args":
                raise ValueError(
                    f"Failed to reconstruct legacy pre-blueprint checkpoint '{local_path}': "
                    f"{exc}. This file predates blueprint metadata; use a registered "
                    "pretrained alias (--model <alias>) or migrate the checkpoint."
                ) from exc
            raise ValueError(
                f"Checkpoint '{local_path}' parameters do not match blueprint: {exc}"
            ) from exc

        instance.params = merged_params
        return instance

    def to_inference(self, aqt_cfg: str | None = None) -> Self:
        """Convert weights for inference (optional AQT serving conversion and bfloat16 cast)."""
        if aqt_cfg is not None:
            if not self.blueprint.backbone.quantizable:
                raise ValueError(f"backbone '{self.blueprint.backbone.kind}' does not support AQT.")
            print("Converting model to serving mode (AQT)...")
            self.aqt_cfg = aqt_cfg
            self.model_kwargs["aqt_cfg"] = get_aqt_cfg(aqt_cfg)
            self.model, params = convert_to_serving(
                self.model_cls,
                self.params,
                self._sample_input(),
                **self.model_kwargs,
            )
            if INFERENCE_PARAM_DTYPE is not None:
                # Downcast everything except the frozen 'aqt' collection: its int8
                # qvalues must stay int8 and its scale dtypes drive dequant dtypes.
                params = {
                    col: (tree if col == "aqt" else align_params_dtype(tree, INFERENCE_PARAM_DTYPE))
                    for col, tree in params.items()
                }
            self.model.apply(
                params,
                self._sample_input(),
                training=False,
                rngs={"params": jax.random.PRNGKey(0)},
            )
            self.params = params
        elif INFERENCE_PARAM_DTYPE is not None:
            self.params = align_params_dtype(self.params, INFERENCE_PARAM_DTYPE)
        return self

    def display_metadata(self) -> dict[str, Any]:
        """Return persisted checkpoint metadata combined with ephemeral runtime telemetry."""
        info = {
            key: value
            for key, value in self.metadata.items()
            if key not in ("runtime", "nn_args", "puzzle_type")
        }
        info["blueprint"] = self.blueprint.model_dump(mode="json")
        info["puzzle"] = self.puzzle.export_metadata().to_dict()
        info["role"] = self.role
        if self.runtime_metadata:
            info["runtime"] = dict(self.runtime_metadata)
        return info

    def _action_size(self, puzzle: Puzzle) -> int:
        return 1

    def get_new_params(self):
        return self.model.init(
            jax.random.PRNGKey(np.random.randint(0, 2**32 - 1)),
            self._sample_input(),
        )

    def save_model(
        self,
        path: str,
        metadata: dict[str, Any] | None = None,
        *,
        training_metadata: CheckpointTrainingMetadata | None = None,
    ) -> None:
        if not path:
            raise ValueError("Checkpoint save path must be non-empty.")
        persisted_metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}
        if training_metadata is not None:
            persisted_metadata.update(training_metadata.to_metadata_dict())
        persisted_metadata.update(
            {
                "blueprint": self.blueprint.model_dump(mode="json"),
                "puzzle": self.puzzle.export_metadata().to_dict(),
                "role": self.role,
            }
        )
        save_params_with_metadata(path, self.params, persisted_metadata)

    def _params_from_kwargs(self, **kwargs: Any):
        if "params" in kwargs and kwargs["params"] is not None:
            return kwargs["params"]
        return self.params

    def batched_pre_process(
        self, solve_configs: Puzzle.SolveConfig, current: Puzzle.State
    ) -> chex.Array:
        return jax.vmap(self.pre_process, in_axes=(None, 0))(solve_configs, current)

    def _batched_model_values(
        self, params, solve_config: Puzzle.SolveConfig, current: Puzzle.State
    ) -> jax.Array:
        x = self.batched_pre_process(solve_config, current)
        x = self.model.apply(params, x, training=False, rngs={"params": jax.random.PRNGKey(0)})
        return self.post_process(x)

    def _model_values(
        self, params, solve_config: Puzzle.SolveConfig, current: Puzzle.State
    ) -> jax.Array:
        x = self.pre_process(solve_config, current)
        x = jnp.expand_dims(x, axis=0)
        x = self.model.apply(params, x, training=False, rngs={"params": jax.random.PRNGKey(0)})
        return self.post_process(x)

    def _sample_input(self):
        dummy_solve_config = self.puzzle.SolveConfig.default()
        dummy_current = self.puzzle.State.default()
        return jnp.expand_dims(self.pre_process(dummy_solve_config, dummy_current), axis=0)

    def pre_process(self, solve_config: Puzzle.SolveConfig, current: Puzzle.State) -> chex.Array:
        return self.blueprint.encoder.encode(self.puzzle, solve_config, current)

    def post_process(self, x: jax.Array) -> jax.Array:
        return x
