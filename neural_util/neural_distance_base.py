from __future__ import annotations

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
from neural_util.basemodel import ResMLPModel
from neural_util.blueprint import (
    Blueprint,
    ConvResSpec,
    ResMLPSpec,
    blueprint_from_metadata,
)
from neural_util.conv_models import ConvResModel
from neural_util.dtypes import INFERENCE_PARAM_DTYPE, PARAM_DTYPE
from neural_util.param_manager import (
    align_params_dtype,
    load_params_with_metadata,
    merge_params,
    save_params_with_metadata,
)

_MODEL_CLASSES = {
    ResMLPSpec: ResMLPModel,
    ConvResSpec: ConvResModel,
}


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
        self.runtime_metadata: dict[str, Any] = {}
        self.checkpoint_format: Literal["blueprint", "legacy_nn_args"] | None = checkpoint_format
        self.aqt_cfg: str | None = None
        self.model_cls = _MODEL_CLASSES[type(blueprint.backbone)]
        self.model_kwargs: dict[str, Any] = {
            "cfg": blueprint.backbone,
            "head": blueprint.head,
            "action_size": self._action_size(puzzle),
            "aqt_cfg": None,
        }
        self.model = self.model_cls(**self.model_kwargs)
        self.params: Any = None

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
        allow_legacy_pickle: bool = False,
    ) -> Self:
        """Load canonical float32 weights and blueprint strictly from a local checkpoint file."""
        params, metadata = load_params_with_metadata(
            str(local_path), allow_legacy_pickle=allow_legacy_pickle
        )
        if params is None:
            raise ValueError(f"Checkpoint '{local_path}' contains no parameters.")

        if local_path.suffix != ".pkl":
            for required_key in ("role", "blueprint", "puzzle"):
                if metadata.get(required_key) is None:
                    raise ValueError(
                        f"Checkpoint '{local_path}' is missing required metadata field '{required_key}'."
                    )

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

        effective_fallback = fallback_blueprint if allow_legacy_pickle else None
        blueprint, checkpoint_format = blueprint_from_metadata(metadata, effective_fallback)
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
            merged_params = merge_params(instance.get_new_params(), aligned_params)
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

    def save_model(self, path: str, metadata: dict[str, Any] | None = None) -> None:
        if not path:
            raise ValueError("Checkpoint save path must be non-empty.")
        if self.aqt_cfg is not None:
            raise ValueError(
                "Cannot save quantized/serving parameters; save canonical float32 weights "
                "before calling to_inference()."
            )
        persisted_metadata: dict[str, Any] = {
            "blueprint": self.blueprint.model_dump(mode="json"),
            "puzzle": self.puzzle.export_metadata().to_dict(),
            "role": self.role,
            "extra": dict(metadata) if metadata is not None else {},
        }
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
