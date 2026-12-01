import pickle
from typing import Any

import chex
import jax
import jax.numpy as jnp
import numpy as np
from puxle import Puzzle, PuzzleMetadata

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
from neural_util.util import download_model, is_model_downloaded, resolve_model_path

_MODEL_CLASSES = {
    ResMLPSpec: ResMLPModel,
    ConvResSpec: ConvResModel,
}


class NeuralDistanceBase:
    """Builds a distance network from a blueprint and owns its parameters and checkpoint."""

    load_error_name = "NeuralDistance"

    def __init__(
        self,
        puzzle: Puzzle,
        blueprint: Blueprint,
        path: str | None = None,
        init_params: bool = True,
        aqt_cfg: str | None = None,
    ):
        self.puzzle = puzzle
        self.path = resolve_model_path(path) if path is not None else None
        self.metadata = {}
        self._preloaded_params = None
        if self.path is not None and not init_params:
            self.metadata = self._preload_metadata()
            saved_puzzle = self.metadata.get("puzzle")
            if saved_puzzle is not None:
                trained_on = PuzzleMetadata.from_dict(saved_puzzle)
                current = puzzle.export_metadata()
                if trained_on != current:
                    raise ValueError(
                        f"{self.path} was trained on {trained_on.to_dict()}, "
                        f"not on {current.to_dict()}"
                    )
            # The checkpoint's own blueprint describes its weights; the request only fills gaps
            # in checkpoints written before blueprints existed.
            blueprint, _ = blueprint_from_metadata(self.metadata, blueprint)
        if blueprint.encoder.is_fixed and not puzzle.fixed_target:
            raise ValueError(
                f"encoder '{blueprint.encoder.kind}' omits the goal (goal: fixed) but "
                f"{type(puzzle).__name__} samples goals; set encoder.goal=random"
            )
        if aqt_cfg is not None and not blueprint.backbone.quantizable:
            raise ValueError(f"backbone '{blueprint.backbone.kind}' does not support AQT.")
        self.blueprint = blueprint
        self.is_fixed = blueprint.encoder.is_fixed
        self.aqt_cfg = aqt_cfg
        self.model_cls = _MODEL_CLASSES[type(blueprint.backbone)]
        self.model_kwargs = {
            "cfg": blueprint.backbone,
            "head": blueprint.head,
            "action_size": self._action_size(puzzle),
            "aqt_cfg": get_aqt_cfg(aqt_cfg),
        }
        self.model = self.model_cls(**self.model_kwargs)
        if self.path is not None and not init_params:
            self.params = self.load_model()
        else:
            self.params = self.get_new_params()

    def _action_size(self, puzzle: Puzzle) -> int:
        return 1

    def get_new_params(self):

        return self.model.init(
            jax.random.PRNGKey(np.random.randint(0, 2**32 - 1)),
            self._sample_input(),
        )

    def load_model(self):
        try:
            params = self._preloaded_params
            metadata = self.metadata
            resolved_path = self.path
            if params is None:
                if resolved_path is None:
                    raise FileNotFoundError("Model path is required when init_params is False.")
                resolved_path = resolve_model_path(resolved_path)
                if not is_model_downloaded(resolved_path):
                    resolved_path = download_model(resolved_path)
                params, metadata = load_params_with_metadata(resolved_path)
            if resolved_path is not None:
                self.path = resolved_path
            assert params is not None, f"Failed to load parameters from {self.path}"
            self.metadata = metadata or {}

            params = align_params_dtype(params, PARAM_DTYPE)
            params = merge_params(self.get_new_params(), params)

            if self.aqt_cfg is not None:
                print("Converting model to serving mode (AQT)...")
                self.model, params = convert_to_serving(
                    self.model_cls,
                    params,
                    self._sample_input(),
                    **self.model_kwargs,
                )
                if INFERENCE_PARAM_DTYPE is not None:
                    # Downcast everything except the frozen 'aqt' collection: its int8
                    # qvalues must stay int8 and its scale dtypes drive dequant dtypes.
                    params = {
                        col: tree
                        if col == "aqt"
                        else align_params_dtype(tree, INFERENCE_PARAM_DTYPE)
                        for col, tree in params.items()
                    }
            elif INFERENCE_PARAM_DTYPE is not None:
                params = align_params_dtype(params, INFERENCE_PARAM_DTYPE)

            self.model.apply(
                params,
                self._sample_input(),
                training=False,
                rngs={"params": jax.random.PRNGKey(0)},
            )
            self._preloaded_params = None
            return params
        except (
            FileNotFoundError,
            pickle.PickleError,
            ValueError,
            RuntimeError,
            OSError,
        ) as e:
            raise ValueError(f"Error loading {self.load_error_name} model: {e}") from e

    def save_model(self, path: str = None, metadata: dict | None = None):
        path = path or self.path
        if metadata is None:
            metadata = {}
        combined_metadata = {
            **self.metadata,
            **metadata,
            "puzzle": self.puzzle.export_metadata().to_dict(),
            "blueprint": self.blueprint.model_dump(mode="json"),
        }
        # Superseded by ``blueprint`` and ``puzzle`` once the checkpoint is written again.
        combined_metadata.pop("nn_args", None)
        combined_metadata.pop("puzzle_type", None)
        save_params_with_metadata(path, self.params, combined_metadata)
        self.metadata = combined_metadata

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

    def _preload_metadata(self):
        from neural_util.preprocessing import preload_metadata

        params, metadata, resolved_path = preload_metadata(
            self.path, is_model_downloaded, download_model, load_params_with_metadata
        )
        if params is not None:
            self._preloaded_params = params
        self.path = resolved_path
        return metadata
