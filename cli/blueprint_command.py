"""Show the blueprint a preset, YAML file or checkpoint resolves to, and build it once."""

from dataclasses import asdict, dataclass
from typing import Annotated

import jax
import numpy as np
import tyro
from omegaconf import OmegaConf

from helpers.formatting import human_format

from .options import NeuralArgs, NeuralRole, TrainPuzzleArgs, build_neural_component, resolve_puzzle


@dataclass
class BlueprintArgs(TrainPuzzleArgs, NeuralArgs):
    """Without --param-path the blueprint is built with fresh weights; with it, the checkpoint
    is loaded and its saved blueprint wins over --model-type."""

    role: Annotated[NeuralRole, tyro.conf.arg(help="Network role to build.")] = "heuristic"


def blueprint_command(options: BlueprintArgs):
    kwargs = resolve_puzzle(asdict(options), use_seeds_flag=False)
    puzzle = kwargs["puzzle"]
    load = options.param_path is not None
    component = build_neural_component(
        kwargs["puzzle_bundle"],
        puzzle,
        kwargs["puzzle_name"],
        options.role,
        param_path=options.param_path,
        model_type=options.model_type or "default",
        reset_params=not load,
        blueprint_source=options.blueprint,
        blueprint_overrides=options.blueprint_override,
        aqt_cfg=options.quant_type if options.use_quantize else None,
    )[options.role]
    if not load:
        source = "preset (fresh weights)"
    elif "blueprint" in component.metadata:
        source = f"checkpoint {component.path}"
    else:
        source = f"pre-blueprint checkpoint {component.path} (preset + saved nn_args)"

    solve_config, state = puzzle.get_inits(jax.random.PRNGKey(0))
    if options.role == "heuristic":
        sample = component.distance(component.prepare_heuristic_parameters(solve_config), state)
    else:
        sample = component.q_value(component.prepare_q_parameters(solve_config), state)
    param_count = sum(leaf.size for leaf in jax.tree.leaves(component.params["params"]))

    print(f"# source: {source}")
    print(f"# puzzle: {puzzle.export_metadata().to_dict()}")
    print(f"# params: {human_format(param_count)}")
    values = np.round(np.asarray(sample, dtype=np.float64), 4).tolist()
    print(f"# {options.role} on PRNGKey(0) start: {values}")
    print(OmegaConf.to_yaml(component.blueprint.model_dump(mode="json")), end="")
