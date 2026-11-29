"""Model blueprints: the validated, persisted description of a neural distance network.

A blueprint names an input encoder, a backbone and an output head. Presets live as YAML in
``neural_util/blueprints``; a preset may name another preset under ``base`` and override it.
Checkpoints store the resolved blueprint so they load without the preset that created them.
A component whose ``kind`` changes in an override or child preset is replaced, not merged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Sequence

import yaml
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from neural_util.encoders import ENCODER_CLASSES_BY_KIND, EncoderSpec, InputKind
from neural_util.heads import HeadSpec
from neural_util.modules import ACTIVATION_FN_REGISTRY, NORM_FN_REGISTRY, RESBLOCK_REGISTRY

PRESET_DIR = Path(__file__).with_name("blueprints")


class Spec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class BackboneBase(Spec):
    input_kind: ClassVar[InputKind] = "flat"
    # Backbones that cannot run AQT quantization are rejected before the model is built.
    quantizable: ClassVar[bool] = True


class ResMLPSpec(BackboneBase):
    kind: Literal["resmlp"] = "resmlp"
    Res_N: int = Field(4, ge=0)
    initial_dim: int = Field(5000, gt=0)
    hidden_N: int = Field(1, ge=0)
    hidden_dim: int = Field(1000, gt=0)
    norm_fn: str = "batch"
    activation: str = "swish"
    resblock_fn: str = "standard"
    use_swiglu: bool = False
    hidden_node_multiplier: int = Field(1, gt=0)
    tail_head_precision: int = Field(0, ge=0)

    @field_validator("norm_fn", "activation", "resblock_fn")
    @classmethod
    def _registered(cls, value: str, info) -> str:
        registry = {
            "norm_fn": [name for name in NORM_FN_REGISTRY if name != "instance"],
            "activation": ACTIVATION_FN_REGISTRY,
            "resblock_fn": RESBLOCK_REGISTRY,
        }[info.field_name]
        if value not in registry:
            if info.field_name == "norm_fn" and value == "instance":
                raise ValueError(
                    "ResMLP has no spatial axes for instance normalization. "
                    "Use norm_fn='layer' to normalize the feature axis."
                )
            raise ValueError(f"unknown {info.field_name} '{value}'; choose from {list(registry)}")
        return value

    @model_validator(mode="after")
    def _valid_tail_head_precision(self) -> ResMLPSpec:
        if not 0 <= self.tail_head_precision <= self.Res_N:
            raise ValueError(
                f"tail_head_precision ({self.tail_head_precision}) must be between 0 "
                f"and Res_N ({self.Res_N})."
            )
        return self


class SwiGLUResMLPSpec(BackboneBase):
    kind: Literal["swiglu_resmlp"] = "swiglu_resmlp"
    dim: int = Field(1152, gt=0)
    ff_dim: int = Field(1024, gt=0)
    num_blocks: int = Field(4, gt=0)


class TokenGMLPSpec(BackboneBase):
    input_kind: ClassVar[InputKind] = "tokens"
    kind: Literal["token_gmlp"] = "token_gmlp"
    d_e: int = Field(32, gt=0)
    mixer_layers: int = Field(1, ge=0)
    dim: int = Field(1152, gt=0)
    ff_dim: int = Field(920, gt=0)
    num_blocks: int = Field(4, gt=0)
    # 0 disables chunking; chunking regroups rows only for row-independent inference.
    eval_chunk_size: int = Field(16384, ge=0)


class ConvResSpec(BackboneBase):
    input_kind: ClassVar[InputKind] = "grid"
    quantizable: ClassVar[bool] = False
    kind: Literal["conv_res"] = "conv_res"
    channels: int = Field(64, gt=0)
    dense_dim: int = Field(512, gt=0)
    norm_fn: str = "batch"
    block_norm_fn: str | None = None

    @field_validator("norm_fn")
    @classmethod
    def _registered(cls, value: str) -> str:
        if value not in NORM_FN_REGISTRY:
            raise ValueError(f"unknown norm_fn '{value}'; choose from {list(NORM_FN_REGISTRY)}")
        return value

    @field_validator("block_norm_fn")
    @classmethod
    def _registered_block_norm(cls, value: str | None) -> str | None:
        if value is not None and value not in NORM_FN_REGISTRY:
            raise ValueError(
                f"unknown block_norm_fn '{value}'; choose from {list(NORM_FN_REGISTRY)}"
            )
        return value


BackboneSpec = Annotated[
    ResMLPSpec | SwiGLUResMLPSpec | TokenGMLPSpec | ConvResSpec, Field(discriminator="kind")
]


class Blueprint(Spec):
    encoder: EncoderSpec
    backbone: BackboneSpec
    head: HeadSpec

    @model_validator(mode="after")
    def _encoder_feeds_backbone(self) -> Blueprint:
        if self.encoder.input_kind != self.backbone.input_kind:
            raise ValueError(
                f"encoder '{self.encoder.kind}' emits {self.encoder.input_kind} input but "
                f"backbone '{self.backbone.kind}' expects {self.backbone.input_kind} input"
            )
        return self


_COMPONENTS = ("encoder", "backbone", "head")


def _merge(base: DictConfig, top: DictConfig) -> DictConfig:
    base = base.copy()
    for part in _COMPONENTS:
        top_part, base_part = top.get(part), base.get(part)
        if (
            isinstance(top_part, DictConfig)
            and isinstance(base_part, DictConfig)
            and "kind" in top_part
            and "kind" in base_part
            and top_part["kind"] != base_part["kind"]
        ):
            del base[part]
    merged = OmegaConf.merge(base, top)
    if not isinstance(merged, DictConfig):
        raise ValueError("blueprint trees must be mappings")
    return merged


def _preset_tree(source: str, _seen: frozenset[Path] = frozenset()) -> DictConfig:
    path = Path(source) if source.endswith((".yaml", ".yml")) else PRESET_DIR / f"{source}.yaml"
    if not path.is_file():
        presets = sorted(str(p.relative_to(PRESET_DIR))[:-5] for p in PRESET_DIR.rglob("*.yaml"))
        raise FileNotFoundError(f"blueprint '{source}' not found; presets: {presets}")
    resolved_path = path.resolve()
    if resolved_path in _seen:
        raise ValueError(f"cyclic blueprint inheritance involving '{path}'")
    try:
        tree = OmegaConf.load(path)
    except (yaml.YAMLError, OmegaConfBaseException) as exc:
        raise ValueError(f"invalid blueprint YAML in '{path}': {exc}") from exc
    if not isinstance(tree, DictConfig):
        raise ValueError(f"blueprint file {path} must contain a mapping")
    base = tree.pop("base", None)
    if base is None:
        return tree
    if not isinstance(base, str):
        raise ValueError(
            f"blueprint 'base' in '{path}' must be a string, got {type(base).__name__}"
        )
    return _merge(_preset_tree(base, _seen | {resolved_path}), tree)


def _merged_blueprint_container(source: str, overrides: Sequence[str]) -> dict[str, Any]:
    for entry in overrides:
        if "=" not in entry:
            raise ValueError(
                f"Invalid blueprint override '{entry}': expected 'key=value' dotlist syntax."
            )
    try:
        tree = _merge(_preset_tree(source), OmegaConf.from_dotlist(list(overrides)))
        # resolve=False prevents user YAML files from triggering OmegaConf resolvers (${oc.env:...}).
        container = OmegaConf.to_container(tree, resolve=False)
    except (yaml.YAMLError, OmegaConfBaseException) as exc:
        raise ValueError(f"invalid blueprint override or YAML: {exc}") from exc
    if not isinstance(container, dict):
        raise ValueError("blueprint must resolve to a mapping")
    return {str(k): v for k, v in container.items()}


def load_blueprint(source: str, overrides: Sequence[str] = ()) -> Blueprint:
    """Resolve a preset name or YAML path, then apply dotlist overrides such as ``head.kind=hlg``."""
    return Blueprint.model_validate(_merged_blueprint_container(source, overrides))


def resolve_blueprint_for_puzzle(source: str, overrides: Sequence[str], puzzle: Any) -> Blueprint:
    """Resolve a blueprint for a puzzle, filling omitted encoder goal mode before validation."""
    data = _merged_blueprint_container(source, overrides)
    encoder_data = data.get("encoder")
    if isinstance(encoder_data, dict) and "goal" not in encoder_data:
        encoder_cls = ENCODER_CLASSES_BY_KIND.get(str(encoder_data.get("kind", "")))
        if encoder_cls is not None and encoder_cls.supports_goal:
            encoder_data["goal"] = "fixed" if puzzle.fixed_target else "random"
    blueprint = Blueprint.model_validate(data)
    try:
        puzzle_name = puzzle.export_metadata().name
    except NotImplementedError:
        puzzle_name = None
    if puzzle_name is not None and puzzle_name not in blueprint.encoder.supported_puzzles:
        raise ValueError(
            f"Encoder '{blueprint.encoder.kind}' supports {blueprint.encoder.supported_puzzles}, "
            f"not puzzle family '{puzzle_name}'."
        )
    return blueprint


# Checkpoints written before blueprints stored only constructor overrides as flat ``nn_args``.
# ``ResMLPModel`` filled the rest from these constructor defaults, which presets may since have
# changed (the preset policy is ``swish``; the old constructor default was ``relu``).
_PRE_BLUEPRINT_RESMLP = ResMLPSpec(
    Res_N=4,
    initial_dim=5000,
    hidden_N=1,
    hidden_dim=1000,
    norm_fn="batch",
    activation="relu",
    resblock_fn="standard",
    use_swiglu=False,
    hidden_node_multiplier=1,
    tail_head_precision=0,
)
_LEGACY_HEAD_KEYS = {
    "categorial_n": "categorial_n",
    "vmin": "vmin",
    "vmax": "vmax",
    "_sigma": "sigma",
}
# The token encoder derives the vocabulary from the puzzle; a saved table of another size fails
# the parameter-shape check when the weights are applied.
_LEGACY_PUZZLE_DERIVED_KEYS = {"vocab_size"}


def blueprint_from_metadata(
    metadata: dict[str, Any], fallback_blueprint: Blueprint | None
) -> tuple[Blueprint, Literal["blueprint", "legacy_nn_args"]]:
    """Return the checkpoint's own blueprint; pre-blueprint checkpoints overlay ``nn_args``."""
    saved = metadata.get("blueprint")
    if saved is not None:
        return Blueprint.model_validate(saved), "blueprint"
    if fallback_blueprint is None:
        raise ValueError(
            "Checkpoint predates blueprint metadata and has no registered fallback blueprint; "
            "use a registered pretrained alias or migrate the checkpoint."
        )
    resolved = fallback_blueprint.model_dump(mode="json")
    if isinstance(fallback_blueprint.backbone, ResMLPSpec):
        resolved["backbone"] = _PRE_BLUEPRINT_RESMLP.model_dump(mode="json")
    nn_args = metadata.get("nn_args") or {}
    if any(key in _LEGACY_HEAD_KEYS for key in nn_args):
        resolved["head"]["kind"] = "hlg"
    for key, value in nn_args.items():
        if key in _LEGACY_PUZZLE_DERIVED_KEYS:
            continue
        if key in _LEGACY_HEAD_KEYS:
            resolved["head"][_LEGACY_HEAD_KEYS[key]] = value
        else:
            resolved["backbone"][key] = value
    return Blueprint.model_validate(resolved), "legacy_nn_args"
