"""Model blueprints: the validated, persisted description of a neural distance network.

A blueprint names an input encoder, a backbone and an output head. Presets live as YAML in
``neural_util/blueprints``; a preset may name another preset under ``base`` and override it.
Checkpoints store the resolved blueprint so they load without the preset that created them.
A component whose ``kind`` changes in an override or child preset is replaced, not merged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Sequence

from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from neural_util.encoders import EncoderSpec, InputKind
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
    Res_N: int = 4
    initial_dim: int = 5000
    hidden_N: int = 1
    hidden_dim: int = 1000
    norm_fn: str = "batch"
    activation: str = "swish"
    resblock_fn: str = "standard"
    use_swiglu: bool = False
    hidden_node_multiplier: int = 1
    tail_head_precision: int = 0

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


class ConvResSpec(BackboneBase):
    input_kind: ClassVar[InputKind] = "grid"
    quantizable: ClassVar[bool] = False
    kind: Literal["conv_res"] = "conv_res"
    channels: int = Field(64, gt=0)
    dense_dim: int = Field(512, gt=0)
    norm_fn: str = "batch"

    @field_validator("norm_fn")
    @classmethod
    def _registered(cls, value: str) -> str:
        if value not in NORM_FN_REGISTRY:
            raise ValueError(f"unknown norm_fn '{value}'; choose from {list(NORM_FN_REGISTRY)}")
        return value


BackboneSpec = Annotated[ResMLPSpec | ConvResSpec, Field(discriminator="kind")]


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


def _preset_tree(source: str) -> DictConfig:
    path = Path(source) if source.endswith((".yaml", ".yml")) else PRESET_DIR / f"{source}.yaml"
    if not path.is_file():
        presets = sorted(str(p.relative_to(PRESET_DIR))[:-5] for p in PRESET_DIR.rglob("*.yaml"))
        raise FileNotFoundError(f"blueprint '{source}' not found; presets: {presets}")
    tree = OmegaConf.load(path)
    if not isinstance(tree, DictConfig):
        raise ValueError(f"blueprint file {path} must contain a mapping")
    base = tree.pop("base", None)
    return tree if base is None else _merge(_preset_tree(base), tree)


def load_blueprint(source: str, overrides: Sequence[str] = ()) -> Blueprint:
    """Resolve a preset name or YAML path, then apply dotlist overrides such as ``head.kind=hlg``."""
    tree = _merge(_preset_tree(source), OmegaConf.from_dotlist(list(overrides)))
    return Blueprint.model_validate(OmegaConf.to_container(tree, resolve=True))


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


def blueprint_from_metadata(metadata: dict[str, Any], requested: Blueprint) -> Blueprint:
    """Return the checkpoint's own blueprint; pre-blueprint checkpoints overlay ``nn_args``."""
    saved = metadata.get("blueprint")
    if saved is not None:
        return Blueprint.model_validate(saved)
    resolved = requested.model_dump(mode="json")
    if isinstance(requested.backbone, ResMLPSpec):
        resolved["backbone"] = _PRE_BLUEPRINT_RESMLP.model_dump(mode="json")
    for key, value in (metadata.get("nn_args") or {}).items():
        if key in _LEGACY_HEAD_KEYS:
            resolved["head"][_LEGACY_HEAD_KEYS[key]] = value
        else:
            resolved["backbone"][key] = value
    return Blueprint.model_validate(resolved)
