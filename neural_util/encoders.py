"""Puzzle encoders: map a (solve_config, state) pair to one network input row.

Each encoder is a blueprint component. ``input_kind`` must match the backbone's, and
``is_fixed`` tells bidirectional search whether the input omits the goal.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Annotated, Any, ClassVar, Literal

import chex
import jax
import jax.numpy as jnp
from pydantic import BaseModel, ConfigDict, Field

from neural_util.dtypes import DTYPE
from neural_util.preprocessing import (
    lightsout_pre_process,
    pancake_pre_process,
    rubikscube_cubie_one_hot,
    rubikscube_pre_process,
    rubikscube_random_pre_process,
    slidepuzzle_diff_pos,
    slidepuzzle_pre_process,
    slidepuzzle_zero_pos,
)

InputKind = Literal["flat", "grid"]
GoalMode = Literal["fixed", "random"]


class Encoder(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    input_kind: ClassVar[InputKind] = "flat"
    supports_goal: ClassVar[bool] = False
    supported_puzzles: ClassVar[tuple[str, ...]] = ()

    @property
    def is_fixed(self) -> bool:
        return False

    @abstractmethod
    def encode(self, puzzle: Any, solve_config: Any, current: Any) -> chex.Array:
        pass


class _GoalEncoder(Encoder):
    """Encoders whose input includes the goal only when ``goal`` is ``random``."""

    supports_goal: ClassVar[bool] = True
    goal: GoalMode = "fixed"

    @property
    def is_fixed(self) -> bool:
        return self.goal == "fixed"


def _rubikscube_classes(puzzle: Any) -> int:
    return 6 if puzzle.color_embedding else 6 * puzzle.size * puzzle.size


class RubiksCubeOneHotEncoder(_GoalEncoder):
    supported_puzzles: ClassVar[tuple[str, ...]] = ("RubiksCube",)
    kind: Literal["rubikscube_onehot"] = "rubikscube_onehot"
    unit: Literal["sticker", "cubie"] = Field("sticker", exclude_if=lambda unit: unit == "sticker")

    def encode(self, puzzle, solve_config, current) -> chex.Array:
        if self.unit == "cubie":
            if (
                not self.is_fixed
                or puzzle.size != 3
                or puzzle.metric != "QTM"
                or not puzzle.color_embedding
            ):
                raise ValueError(
                    "Cubie one-hot encoding requires a fixed-goal 3x3 QTM cube with color embedding"
                )
            return rubikscube_cubie_one_hot(current.faces_unpacked)

        def one_hot(faces: chex.Array) -> chex.Array:
            return jax.nn.one_hot(faces, num_classes=_rubikscube_classes(puzzle))

        current_faces = current.faces_unpacked.flatten()
        if self.is_fixed:
            return rubikscube_pre_process(one_hot, puzzle.metric, puzzle.size, current_faces)
        target_faces = solve_config.GoalSpec.faces_unpacked.flatten()
        return rubikscube_random_pre_process(
            one_hot, puzzle.metric, puzzle.size, current_faces, target_faces
        )


class SlidePuzzleOneHotEncoder(_GoalEncoder):
    supported_puzzles: ClassVar[tuple[str, ...]] = ("SlidePuzzle",)
    kind: Literal["slidepuzzle_onehot"] = "slidepuzzle_onehot"

    def encode(self, puzzle, solve_config, current) -> chex.Array:
        return slidepuzzle_pre_process(
            current.board_unpacked,
            solve_config.GoalSpec.board_unpacked,
            puzzle.size * puzzle.size,
            self.is_fixed,
        )


class SlidePuzzleConvEncoder(Encoder):
    input_kind: ClassVar[InputKind] = "grid"
    supported_puzzles: ClassVar[tuple[str, ...]] = ("SlidePuzzle",)
    kind: Literal["slidepuzzle_conv"] = "slidepuzzle_conv"

    def encode(self, puzzle, solve_config, current) -> chex.Array:
        size = puzzle.size
        x = jnp.tile(jnp.arange(size)[:, jnp.newaxis, jnp.newaxis], (1, size, 1))
        y = jnp.tile(jnp.arange(size)[jnp.newaxis, :, jnp.newaxis], (size, 1, 1))
        base_xy = jnp.stack([x, y], axis=2).reshape(-1, 2)
        target = solve_config.GoalSpec

        def to_2d(v: chex.Array) -> chex.Array:
            return v.reshape((size, size, v.shape[-1]))

        diff = to_2d(
            slidepuzzle_diff_pos(current.board_unpacked, target.board_unpacked, base_xy, size)
        )
        c_zero = to_2d(slidepuzzle_zero_pos(current.board_unpacked))
        t_zero = to_2d(slidepuzzle_zero_pos(target.board_unpacked))
        return jnp.concatenate([diff, c_zero, t_zero], axis=-1).astype(DTYPE)


class LightsOutFlatEncoder(_GoalEncoder):
    supported_puzzles: ClassVar[tuple[str, ...]] = ("LightsOut",)
    kind: Literal["lightsout_flat"] = "lightsout_flat"

    def encode(self, puzzle, solve_config, current) -> chex.Array:
        return lightsout_pre_process(
            current.board_unpacked, solve_config.GoalSpec.board_unpacked, self.is_fixed
        )


class LightsOutConvEncoder(Encoder):
    input_kind: ClassVar[InputKind] = "grid"
    supported_puzzles: ClassVar[tuple[str, ...]] = ("LightsOut",)
    kind: Literal["lightsout_conv"] = "lightsout_conv"

    def encode(self, puzzle, solve_config, current) -> chex.Array:
        current_map = current.board_unpacked.astype(DTYPE)
        target_map = solve_config.GoalSpec.board_unpacked.astype(DTYPE)
        diff = jnp.not_equal(current_map, target_map).astype(DTYPE)
        x = jnp.reshape(diff, (puzzle.size, puzzle.size, 1))
        return ((x - 0.5) * 2.0).astype(DTYPE)


class PancakeOneHotEncoder(_GoalEncoder):
    supported_puzzles: ClassVar[tuple[str, ...]] = ("PancakeSorting",)
    kind: Literal["pancake_onehot"] = "pancake_onehot"

    def encode(self, puzzle, solve_config, current) -> chex.Array:
        return pancake_pre_process(
            current.stack, solve_config.GoalSpec.stack, puzzle.size, self.is_fixed
        )


class SokobanOneHotEncoder(Encoder):
    supported_puzzles: ClassVar[tuple[str, ...]] = ("Sokoban",)
    kind: Literal["sokoban_onehot"] = "sokoban_onehot"

    def encode(self, puzzle, solve_config, current) -> chex.Array:
        stacked_board = jnp.concatenate(
            [current.board_unpacked, solve_config.GoalSpec.board_unpacked], axis=-1
        )
        flattened_board = jnp.reshape(jax.nn.one_hot(stacked_board, num_classes=4), (-1,))
        return ((flattened_board - 0.5) * 2.0).astype(DTYPE)


class WorldModelLatentEncoder(Encoder):
    supported_puzzles: ClassVar[tuple[str, ...]] = ("WorldModelPuzzle",)
    kind: Literal["world_model_latent"] = "world_model_latent"

    def encode(self, puzzle, solve_config, current) -> chex.Array:
        target_latent = solve_config.GoalSpec.latent_unpacked.astype(jnp.float32)
        current_latent = current.latent_unpacked.astype(jnp.float32)
        latent_stack = jnp.reshape(jnp.concatenate([current_latent, target_latent], axis=-1), (-1,))
        return ((latent_stack - 0.5) * 2.0).astype(DTYPE)


EncoderSpec = Annotated[
    RubiksCubeOneHotEncoder
    | SlidePuzzleOneHotEncoder
    | SlidePuzzleConvEncoder
    | LightsOutFlatEncoder
    | LightsOutConvEncoder
    | PancakeOneHotEncoder
    | SokobanOneHotEncoder
    | WorldModelLatentEncoder,
    Field(discriminator="kind"),
]

ENCODER_CLASSES_BY_KIND: dict[str, type[Encoder]] = {
    "rubikscube_onehot": RubiksCubeOneHotEncoder,
    "slidepuzzle_onehot": SlidePuzzleOneHotEncoder,
    "slidepuzzle_conv": SlidePuzzleConvEncoder,
    "lightsout_flat": LightsOutFlatEncoder,
    "lightsout_conv": LightsOutConvEncoder,
    "pancake_onehot": PancakeOneHotEncoder,
    "sokoban_onehot": SokobanOneHotEncoder,
    "world_model_latent": WorldModelLatentEncoder,
}
