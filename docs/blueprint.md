# Model blueprints

A blueprint describes a neural heuristic or Q-function as three parts:

-   `encoder`: how a puzzle state and its goal become the network input
    (`rubikscube_onehot`, `slidepuzzle_onehot`, `slidepuzzle_conv`,
    `lightsout_flat`, `lightsout_conv`, `pancake_onehot`, `sokoban_onehot`,
    `world_model_latent`). Encoders with a `goal` field include the goal in the input only when
    `goal: random`.
-   `backbone`: the network body (`resmlp`, `conv_res`) and its
    hyperparameters.
-   `head`: `scalar` regression or `hlg`, a histogram over distance bins trained with Gaussian
    targets.

Blueprints are validated by Pydantic in `neural_util/blueprint.py`. Unknown fields fail, and so
does an encoder whose input kind (`flat` or `grid`) does not match the backbone.
Building a network also fails when a `goal: fixed` encoder is paired with a puzzle that samples
goals (`Puzzle.fixed_target` is false), or when AQT quantization is requested for a backbone
that does not support it (`conv_res`). Whether the network is a heuristic or a Q-function is
decided by the command, not the blueprint. The Q-function output width comes from the puzzle's
action count.

`resmlp` uses `activation: swish` by default.

## Presets

Presets live in `neural_util/blueprints/<family>/<name>.yaml`:

```yaml
# neural_util/blueprints/rubikscube/resmlp.yaml
encoder:
  kind: rubikscube_onehot
  goal: fixed
backbone:
  kind: resmlp
head:
  kind: scalar
```

A preset can name another preset under `base` and override only what differs:

```yaml
# neural_util/blueprints/rubikscube/resmlp-4m.yaml
base: rubikscube/resmlp
backbone:
  initial_dim: 700
  hidden_dim: 640
```

When a child preset or a dotlist override changes a component's `kind`, that component is
replaced instead of merged, so `-bo head.kind=scalar` on an HLG preset drops the HLG fields.

Puzzle registry entries (`config/puzzle_registry.py`) name a preset, optional dotlist
`overrides` such as `encoder.goal=random`, and the default checkpoint path. `--model-type`
selects one of those entries.

## Training with a blueprint

```bash
uv run jaxtar distance-train heuristic -p rubikscube -bp rubikscube/resmlp-4m -bo backbone.hidden_dim=512
```

`-bp` accepts a preset name or a path to your own YAML file. `-bo` applies OmegaConf dotlist
overrides after loading. Both only shape fresh weights; resuming a checkpoint with
`--reset false` uses the blueprint stored in it.

## Checkpoints

A saved checkpoint stores the fully resolved blueprint in its metadata under `blueprint`.
Loading a checkpoint builds the network from that blueprint, so it loads correctly whatever
`--model-type` says. Checkpoints written before blueprints store only constructor overrides
under `nn_args`. These checkpoints are loaded by applying `nn_args` over the registry preset
for their `--model-type`, which reproduces the earlier construction. For `resmlp` the overrides
apply to the former constructor defaults (`relu`, `initial_dim: 5000`, `hidden_dim: 1000`)
rather than to the preset. Saving such a checkpoint again writes a full blueprint.

A checkpoint also stores the puzzle it was trained on under `puzzle`, taken from PuXle's
`Puzzle.export_metadata()`: the puzzle family, the action count and every setting needed to
interpret its states, actions and goals, such as `size` and `metric`. Loading the checkpoint into a puzzle whose metadata differs
fails. Goal-sampling variants (`RubiksCubeRandom`, `SlidePuzzleHard`) share their family's
metadata, so they can load each other's checkpoints. Checkpoints written before this field
existed are not checked.

## Inspecting a blueprint

```bash
uv run jaxtar blueprint -p rubikscube --param-path heuristic/neuralheuristic/model/params/rubikscube_3_4M_v2.pkl
```

The command prints where the blueprint came from, the parameter count, the network output for
one start state, and the resolved blueprint as YAML. Without `--param-path` it builds the preset
selected by `--model-type`, `-bp` and `-bo` with fresh weights. Use `--role qfunction` to build
the Q-function variant. The YAML output can be saved and passed back to `-bp`.
