# Model Blueprints and Checkpoint Loading

A blueprint describes a neural heuristic or Q-function as three validated parts:

-   `encoder`: maps a `(solve_config, state)` pair to a network input row (`rubikscube_onehot`, `rubikscube_tokens`, `slidepuzzle_onehot`, `slidepuzzle_conv`, `lightsout_flat`, `lightsout_conv`, `pancake_onehot`, `sokoban_onehot`, `world_model_latent`). Goal-capable encoders (`rubikscube_onehot`, `rubikscube_tokens`, `slidepuzzle_onehot`, `lightsout_flat`, `pancake_onehot`) include the goal only when `goal: random`. Fixed encoders (`slidepuzzle_conv`, `lightsout_conv`, `sokoban_onehot`, `world_model_latent`) always encode both state and goal and expose no `goal` field.
-   `backbone`: the network body (`resmlp`, `token_gmlp`, `conv_res`) and its hyperparameters.
-   `head`: `scalar` regression or `hlg` (histogram loss with Gaussian targets over distance bins).

Blueprints are validated by Pydantic in `neural_util/blueprint.py`. Unknown fields fail, and an encoder whose `input_kind` (`flat`, `tokens`, or `grid`) does not match the backbone fails. Building or loading a model also rejects pairing a `goal: fixed` encoder (`is_fixed=True`) with a goal-sampling puzzle (`Puzzle.fixed_target=False`), or requesting AQT quantization on a non-quantizable backbone (`conv_res`). Whether a network acts as a heuristic or Q-function is determined by the command (`role`: `"heuristic"` or `"qfunction"`).

`resmlp` uses `activation: swish` by default.

## Presets and Omitted-Goal Resolution

Built-in presets live in `neural_util/blueprints/<family>/<name>.yaml`:

```yaml
# neural_util/blueprints/rubikscube/token-gmlp.yaml
encoder:
  kind: rubikscube_tokens
backbone:
  kind: token_gmlp
head:
  kind: scalar
```

Goal-capable base presets omit `encoder.goal`. When resolving a blueprint for a puzzle, `resolve_blueprint_for_puzzle` inspects the raw YAML tree before Pydantic validation: if `encoder.goal` is omitted on a goal-capable encoder, it sets `"fixed"` when `puzzle.fixed_target` is `True` and `"random"` when `puzzle.fixed_target` is `False`. Explicit `encoder.goal` values in YAML or `-bo encoder.goal=...` overrides take precedence, and encoders without a `goal` field are untouched.

A preset can inherit from another preset under `base` and override specific fields:

```yaml
# neural_util/blueprints/rubikscube/resmlp-4m.yaml
base: rubikscube/resmlp
backbone:
  initial_dim: 700
  hidden_dim: 640
```

When a child preset or dotlist override changes a component's `kind`, that component is replaced instead of merged, so `-bo head.kind=scalar` on an HLG preset drops the HLG fields.

## Training (`-bp`, `-bo`, `--checkpoint`)

Fresh training builds `float32` weights from `-bp` (preset name or YAML path), falling back to the puzzle's `default_blueprint` in `config/puzzle_registry.py` when `-bp` is omitted. For a fixed-goal 3×3 Rubik's Cube, `token-gmlp` has about 12.8M parameters (`d_e: 16`, `dim: 1000`, `ff_dim: 1000`), and `token-gmlp-4m` has about 5.4M parameters (`d_e: 16`, `dim: 640`, `ff_dim: 640`).

```bash
uv run jaxtar distance-train heuristic -p rubikscube -bp rubikscube/token-gmlp -bo backbone.num_blocks=6
```

Repeat `-bo <key=value>` once per override. To warm-start training from an existing local checkpoint in `float32` (with a fresh optimizer and LR schedule, leaving the source file unmodified), pass `--checkpoint`:

```bash
uv run jaxtar distance-train heuristic -p rubikscube --checkpoint runs/.../heuristic_final.pkl
```

`--checkpoint` is mutually exclusive with `-bp` and `-bo`, and never queries HuggingFace Hub.

## Inference (`--model`, `-nn`)

Search (`test`) and evaluation (`benchmark`) load checkpoints via `--model <alias|path>`:

-   **Registered alias** (e.g. `--model default`, `--model 4M`, `--model hlg`, `--model conv`): looks up the pretrained catalog in `config/puzzle_registry.py`, checks local cache, and downloads from `Tinker/JAxtar_models` on HuggingFace Hub if uncached.
-   **Local path** (tokens ending in `.pkl`, containing `/` or `\`, or starting with `.` or `~`): reads strictly from local disk without Hub calls.
-   On `test` commands, `-nn` (`--neural`) is shorthand for `--model default`; passing `--model` activates neural mode automatically.
-   On `benchmark`, neural mode is always active and omitting `--model` uses the benchmark's default alias (e.g. `conv` for `slide15-deepcubea` heuristic, `default` otherwise).

## Checkpoints, Sharing Conditions, and Legacy Fallback

Saved checkpoints store `blueprint`, `puzzle` (from PuXle's `Puzzle.export_metadata()`), and `role` (`"heuristic"` or `"qfunction"`). Loading enforces:

1.  **Matching `PuzzleMetadata`**: family `name`, `action_size`, and state/goal `config` (ignoring any `fixed_target` key) must match the target puzzle.
2.  **Matching `role`**: heuristic checkpoints cannot load into Q-function commands and vice versa.
3.  **Goal compatibility**: goal-conditioned (`goal: random` or fixed two-input) checkpoints can load on both fixed-target and random-goal puzzles, whereas `goal: fixed` checkpoints fail on random-goal puzzles (`fixed_target=False`).

Pre-blueprint checkpoints that omit `blueprint` and store `nn_args` are reconstructed via catalog-backed fallback (`PretrainedCheckpoint.legacy_blueprint` / `legacy_overrides` for aliases, or the puzzle's `default_blueprint` for local `.pkl` files) and emit a one-line notice to `stderr`. Custom local legacy architectures without a matching default fail fast and require loading via a registered alias or re-exporting with blueprint metadata.
