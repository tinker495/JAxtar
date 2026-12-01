# Model Blueprints and Checkpoint Loading

A blueprint describes a neural heuristic or Q-function as three validated parts:

-   `encoder`: maps a `(solve_config, state)` pair to a network input row (`rubikscube_onehot`, `slidepuzzle_onehot`, `slidepuzzle_conv`, `lightsout_flat`, `lightsout_conv`, `pancake_onehot`, `sokoban_onehot`, `world_model_latent`). Goal-capable encoders (`rubikscube_onehot`, `slidepuzzle_onehot`, `lightsout_flat`, `pancake_onehot`) include the goal only when `goal: random`. Fixed encoders (`slidepuzzle_conv`, `lightsout_conv`, `sokoban_onehot`, `world_model_latent`) always encode both state and goal and expose no `goal` field.
-   `backbone`: the network body (`resmlp`, `conv_res`) and its hyperparameters.
-   `head`: `scalar` regression or `hlg` (histogram loss with Gaussian targets over distance bins).

Blueprints are validated by Pydantic in `neural_util/blueprint.py`. Unknown fields fail, and an encoder whose `input_kind` (`flat` or `grid`) does not match the backbone fails. Building or loading a model also rejects pairing a `goal: fixed` encoder (`is_fixed=True`) with a goal-sampling puzzle (`Puzzle.fixed_target=False`), or requesting AQT quantization on a non-quantizable backbone (`conv_res`). Whether a network acts as a heuristic or Q-function is determined by the command (`role`: `"heuristic"` or `"qfunction"`).

`resmlp` uses `activation: swish` by default.

## Presets and Omitted-Goal Resolution

Built-in presets live in `neural_util/blueprints/<family>/<name>.yaml`:

```yaml
# neural_util/blueprints/rubikscube/resmlp.yaml
encoder:
  kind: rubikscube_onehot
backbone:
  kind: resmlp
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

Fresh training builds `float32` weights from `-bp` (preset name or YAML path), falling back to the puzzle's `default_blueprint` in `config/puzzle_registry.py` when `-bp` is omitted:

```bash
uv run jaxtar distance-train heuristic -p rubikscube -bp rubikscube/resmlp-4m \
  -bo backbone.hidden_dim=512 -bo head.kind=hlg
```

Repeat `-bo <key=value>` once per override. To warm-start training from an existing local checkpoint in `float32` (with a fresh optimizer and LR schedule, leaving the source file unmodified), pass `--checkpoint`:

```bash
uv run jaxtar distance-train heuristic -p rubikscube --checkpoint runs/.../heuristic_final.safetensors
```

`--checkpoint` is mutually exclusive with `-bp` and `-bo`, accepts only local files (`.safetensors` or legacy `.pkl`), and never queries HuggingFace Hub.

## Inference (`--model`, `-nn`)

Search (`test`) and evaluation (`benchmark`) load checkpoints via `--model <alias|hf://...|path>`:

-   **Explicit `hf://` URI** (`hf://<owner>/<repo>[@<revision>]/<subpath>.safetensors`): downloads directly into `HF_HUB_CACHE` without maintainer registration.
-   **Local path** (tokens ending in `.safetensors` or `.pkl`, containing `/` or `\`, or starting with `.` or `~`): reads strictly from local disk without Hub calls.
-   **Registered alias** (e.g. `--model default`, `--model 4M`, `--model hlg`, `--model conv`): looks up the pinned 40-character `revision` in `config/checkpoint_manifest.json` and resolves from `HF_HUB_CACHE` without touching the current working directory.
-   On `test` commands, `-nn` (`--neural`) is shorthand for `--model default`; passing `--model` activates neural mode automatically.
-   On `benchmark`, neural mode is always active and omitting `--model` uses the benchmark's default alias (e.g. `conv` for `slide15-deepcubea` heuristic, `default` otherwise).

## Checkpoints, Sharing Conditions, and Legacy Fallback

Saved `.safetensors` checkpoints store `blueprint`, `puzzle` (from PuXle's `Puzzle.export_metadata()`), and `role` (`"heuristic"` or `"qfunction"`). Loading enforces:

1.  **Matching `PuzzleMetadata`**: family `name`, `action_size`, and state/goal `config` (ignoring any `fixed_target` key) must match the target puzzle.
2.  **Matching `role`**: heuristic checkpoints cannot load into Q-function commands and vice versa.
3.  **Goal compatibility**: goal-conditioned (`goal: random` or fixed two-input) checkpoints can load on both fixed-target and random-goal puzzles, whereas `goal: fixed` checkpoints fail on random-goal puzzles (`fixed_target=False`).

Remote `.safetensors` checkpoints must carry complete `role`, `blueprint`, and `puzzle` metadata in their header. Local pre-blueprint `.pkl` checkpoints are quarantined for backward compatibility (emitting a `DeprecationWarning`) and fall back to the puzzle's `default_blueprint` in `config/puzzle_registry.py` when `blueprint` is omitted.
