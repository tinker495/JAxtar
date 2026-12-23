# Q-Learning Training Command (`distance_train qfunction`)

The `distance_train qfunction` command trains a neural Q-function estimating action-value cost-to-go for Q\* and Q-Beam search.

## Usage

```bash
uv run distance_train qfunction [OPTIONS]
# or via the unified CLI:
uv run jaxtar distance-train qfunction [OPTIONS]
```

Fresh training with blueprint overrides:

```bash
uv run distance_train qfunction -p rubikscube -bp rubikscube/resmlp-4m \
  -bo backbone.hidden_dim=512 -bo head.kind=hlg -s 10000
```

Warm-starting from a local checkpoint (`float32` weights, fresh optimizer/LR):

```bash
uv run distance_train qfunction -p rubikscube --checkpoint runs/.../qfunction_final.pkl
```

## Options

Run `uv run distance_train qfunction --help` (or `uv run jaxtar distance-train qfunction --help`) for the authoritative list of CLI flags, types, and defaults.

Key conventions and contracts:

-   **Preset & overrides**: `-pre, --preset` (default: `qlearning`) loads defaults from `config/train_presets.py`; any explicit CLI flag overrides the preset.
-   **Target labels**: `--label` selects `td` (default, Q-learning bootstrap capped by diffusion trajectory distance), `diffusion`, or `warmup_td` (uses `--warmup-ratio` of steps on diffusion targets before switching to `td`).
-   **Subword shortening**: `--diffusion-subword-radius R` (default `0`, disabled) lowers trajectory distances before diffusion by replacing subwords of up to `--diffusion-subword-window` moves (default `10`) with the cheapest equivalent sequence the puzzle finds within radius `R`. Its table may hold at most 2^20 states (radius 6 on the 3x3x3 cube); a larger one fails before the first training step. It requires a left-invariant group puzzle (`Puzzle.is_left_invariant_group`) and does not support `--using-hindsight-target`.
-   **Multi-device data parallelism**: `-db, --dataset-batch-size` and `-tmb, --train-minibatch-size` are global batch sizes sharded evenly across active devices with `pmean` gradient averaging, keeping `--steps`, `-ui, --update-interval`, `-fui, --force-update-interval`, and `--learning-rate` invariant across device counts.
-   **Hindsight targets**: `-her, --using-hindsight-target` requires a random-goal (`*-random`) puzzle variant.
-   **Model specification**: `-bp, --blueprint` (with repeatable `-bo, --blueprint-override`) starts fresh `float32` training; `--checkpoint` warm-starts weights with a fresh optimizer/LR and is mutually exclusive with `-bp`/`-bo`. See [Model Blueprints](./blueprint.md) for schema and omitted-goal rules.
-   **Logging identifiers**: `--logger-project` overrides the logger project/experiment name (W&B project, Aim experiment) and local `runs/` directory prefix (default: `<puzzle>-dist-q-train`); `-rn, --run-name` sets the W&B/Aim run display name and appends to the local `runs/` folder prefix.

## Training-Time Evaluation & Logging

Training uses the same 4-stage evaluation engine as `jaxtar benchmark`:

-   **Eval set (Stage 0)**: Built in memory once at training startup via `benchmark_optimal` (when the puzzle has a registered exact benchmark with solutions) or fixed-seed `trajectory_upper_bound` fallback (`PuzzleTrajectory`, `k_eval = min(k_max, 50)`). No disk cache is written.
-   **Periodic accuracy (Stage 1)**: Computes `V(s) = min_{a in valid(s)} Q(s, a)` after masking invalid actions (infinite transition cost in `puzzle.get_neighbours`), logging `Eval/accuracy/*` (`mae`, `bias`, `overest_rate`, `overest_p95`, `spearman`, `r_squared`, `ccc`, `consistency_violation`, plus `q_action_regret` on `benchmark_optimal` eval sets) at step `0` and every `steps // accuracy_eval_count` steps.
-   **Search evaluation (Stages 2–3)**: Mid-training evaluations (`evaluation/step_<N>/`) run a light single-config search (`num_eval=20`, `cost_weight=0.6`, `expansion_margin=inf`, `batch_size=10000`, `use_early_stopping=False`). The final evaluation (`evaluation/final/`) runs the default sweep (`cost_weight=[0.6, 0.9, 0.3]`, `expansion_margin=[inf, 2.0, 1.0]`, `batch_size=[10000]`). Each evaluation writes a 5-file Eval Unit and logs `Eval/search/*`, `Eval/tables/summary`, and `Eval/plots/summary`. See [Benchmark Logging & Metrics](./benchmark_logging.md) for the complete schema.
