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

### Puzzle Options

-   `-p, --puzzle`: Puzzle to train on.
    -   Type: `Choice`
    -   Default: `rubikscube`
-   `-pargs, --puzzle-args`: JSON string of puzzle constructor arguments.
    -   Type: `String`

### Training Options

-   `-pre, --preset`: Training configuration preset.
    -   Type: `Choice`
    -   Default: `qlearning`
-   `-s, --steps`: Total number of training steps.
    -   Type: `Integer`
-   `-db, --dataset-batch-size`: Total number of states in the generated dataset.
    -   Type: `Integer`
-   `-dmb, --dataset-minibatch-size`: Mini-batch size used during dataset generation.
    -   Type: `Integer`
-   `-tmb, --train-minibatch-size`: Mini-batch size used per gradient step.
    -   Type: `Integer`
-   `-k, --key`: PRNG seed for training.
    -   Type: `Integer`
-   `-lt, --loss-threshold`: Loss threshold triggering target updates.
    -   Type: `Float`
-   `-ui, --update-interval`: Single-device-equivalent target update interval (divided by active device count).
    -   Type: `Integer`
-   `-fui, --force-update-interval`: Single-device-equivalent force-update interval (divided by active device count).
    -   Type: `Integer`
-   `-su, --use-soft-update`: Use Polyak soft updates for the target network.
    -   Type: `Flag`
-   `-ddn, --use-double-dqn`: Enable Double DQN target computation.
    -   Type: `Flag`
-   `-her, --using-hindsight-target`: Use Hindsight Experience Replay (HER) targets (requires a random-goal `*-random` puzzle variant).
    -   Type: `Flag`
-   `-ts, --using-triangular-sampling`: Use triangular sampling when generating states.
    -   Type: `Flag`
-   `--label`: Target generation mode: `td`, `diffusion` (uses warmup + total-training-length cosine LR decay by default), or `warmup_td`.
    -   Type: `Choice`
    -   Default: `td`
-   `--warmup-ratio`: Fraction of training steps using diffusion targets when `--label warmup_td`.
    -   Type: `Float`
    -   Default: `0.2`
-   `--sampling-non-backtracking-steps`: Number of previous states to avoid revisiting during dataset sampling.
    -   Type: `Integer`
-   `-tp, --temperature`: Boltzmann temperature for action selection.
    -   Type: `Float`
-   `-d, --debug`: Disable JIT compilation for debugging.
    -   Type: `Flag`
-   `-md, --multi-device`: Train across multiple JAX devices when available.
    -   Type: `Boolean`
-   `-osr, --opt-state-reset`: Reset optimizer state when the target network updates.
    -   Type: `Boolean`
-   `--optimizer`: Optimization algorithm to use.
    -   Type: `Choice`
    -   Default: `muon`
-   `-lr, --learning-rate`: Learning rate.
    -   Type: `Float`
-   `-wd, --weight-decay-size`: Weight decay size for regularization (default: `1e-3`).
    -   Type: `Float`
-   `--loss`: Training loss function (`mse`, `huber`, `logcosh`, `asymmetric_huber`, `asymmetric_logcosh`).
    -   Type: `Choice`
-   `--loss-args`: JSON object of additional keyword arguments for the selected loss.
    -   Type: `String`
-   `-ec, --eval-count`: Number of search + accuracy evaluations during training (default: `5`).
    -   Type: `Integer`
-   `--accuracy-eval-count`: Number of periodic JIT accuracy evaluations during training, starting at step `0` (default: `25`; `0` disables).
    -   Type: `Integer`
-   `--eval-search-metric`: Search algorithm used for training-time evaluation (`qstar`, `bi_qstar`, `qbeam`).
    -   Type: `Choice`
-   `-km, --k-max`: Override the puzzle's default `k_max`.
    -   Type: `Integer`
-   `--logger`: Logger backend (`aim`, `tensorboard`, `wandb`, `none`).
    -   Type: `Choice`

## Training-Time Evaluation & Logging

Training uses the same 4-stage evaluation engine as `jaxtar benchmark`:

-   **Eval set (Stage 0)**: Built in memory once at training startup via `benchmark_optimal` (when the puzzle has a registered exact benchmark with solutions) or fixed-seed `trajectory_upper_bound` fallback (`PuzzleTrajectory`, `k_eval = min(k_max, 50)`). No disk cache is written.
-   **Periodic accuracy (Stage 1)**: Computes `V(s) = min_{a in valid(s)} Q(s, a)` after masking invalid actions (infinite transition cost in `puzzle.get_neighbours`), logging `Eval/accuracy/*` (`mae`, `bias`, `overest_rate`, `overest_p95`, `spearman`, `consistency_violation`, plus `q_action_regret` on `benchmark_optimal` eval sets) at step `0` and every `steps // accuracy_eval_count` steps.
-   **Search evaluation (Stages 2–3)**: Mid-training evaluations (`evaluation/step_<N>/`) run a light single-config search (`num_eval=20`, `cost_weight=0.6`, `pop_ratio=inf`, `batch_size=10000`, `use_early_stopping=False`). The final evaluation (`evaluation/final/`) runs the default sweep (`cost_weight=[0.6, 0.9, 0.3]`, `pop_ratio=[inf, 0.3, 0.1]`, `batch_size=[10000]`). Each evaluation writes a 5-file Eval Unit and logs `Eval/search/*`, `Eval/tables/summary`, and `Eval/plots/summary`. See [Benchmark Logging & Metrics](./benchmark_logging.md) for the complete schema.

### Model Options

-   `-bp, --blueprint`: Blueprint preset name (e.g. `rubikscube/resmlp-4m`) or YAML path for fresh training. Defaults to the puzzle's registered `default_blueprint`.
    -   Type: `String`
-   `-bo, --blueprint-override`: Repeatable dotlist override applied to the blueprint, e.g. `-bo backbone.hidden_dim=512 -bo head.kind=hlg`.
    -   Type: `String` (repeatable)
-   `--checkpoint`: Local checkpoint path (`.pkl`) to warm-start `float32` weights and restore architecture from. Mutually exclusive with `-bp` and `-bo`.
    -   Type: `String`

See [Model Blueprints](./blueprint.md) for the blueprint schema, omitted-goal resolution, and checkpoint rules.
