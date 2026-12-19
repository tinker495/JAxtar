# Benchmark Results, Logging & Metrics

Both `jaxtar benchmark` and `jaxtar distance-train` share one evaluation engine and emit the same 5-file **Eval Unit** (`schema_version=3`) and 3-tier remote logger namespace (`Eval/`). Offline cross-run comparison (`jaxtar benchmark compare`) consumes `schema_version=3` Eval Units and writes a separate 3-file **Comparison Report**.

## Output Directory Structures

### Eval Unit (5 files — Single Run or Parameter Sweep)

Whether a run evaluates a single search configuration (`mode: "single"`) or a Cartesian parameter sweep (`mode: "sweep"`), `EvalReporter` writes a flat 5-file directory without per-configuration subdirectories or per-seed state dumps:

```text
runs/<run_name_or_timestamp>/           # or <train_run>/evaluation/step_<N>/ and evaluation/final/
├── config.json       # schema_version=3, mode, puzzle_key, sweep axes, accuracy summary & bins, runtime_provenance
├── summary.csv       # 1 row per search config (config_id, is_representative, aggregate metrics)
├── results.csv       # 1 row per (config_id, seed) with primitive scalar columns + space-separated path_actions
├── console.log       # Captured terminal output (wrapped via tee_console)
└── eval_summary.png  # Single diagnostic figure (2x2 with accuracy, or 1x2 search-only)
```

### Comparison Report (3 files — `jaxtar benchmark compare`)

`jaxtar benchmark compare <eval_unit_a> <eval_unit_b> [...] [--output-dir DIR]` loads two or more `schema_version=3` Eval Units non-recursively (rejecting legacy directories and `mode: "compare"` directories) and writes:

```text
runs/comparison_<timestamp>/
├── config.json       # schema_version=3, mode="compare", source_runs (run_id, run_dir, mode, puzzle_key, source_tier), runtime_provenance
├── summary.csv       # Concatenated summary rows prefixed with run_id + per-run accuracy scalars
└── eval_summary.png  # 2x2 comparison figure (shared puzzle_key) or 1x2 search-only figure (mismatched puzzle_keys)
```

## Key Output Files

### `config.json`

Serialized as strict RFC-8259 JSON (`allow_nan=False`; `NaN` becomes `null`, `±inf` becomes `"inf"`/`"-inf"`). Contains:

- `schema_version`: `3`.
- `mode`: `"single"`, `"sweep"`, or `"compare"`.
- `run_label`: Search algorithm identifier (e.g., `"qstar"`, `"astar_d"`).
- `puzzle_options` & `eval_options` & `model`: Puzzle setup, sweep axes (`expansion_margin`, `cost_weight`, `batch_size`, `max_node_size`, `num_eval`, `use_early_stopping`), and model metadata.
- `representative_config` & `configs`: Resolved representative configuration (`is_representative=True`, selecting the first `gpu_workload_eligible` config when a mixed sweep includes `< 1,024` entries) and full list of sweep configurations (each tagged with `workload_scope` and `gpu_workload_eligible`).
- `gpu_workload_validation`: Records `min_batch_size` (`1024`), `standard_batch_sizes` (`[1024, 4096, 16384]`), and partitions `eligible_config_ids` (`>= 1,024`), `below_gpu_floor_config_ids` (`129..1,023`, e.g. legacy `1,000`-batch paper runs), and `excluded_smoke_config_ids` (`<= 128`) (or `*_run_ids` in `mode="compare"`).
- `accuracy`: When Stage 1 runs (`NeuralDistanceBase` models), embeds `model_role`, `estimator_label`, `eval_set_meta` (including `puzzle_key`, `source_tier`, `num_states`, `num_paths`), `metrics`, and pre-binned distance-stratified `bins` (`distance`, `count`, `mae`, `std`, `bias`, `overest_rate`) so `benchmark compare` can render accuracy curves without persisting raw prediction arrays.
- `runtime_provenance`: JAX version, backend, devices, and Git revision + dirty flags for JAxtar, PuXle, and Xtructure (`N/A` when installed without Git metadata).

### `summary.csv`

One row per search configuration (`config_id = em_<em>_cw_<cw>_bs_<bs>`), with `is_representative=True` on the first configuration:

- Always present: `config_id`, `is_representative`, `expansion_margin`, `cost_weight`, `batch_size`, `workload_scope`, `gpu_workload_eligible`, `n_requested`, `n_attempted`, `n_solved`, `early_stopped`, `success_rate`, `nodes_median`, `nodes_mean`, `time_s_median`, `time_s_mean`, `path_cost`.
- Benchmark datasets with optimal metadata: `n_optimal`, `optimal_rate`, `cost_gap`.
- Comparison Reports prepend `run_id` and append `source_tier`, `accuracy_mae`, `accuracy_bias`, `accuracy_overest_rate`, `accuracy_overest_p95`, `accuracy_spearman`, `accuracy_r_squared`, `accuracy_ccc`, `accuracy_consistency_violation`, and `accuracy_q_action_regret`.

### `results.csv`

One row per `(config_id, seed)` using a strict primitive-column whitelist (no list/array blobs, no `path_states/`):

- `config_id`, `expansion_margin`, `cost_weight`, `batch_size`, `seed`, `solved`, `search_time_s`, `nodes_generated`, `path_cost` (`null`/empty when unsolved), `path_action_count`, `benchmark_optimal_path_cost`, `matches_optimal_path`, `cost_gap`, `is_optimal`, `benchmark_verification_error`, `path_actions` (space-separated integer action IDs).
- Optional sorted `xtr_*` columns when `--emit-workload-signature` is enabled, including `xtr_configured_batch_size`, `xtr_pq_batch_size`, `xtr_pq_capacity`, `xtr_ht_insert_batch_size`, `xtr_ht_capacity`, `xtr_ht_size_end`, `xtr_pq_active_pop_avg`, `xtr_pq_active_expand_avg`, `xtr_pq_active_insert_avg`, `xtr_ht_active_insert_avg`, `xtr_ht_active_lookup_avg`, `xtr_eval_batch_floor`, `xtr_gpu_workload_min_batch_size`, `xtr_workload_scope`, and `xtr_gpu_workload_eligible`.

## Diagnostic Figure (`eval_summary.png`)

Each Eval Unit writes one consolidated figure:

- **Single configuration (`1×2`, accuracy row)**:
  - Left: Predicted vs. Reference Distance (`y_true` vs. `y_pred` distance boxplots and `y = x` identity line).
  - Right: Distance-stratified Error on a single Y-axis (`MAE ± 1 SD`, `Signed Bias = pred - true`, and `y = 0` reference).
- **Parameter sweep with accuracy (`2×2`)**: The two accuracy panels on the top row, plus two search panels on the bottom row:
  - Bottom-left: Pareto Efficiency — median `nodes_generated` (log X-axis, clamped `>= 1`) vs. `cost_gap` (or `path_cost`) with IQR (`Q25–Q75`) error bars (`ax.errorbar`) per configuration.
  - Bottom-right: Search Sweep Summary — grouped bars across the primary varying sweep axis (`expansion_margin` → `cost_weight` → `batch_size` → `config_id`) showing `cost_gap` (or `path_cost` when optimal cost is absent) with solve-rate labels for `< 100%` configurations and hatched placeholders for `0%`-solved configurations.
- **Parameter sweep without accuracy (`1×2`, search-only row)**: Bottom two search panels only (used when evaluating non-neural baselines or when Stage 0 cannot build an eval set such as `TSP`).

In Comparison Reports (`mode: "compare"`), compatible runs (matching `puzzle_key` with embedded `accuracy.bins`) render a `2×2` figure (distance-binned `MAE` and `Signed Bias` curves on top; one representative configuration series per `run_id` in the Pareto and bar panels on bottom), while incompatible runs fall back to the `1×2` search-only comparison layout.

## Remote Logger Namespace (`Eval/`)

During training (`jaxtar distance-train`), `BaseLogger` (`tensorboard`, `aim`, `wandb`, `none`) emits metrics under one flat 3-tier namespace:

- **Scalars — `Eval/accuracy/*`**: `mae`, `bias`, `overest_rate`, `overest_p95`, `spearman`, `r_squared`, `ccc`, `consistency_violation` (plus `q_action_regret` for Q-functions). Logged on every periodic JIT accuracy step (`--accuracy-eval-count`, starting at step `0`) and reused on overlapping search evaluation steps without double-logging.
- **Scalars — `Eval/search/*`**: `success_rate`, `nodes_median`, `time_s_median`, `path_cost` (plus `optimal_rate` and `cost_gap` when benchmark optimal metadata is present) from the representative search configuration (`is_representative=True`).
- **Tables — `Eval/tables/summary`**: Full multi-configuration `summary.csv` table logged at each search evaluation step.
- **Figures — `Eval/plots/summary`**: The `eval_summary.png` figure logged at each search evaluation step.

`WandbLogger` coalesces all payloads emitted at the same training step into a single atomic `wandb.log(..., step=step)` call and normalizes mixed/infinite table columns (such as `expansion_margin`) for W&B Table compatibility.

## Metrics Glossary

All rates are stored in `[0.0, 1.0]` in JSON/CSV and remote loggers, and formatted as percentages in terminal tables.

### Stage 0 Reference Distance (`source_tier`)

The eval-set builder uses a strict 2-tier acyclic fallback with no disk cache:

- **`benchmark_optimal`**: Exact shortest-path distances and deduplicated states harvested directly from a benchmark dataset's optimal solutions (using `Benchmark.get_sample(..., include_path=False)` to avoid redundant replay).
- **`trajectory_upper_bound`**: Used when no exact benchmark solutions exist. Generates deterministic, fixed-seed reverse-scramble trajectories via PuXle's `PuzzleTrajectory` (`k_eval = min(k_max, 50)`, `include_solved_states=False`, `non_backtracking_steps=1`) and deduplicates states to their minimum observed distance upper bound.

### Stage 1 Model Accuracy (`Eval/accuracy/*`)

For heuristics, the distance estimate is `h(s)`. For Q-functions, the distance estimate is `V(s) = min_{a in valid(s)} Q(s, a)` where invalid actions (infinite transition cost in `puzzle.get_neighbours`) are masked out before taking `min`/`argmin`.

- **`mae`**: Mean absolute error `mean(|y_pred - y_true|)`.
- **`bias`**: Signed bias `mean(y_pred - y_true)` (positive = overestimation).
- **`overest_rate`**: Fraction of states with `y_pred - y_true > 1e-3`.
- **`overest_p95`**: 95th percentile of `max(y_pred - y_true, 0)`.
- **`spearman`**: Spearman rank correlation between `y_true` and `y_pred`.
- **`r_squared`**: Coefficient of determination `1 - sum((y_true - y_pred)^2) / sum((y_true - mean(y_true))^2)` measuring explained variance against reference distances.
- **`ccc`**: Lin's Concordance Correlation Coefficient measuring both correlation and agreement with the `y_pred = y_true` identity line.
- **`consistency_violation`**: Mean positive Bellman/triangle-inequality violation `mean(max(V(s) - (c(s, a) + V(s')), 0))` over canonical eval-set edges (including direct goal transitions `V(goal) = 0`).
- **`q_action_regret`** (Q-functions on `benchmark_optimal` only): Mean excess Q-value `mean(max(Q(s, a*) - min_{a in valid(s)} Q(s, a), 0))` on the known optimal forward action `a*` (zero whenever `a*` is tied for minimum Q-value). Omitted on `trajectory_upper_bound` because random-walk inverse steps are not guaranteed optimal forward actions.

### Stage 2 Search Performance (`Eval/search/*` & `summary.csv`)

- **`success_rate`**: `n_solved / n_attempted` (`[0.0, 1.0]`).
- **`optimal_rate`**: `n_optimal / n_attempted` (`[0.0, 1.0]`, using `n_attempted` as denominator to avoid survivor bias as solve rate rises). A solved sample counts as optimal when `benchmark_verification_error is None`, `matches_optimal_path is not False`, and either `matches_optimal_path is True` or `path_cost <= benchmark_optimal_path_cost + 1e-6`.
- **`nodes_median` / `nodes_mean`**: Median and mean `nodes_generated` over solved samples (`NaN` in `summary.csv` and omitted from remote scalars when `n_solved == 0`).
- **`time_s_median` / `time_s_mean`**: Median and mean `search_time_s` over solved samples (`NaN` when `n_solved == 0`).
- **`path_cost`**: Mean solution path cost over solved samples (`NaN` when `n_solved == 0`).
- **`cost_gap`**: Mean `path_cost - benchmark_optimal_path_cost` over solved samples with known optimal cost (`NaN` when `n_solved == 0`).
