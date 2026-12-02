# Benchmark Results & Logging

When running benchmarks or evaluations in `JAxtar`, the results are automatically logged to the file system. This document explains the structure of these logs, the file formats, and how to interpret the generated metrics.

## Output Directory Structure

By default, all run artifacts are stored in the `runs/` directory. You can override this using the `--output-dir` option.

### Single Run

A standard evaluation run produces a directory named with the pattern `<puzzle>_<algo>_<timestamp>` (e.g., `rubikscube_astar_2023-10-27_10-00-00`):

```text
runs/rubikscube_astar_2023-10-27_10-00-00/
├── config.json             # Full configuration and metrics of the run
├── results.csv             # Detailed per-sample results
├── console.log             # Capture of the terminal output
├── nodes_vs_path_cost.png  # Nodes generated (log) vs. path cost
├── path_cost_comparison.png # Path cost distribution (+ optimal cost gap when available)
├── search_efficiency.png   # 2-panel generated nodes and search time (log scale)
├── heuristic_accuracy.png  # Actual vs. estimated distance with MAE/RMSE/Bias/Overest/R²/CCC
└── error_by_distance.png   # 2-panel MAE and signed bias/overestimation rate by distance
```

### Parameter Sweep

If you provide multiple values for options like `--pop-ratio` or `--cost-weight`, `JAxtar` performs a parameter sweep and writes the same 5 consolidated plots at the sweep root (plus optional local `expansion_plots/` when `--max-expansion-plots N` with `N > 0` is supplied):

```text
runs/rubikscube_astar_sweep_<timestamp>/
├── nodes_vs_path_cost.png
├── path_cost_comparison.png
├── search_efficiency.png
├── heuristic_accuracy.png
├── error_by_distance.png
├── pr_Infinity_cw_0.8_bs_10000/ # Sub-run 1
│   ├── config.json
│   └── results.csv
└── pr_Infinity_cw_0.9_bs_10000/ # Sub-run 2
    ├── config.json
    └── results.csv
```

## Key Output Files

### `config.json`

Contains the exact parameters used for the run, including puzzle settings, model metadata,
search options, JAX backend/devices, and the revision plus dirty state of JAxtar, PuXle, and
Xtructure. A package installed without Git metadata records `N/A` for its revision.

### `results.csv`

This is the raw data file containing one row per evaluated puzzle sample. Key columns include:

-   `seed`: The seed or sample ID.
-   `solved`: Boolean indicating if a solution was found.
-   `search_time_s`: Time taken in seconds.
-   `nodes_generated`: Total number of nodes generated/explored.
-   `path_cost`: The cost of the found solution.
-   `path_action_count`: Number of actions in the solution.
-   `benchmark_optimal_path_cost`: (If available) The known optimal cost from the benchmark.
-   `matches_optimal_path`: (If available) Whether the found solution matches the optimal path/cost.

## Visualizations

`JAxtar` generates at most 5 core plots per evaluation run or parameter sweep under `Comparison/<name>`:

-   **`nodes_vs_path_cost`**: Pareto scatter plot of generated nodes (log scale) vs. solution path cost with per-configuration means and confidence ellipses.
-   **`path_cost_comparison`**: Path cost boxplots across configurations, with an integrated cost-gap panel and optimal-rate summary when benchmark optimal costs are available.
-   **`search_efficiency`**: 2-panel comparison of generated nodes (log scale) and search time in seconds (log scale).
-   **`heuristic_accuracy`**: Actual vs. estimated distance distribution annotated with `MAE`, `RMSE`, `Bias`, `Overest%`, `R²`, `CCC`, and source tier (`benchmark_optimal` or `search_harvested`).
-   **`error_by_distance`**: 2-panel distance-stratified diagnostic showing MAE with `near`/`mid`/`far` tertile boundaries on the left and signed bias (`pred - actual`) plus overestimation rate on the right.

Per-seed expansion traces (`expansion_plots/expansion_dist_seed_*.png` and `search_tree_semantic_seed_*.png`) are disabled by default (`--max-expansion-plots 0`). Pass `--max-expansion-plots N` (`N > 0`) to write up to `N` local PNG pairs for the representative first configuration without logging them to remote trackers.

## Comparing Runs

You can compare multiple completed runs using the `benchmark compare` command. This generates a report highlighting configuration differences and performance metrics.

```bash
# Compare two specific run directories
uv run benchmark compare runs/run_A runs/run_B

# Compare all sub-runs within a sweep directory
uv run benchmark compare runs/my_sweep_dir
```

## Metrics Glossary

-   **Success Rate**: The percentage of puzzles solved within the resource limits (node limit, batch size).
-   **Optimal Rate**: The percentage of solved puzzles where the found solution cost matches the known optimal cost (requires benchmark data).
-   **Avg Nodes Generated**: The average search effort required. Lower is better.
-   **Avg Time**: The average wall-clock time to solve.
-   **Cost Gap**: The average difference between the found path cost and the optimal path cost.
