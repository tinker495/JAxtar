# Benchmark Command

The `benchmark` command measures search algorithms against either a registered exact dataset or generated puzzle instances when no exact dataset exists.

## Usage

The basic syntax for the `benchmark` command is:

```bash
uv run benchmark <algorithm> [OPTIONS]
```

Example: Run A* benchmark on the default benchmark dataset.

```bash
uv run benchmark astar
```

Example: Run Q* benchmark on the `rubikscube-deepcubea` benchmark with a specific sample limit.

```bash
uv run benchmark qstar --benchmark rubikscube-deepcubea --sample-limit 100
```

Example: Generate Rubik's Cube samples when no exact dataset is available.

```bash
uv run benchmark qstar --puzzle rubikscube --num-eval 200
```

## Subcommands

The available subcommands correspond to the search algorithms:

-   `astar`: Benchmark A* Search.
-   `astar-d`: Benchmark A* Deferred Search.
-   `qstar`: Benchmark Q* Search.
-   `beam`: Benchmark Beam Search.
-   `qbeam`: Benchmark Q-Beam Search.

## Options

The `benchmark` command uses a set of options to select the benchmark dataset and configure the evaluation.

### Benchmark Target Options (`@benchmark_options`)

-   `--benchmark`: The exact benchmark dataset to evaluate.
    -   Type: `Choice`
    -   Default: the first registered benchmark when neither target option is supplied
-   `-p, --puzzle`: Generate samples from this puzzle instead of using an exact dataset.
    -   Type: `Choice`
-   `-pargs, --puzzle-args`: JSON string containing puzzle constructor arguments.
    -   Type: `String`
-   `--benchmark-args`: JSON string containing keyword arguments for the benchmark constructor.
    -   Type: `String`
-   `--sample-limit`: The maximum number of samples to evaluate from the benchmark dataset.
    -   Type: `Integer`
-   `--sample-ids`: A comma-separated list of specific sample IDs to evaluate. This overrides `--sample-limit`.
    -   Type: `String`

### Evaluation Options

These options control the benchmark run for either target type.

-   `-ne, --num-eval`: Number of puzzles to evaluate (often overridden by benchmark settings, but can be used to limit the run).
    -   Type: `Integer`
-   `-b, --batch-size`: Batch size for the search.
    -   Type: `Integer`
-   `-m, --max-node-size`: Maximum number of nodes to explore.
    -   Type: `String`
-   `-w, --cost-weight`: Weight for cost in search.
    -   Type: `Float`
-   `-pr, --pop_ratio`: Ratio(s) for popping nodes from the priority queue.
    -   Type: `String`
-   `-rn, --run-name`: Name of the evaluation run.
    -   Type: `String`
-   `--use-early-stopping`: Enable early stopping based on success rate.
    -   Type: `Boolean`
-   `--early-stop-patience`: Number of samples to check for early stopping.
    -   Type: `Integer`
-   `--early-stop-threshold`: Minimum success rate threshold.
    -   Type: `Float`
-   `--max-expansion-plots`: Maximum number of local per-seed expansion and semantic tree plots generated for the representative configuration (default: `0`, disabled).
    -   Type: `Integer`

### Model Options

Neural inference is always enabled on `benchmark`. Specify either a registered pretrained alias or a local checkpoint path:

-   `--model`: Registered pretrained model alias (e.g. `default`, `4M`, `hlg`, `conv`) or local checkpoint path (`.pkl`). When omitted, uses the benchmark's default alias (e.g. `conv` for `slide15-deepcubea` heuristic, `default` otherwise).
    -   Type: `String`
-   `-q, --use-quantize`: Enable AQT quantized neural inference (defaults to `int8`).
    -   Type: `Flag`
-   `--quant-type`: Specific AQT quantization configuration (`int8`, `int4`, `int4_w8a`, `int8_w_only`).
    -   Type: `Choice`
-   `--output-dir`: Directory to store run artifacts (defaults to `runs/<timestamp>`).
    -   Type: `Path`

## Results and Logging

For detailed information on where results are stored, file formats (`results.csv`, `config.json`), and how to generate comparison reports, please refer to the [**Benchmark Logging Documentation**](./benchmark_logging.md).
