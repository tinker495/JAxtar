# Benchmark Command

The `benchmark` command evaluates search algorithms against either a registered exact benchmark dataset or generated puzzle instances when no exact dataset exists. It runs the unified 4-stage JAxtar evaluation engine (Stage 0 eval-set preparation, Stage 1 neural accuracy evaluation, Stage 2 search sweep execution, Stage 3 reporting) and writes a self-contained 5-file Eval Unit (`schema_version=3`).

## Usage

```bash
uv run jaxtar benchmark <algorithm> [OPTIONS]
# or via the standalone entry point:
uv run benchmark <algorithm> [OPTIONS]
```

Run A\* on the default benchmark dataset (`rubikscube-deepcubea`):

```bash
uv run jaxtar benchmark astar
```

Run Q\* on `rubikscube-deepcubea` with a sweep over `--cost-weight` and `--expansion-margin`:

```bash
uv run jaxtar benchmark qstar --benchmark rubikscube-deepcubea --sample-limit 100 \
  --cost-weight 0.6,0.9,0.3 --expansion-margin inf,2.0,1.0 --batch-size 10K
```

Generate samples from a puzzle without an exact dataset:

```bash
uv run jaxtar benchmark qstar --puzzle rubikscube --num-eval 20
```

Compare two or more completed Eval Units offline:

```bash
uv run jaxtar benchmark compare runs/run_a runs/run_b --output-dir runs/compare_ab
```

## Subcommands

The Tyro-based `benchmark` CLI exposes all 10 catalog search algorithms plus `compare`:

- `astar`: Heuristic A\* search.
- `astar-d`: Heuristic A\* Deferred search.
- `bi-astar`: Heuristic Bidirectional A\* search.
- `bi-astar-d`: Heuristic Bidirectional A\* Deferred search.
- `beam`: Heuristic Beam search.
- `qbeam`: Q-function Beam search.
- `qstar`: Q-function Q\* search.
- `bi-qstar`: Q-function Bidirectional Q\* search.
- `id-astar`: Heuristic Iterative Deepening A\* (ID-A\*) search.
- `id-qstar`: Q-function Iterative Deepening Q\* (ID-Q\*) search.
- `compare`: Compare two or more `schema_version=3` Eval Unit directories and emit a 3-file Comparison Report.

## Options

### Benchmark Target Options

- `--benchmark` (`str`): Exact benchmark dataset to evaluate. Defaults to `rubikscube-deepcubea` unless `--puzzle` is set.
- `-p, --puzzle` (`Choice`): Generate samples from this puzzle instead of using an exact dataset.
- `-pargs, --puzzle-args` (`str`): JSON string containing puzzle constructor arguments.
- `--benchmark-args` (`str`): JSON string containing keyword arguments for the benchmark constructor.
- `--sample-limit` (`int`): Maximum number of samples to evaluate from the benchmark dataset.
- `--sample-ids` (`str`): Comma-separated list of specific sample IDs to evaluate (overrides `--sample-limit`).

### Evaluation & Sweep Options

Comma-separated sweep syntax is supported on `--batch-size`, `--cost-weight`, and `--expansion-margin`, producing the Cartesian product of search configurations inside a single Eval Unit. Algorithms that do not consume `expansion_margin` (`id-astar`, `id-qstar`) automatically collapse any `--expansion-margin` list to `[inf]` with a warning.

- `-ne, --num-eval` (`int`): Number of puzzles to evaluate (default: `200` for generated puzzles, or all dataset samples when `--benchmark` is used).
- `-b, --batch-size` (`str`): Batch size(s) for search. Accepts human integers (`10K`, `10000`) and comma-separated sweep lists (`10K,20K`). Every batch size must be `<= max_node_size`.
- `-m, --max-node-size` (`int`): Maximum number of nodes to search.
- `-w, --cost-weight` (`str`): Cost weight(s) for search. Accepts a single float (`0.6`) or comma-separated sweep list (`0.6,0.9,0.3`).
- `-em, --expansion-margin` (`str`): Additive expansion margin(s) above the best candidate score in cost units. Accepts a single float, `inf`, or comma-separated sweep list (`inf,2.0,1.0`).
- `--bound-step` (`float`): ID-A\*/ID-Q\* threshold grid size (`0` uses the exact `next_bound` ladder).
- `--max-path-len` (`int`): ID-A\*/ID-Q\* action-history length and maximum search depth.
- `-rn, --run-name` (`str`): Name of the evaluation run.
- `--use-early-stopping` (`bool`): Enable early stopping based on success rate threshold (default: `False`).
- `--early-stop-patience` (`int`): Number of samples evaluated before checking early stopping.
- `--early-stop-threshold` (`float`): Minimum success rate threshold (`0.0` to `1.0`) for early stopping.
- `--eval-preset` (`str`): Name of an evaluation preset.
- `--show-compile-time` (`bool`): Print JIT compilation time.
- `--emit-workload-signature` (`bool`): Emit opt-in `xtr_*` workload signature columns into `results.csv`.

### Model & Output Options

Neural inference is enabled by default on `benchmark`. Specify a registered pretrained alias or a local checkpoint path:

- `--model` (`str`): Registered pretrained model alias (e.g. `default`, `4M`, `hlg`, `conv`), `hf://` URI, or local checkpoint path (`.safetensors`/`.pkl`). When omitted, uses the benchmark's default alias (e.g. `conv` for `slide15-deepcubea` heuristic, `default` otherwise).
- `-q, --use-quantize` (`flag`): Enable AQT quantized neural inference (defaults to `int8`).
- `--quant-type` (`Choice`): AQT quantization configuration (`int8`, `int4`, `int4_w8a`, `int8_w_only`).
- `--output-dir` (`Path`): Directory for the 5-file Eval Unit (defaults to `runs/<puzzle>_<algo>_<timestamp>`).

## Results and Logging

For the 5-file Eval Unit schema, 3-file Comparison Report format, 3-tier remote logging namespace, and metrics definitions, see [**Benchmark Logging & Metrics**](./benchmark_logging.md).
