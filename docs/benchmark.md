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

Run the standard GPU container workload validation sweep (`1,024`, `4,096`, `16,384`):

```bash
uv run jaxtar benchmark astar --benchmark rubikscube-deepcubea --sample-limit 20 \
  --batch-size 1024,4096,16384 --emit-workload-signature
# equivalent using power notation or the shared eval preset:
uv run jaxtar benchmark astar --benchmark rubikscube-deepcubea --sample-limit 20 \
  --eval-preset gpu_sweep --emit-workload-signature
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
- `-b, --batch-size` (`str`): Batch size(s) for search. Suffixes are **decimal** (`1K = 1,000`, `10K = 10,000`, `20M = 20,000,000`); write exact integers (`1024,4096,16384`) or powers (`2^10,2^12,2^14`) for power-of-two sizes. Every batch size must be `<= max_node_size`.
- `-m, --max-node-size` (`int`): Maximum number of nodes to search (storage capacity upper bound, separate from per-step batch size).
- `-w, --cost-weight` (`str`): Cost weight(s) for search. Accepts a single float (`0.6`) or comma-separated sweep list (`0.6,0.9,0.3`).
- `-em, --expansion-margin` (`str`): Additive expansion margin(s) above the best candidate score in cost units. Accepts a single float, `inf`, or comma-separated sweep list (`inf,2.0,1.0`).
- `--bound-step` (`float`): ID-A\*/ID-Q\* threshold grid size (`0` uses the exact `next_bound` ladder).
- `--max-path-len` (`int`): ID-A\*/ID-Q\* action-history length and maximum search depth.
- `-rn, --run-name` (`str`): Name of the evaluation run.
- `--use-early-stopping` (`bool`): Enable early stopping based on success rate threshold (default: `False`).
- `--early-stop-patience` (`int`): Number of samples evaluated before checking early stopping.
- `--early-stop-threshold` (`float`): Minimum success rate threshold (`0.0` to `1.0`) for early stopping.
- `--eval-preset` (`str`): Named evaluation preset derived from the puzzle's shared `search_defaults` and paper overrides:
  - GPU workload presets (`>= 1,024`): `default` (puzzle default, `>= 1,024`), `small_batch` (`1,024`), `gpu_sweep` (`1,024, 4,096, 16,384`), `large_batch` (`262,144` with `max_node_size=2e8`).
  - Published paper presets: `deepcubea` (LightsOut `1,000` with `cost_weight=0.2`; Rubik's Cube / Slide Puzzle `10,000` with `cost_weight=0.6`), `cayleypy` (`2^18 = 262,144` with `cost_weight=0.9`, `max_node_size=20M`).
  - Functional smoke preset: `smoke` (`128`, non-GPU functional check).
- `--show-compile-time` (`bool`): Print JIT compilation time.
- `--emit-workload-signature` (`bool`): Emit opt-in `xtr_*` workload signature columns into `results.csv` (separating configured batch size, container input batch size, storage capacity, active masked item counts, neural eval floor, and GPU workload eligibility).

### Model & Output Options

Neural inference is enabled by default on `benchmark`. Specify a registered pretrained alias or a local checkpoint path:

- `--model` (`str`): Registered pretrained model alias (e.g. `default`, `4M`, `hlg`, `conv`) or local checkpoint path (`.pkl`). When omitted, uses the benchmark's default alias (e.g. `conv` for `slide15-deepcubea` heuristic, `default` otherwise).
- `-q, --use-quantize` (`flag`): Enable AQT quantized neural inference (defaults to `int8`).
- `--quant-type` (`Choice`): AQT quantization configuration (`int8`, `int4`, `int4_w8a`, `int8_w_only`).
- `--output-dir` (`Path`): Directory for the 5-file Eval Unit (defaults to `runs/<puzzle>_<algo>_<timestamp>`).

## GPU Workload Validation & Batch Units

- **Decimal vs. power-of-two units:** `K`/`M`/`B`/`T` parse as decimal SI units (`1K = 1,000`, `10K = 10,000`). Do not write `1K` when targeting `1,024`; pass `1024` or `2^10` instead.
- **Standard GPU scale (`>= 1,024`):** GPU container workload validation across `HashTable`, `BGPQ`, and `Stack` starts at `1,024` items per batched operation, with `1,024`, `4,096`, and `16,384` as the standard comparison sweep. Both search and benchmark commands inherit the same puzzle defaults (`PuzzleBundle.search_defaults`), guaranteeing defaults `>= 1,024`.
- **Legacy paper settings and small smokes (`workload_scope`):** Explicit paper settings such as `--eval-preset deepcubea` (LightsOut `1,000 / cw=0.2`, Rubik's Cube & Slide Puzzle `10,000 / cw=0.6`), `--eval-preset cayleypy` (`2^18 / cw=0.9 / 20M`), or `--batch-size 1000` / `1K` (GPUAStar-CUDA `1,000`-batch comparison) remain supported. Configurations below `1,024` are separated by `workload_scope` into `below_gpu_floor` (`129..1,023`, e.g., legacy `1,000`-batch paper runs) and `smoke` (`<= 128`, e.g., `--eval-preset smoke` or `--batch-size 16`). Both are tagged `gpu_workload_eligible=False`, excluded from `gpu_workload_validation.eligible_config_ids` in `config.json`, and never selected as the representative config of a mixed sweep.
- **Four distinct sizes:** Configured search `batch_size` sets the `BGPQ` block width and `Stack` pop width; eager `HashTable.parallel_insert` receives `action_size * batch_size` inputs while deferred `HashTable.parallel_insert_resolved` receives `batch_size` inputs; storage capacity is bounded by `max_node_size` (`hashtable.capacity`, `priority_queue.max_size`); and neural evaluation padding (`MIN_EVAL_BATCH_SIZE = 128` in `variable_batch_switcher_builder`), single-item start insertion (`insert_start`), and masked partial `Stack` writes in ID search remain independent mechanisms.

## Results and Logging

For the 5-file Eval Unit schema, 3-file Comparison Report format, 3-tier remote logging namespace, and metrics definitions, see [**Benchmark Logging & Metrics**](./benchmark_logging.md).
