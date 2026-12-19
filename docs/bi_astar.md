# Bidirectional A\* Command (`bi_astar`)

The `bi_astar` command solves a puzzle using the Bidirectional A\* search algorithm. This algorithm runs two simultaneous A\* searches: one forward from the initial state and one backward from the goal state. It stops when the two searches meet, often significantly reducing the number of nodes explored compared to standard A\*.

## Usage

The basic syntax for the `bi_astar` command is:

```bash
uv run bi_astar [OPTIONS]
```

Example:

```bash
uv run bi_astar -p rubikscube -nn
```

## Options

The `bi_astar` command uses similar option groups to the standard `astar` command.

### Puzzle Options (`@puzzle_options`)

These options define the puzzle environment to be solved.

-   `-p, --puzzle`: Specifies the puzzle to solve.
    -   Type: `Choice`
    -   Default: `n-puzzle`
-   `-pargs, --puzzle_args`: JSON string for additional puzzle-specific arguments.
    -   Type: `String`
-   `-h, --hard`: If available, use a "hard" version of the puzzle.
    -   Type: `Flag`
-   `-s, --seeds`: A comma-separated list of seeds for generating initial puzzle states.
    -   Type: `String`
    -   Default: `"0"`

### Search Options (`@search_options`)

These options control the behavior of the search algorithm.

-   `-m, --max_node_size`: The maximum number of nodes to explore.
    -   Type: `String`
-   `-b, --batch_size`: The number of nodes to process in a single batch. Suffixes are decimal (`1K = 1,000`, `10K = 10,000`); use exact integers (`1024`) or power syntax (`2^10`) for binary sizes. GPU container workload validation starts at `1,024`.
    -   Type: `Integer`
-   `-w, --cost_weight`: The weight `w` for the path cost.
    -   Type: `Float`
-   `-em, --expansion-margin`: Additive score margin above the best candidate in a batch (cost units; `0` adds zero score slack while still respecting `min_expand_states`, `inf` disables filtering).
    -   Type: `Float`
-   `-vm, --vmap_size`: The number of different initial states to solve in parallel.
    -   Type: `Integer`
-   `--debug`: Disables JIT compilation.
    -   Type: `Flag`
-   `--profile`: Enables profiler.
    -   Type: `Flag`
-   `--show_compile_time`: Prints compilation time.
    -   Type: `Flag`
-   `--search-preset`: Apply shared puzzle-specific search presets (`default`, `small_batch` [`1,024`], `large_batch` [`262,144`], `deepcubea` [paper setting], `cayleypy` [`2^18, cw=0.9`], or `smoke` [`128`, non-GPU functional check]).
    -   Type: `String`

### Heuristic Options

-   `-nn, --neural`: Use the default neural network heuristic (shorthand for `--model default`).
    -   Type: `Flag`
-   `--model`: Registered pretrained model alias or local checkpoint path (`.pkl`). Activates neural mode automatically.
    -   Type: `String`
-   `-q, --use-quantize`: Enable quantized neural inference (requires `-nn` or `--model`).
    -   Type: `Flag`
-   `--quant-type`: Quantization preset (`int8`, `int4`, `int4_w8a`, `int8_w_only`).
    -   Type: `Choice`

### Visualization Options (`@visualize_options`)

-   `-vt, --visualize_terminal`: Renders the solution path in the terminal.
    -   Type: `Flag`
-   `-vi, --visualize_imgs`: Generates images and GIF for the solution.
    -   Type: `Flag`
-   `-mt, --max_animation_time`: Max duration for GIF.
    -   Type: `Integer`

## Related Commands

```bash
uv run benchmark bi-astar --puzzle rubikscube [OPTIONS]
uv run benchmark bi-astar --benchmark rubikscube-deepcubea [OPTIONS]
```

Training-time evaluation can also use this algorithm via:

```bash
uv run distance_train heuristic --eval-search-metric bi_astar
```

## Low-memory functional smoke check (non-GPU workload)

To verify end-to-end execution on a tightly memory-constrained machine without OOM, run a small functional smoke check. Configurations with `batch_size < 1,024` are tagged `gpu_workload_eligible=False` and excluded from GPU container workload validation:

```bash
uv run benchmark bi-astar \
  --benchmark rubikscube-deepcubea \
  --num-eval 1 \
  --batch-size 16 \
  --max-node-size 4096 \
  --model heuristic/neuralheuristic/model/params/rubikscube_3_v2.pkl
```

For low-memory **GPU container workload validation**, keep `--batch-size` at or above `1024` (standard sweep: `1024,4096,16384`) and lower `--max-node-size` (and optionally enable `-q`) instead:

```bash
uv run benchmark bi-astar \
  --benchmark rubikscube-deepcubea \
  --sample-limit 5 \
  --batch-size 1024 \
  --max-node-size 65536
```
