# A\* Deferred Command (`astar_d`)

The `astar_d` command solves a puzzle using the A\* Deferred search algorithm. By default (`look_ahead_pruning=True`), it prunes duplicate and already-visited neighbours before queueing compact `(parent, action)` edges and defers hash-table insertion until pop. It maintains the optimality guarantees of A\* under consistent heuristics.

## Search Correctness Notes

- Look-ahead pruning is enabled by default (`look_ahead_pruning=True`), pruning reverse/visited edges before priority-queue insertion so `min_expand_states` sizes one step to refill ~1 `BGPQ` insert block (`action_size - int(is_reversible)`).
- Deferred pop selection is computed from the merged final key batch, so `expansion_margin` and `min_expand_states` apply to the actual post-merge frontier.
- Candidate insertion into the priority queue uses a shared action-major batch helper so deferred variants follow identical insertion semantics.
- Path reconstruction failures raise a structured diagnostic message (`PATH_RECONSTRUCTION_DIAGNOSTIC`) with loop/cost-drop details.

## Usage

The basic syntax for the `astar_d` command is:

```bash
uv run astar_d [OPTIONS]
```

Example:

```bash
uv run astar_d -p rubikscube -nn
```

## Options

The `astar_d` command uses the same option groups as the standard `astar` command.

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
    -   Default: `2e6`
-   `-b, --batch_size`: The number of nodes to process in a single batch.
    -   Type: `Integer`
    -   Default: `10000`
-   `-w, --cost_weight`: The weight `w` for the path cost.
    -   Type: `Float`
    -   Default: `0.9`
-   `-em, --expansion-margin`: Additive score margin above the best candidate in a batch (cost units; `0` adds zero score slack while still respecting `min_expand_states`, `inf` disables filtering).
    -   Type: `Float`
    -   Default: `inf`
-   `-vm, --vmap_size`: The number of different initial states to solve in parallel.
    -   Type: `Integer`
    -   Default: `1`
-   `--debug`: Disables JIT compilation.
    -   Type: `Flag`
-   `--profile`: Enables profiler.
    -   Type: `Flag`
-   `--show_compile_time`: Prints compilation time.
    -   Type: `Flag`

### Heuristic Options

-   `-nn, --neural`: Use the default neural network heuristic (shorthand for `--model default`).
    -   Type: `Flag`
-   `--model`: Registered pretrained model alias or local checkpoint path (`.pkl`). Activates neural mode automatically.
    -   Type: `String`
-   `-q, --use-quantize`: Enable AQT quantized neural inference (requires `-nn` or `--model`).
    -   Type: `Flag`
-   `--quant-type`: Quantization configuration (`int8`, `int4`, `int4_w8a`, `int8_w_only`).
    -   Type: `Choice`

### Visualization Options (`@visualize_options`)

-   `-vt, --visualize_terminal`: Renders the solution path in the terminal.
    -   Type: `Flag`
-   `-vi, --visualize_imgs`: Generates images and GIF for the solution.
    -   Type: `Flag`
-   `-mt, --max_animation_time`: Max duration for GIF.
    -   Type: `Integer`
