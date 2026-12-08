# A\* Command

The `astar` command solves a puzzle using the A\* search algorithm. A\* is a classic graph traversal and path-finding algorithm, which is often used in many fields of computer science due to its completeness, optimality, and optimal efficiency. This implementation is fully JIT-compiled with JAX for high performance on accelerators.

## Usage

The basic syntax for the `astar` command is:

```bash
uv run astar [OPTIONS]
```

A common use case is to solve a specific puzzle with a neural network heuristic:

```bash
uv run astar -p rubikscube -nn
```

## Options

The `astar` command uses a combination of option groups to configure the puzzle, search algorithm, heuristic, and visualization.

### Puzzle Options (`@puzzle_options`)

These options define the puzzle environment to be solved.

-   `-p, --puzzle`: Specifies the puzzle to solve.
    -   Type: `Choice`
    -   Default: `n-puzzle`
    -   Choices: `n-puzzle`, `rubikscube`, `slidepuzzle`, etc. (depends on configuration).
-   `-pargs, --puzzle_args`: JSON string for additional puzzle-specific arguments.
    -   Type: `String`
    -   Example: `uv run astar -pargs '{"size": 4}'`
-   `-h, --hard`: If available, use a "hard" version of the puzzle.
    -   Type: `Flag`
-   `-s, --seeds`: A comma-separated list of seeds for generating initial puzzle states. Using multiple seeds will run the solver multiple times.
    -   Type: `String`
    -   Default: `"0"`

### Search Options (`@search_options`)

These options control the behavior of the A\* search algorithm itself.

-   `-m, --max_node_size`: The maximum number of nodes to explore. Supports scientific notation.
    -   Type: `String`
-   `-b, --batch_size`: The number of nodes to process in a single batch on the GPU.
    -   Type: `Integer`
-   `-w, --cost_weight`: The weight `w` for the path cost in `f(n) = w * g(n) + h(n)`. A value of `1.0` is standard A\*, while a lower value (< 1.0) prioritizes nodes closer to the goal (greedy search), and a higher value (> 1.0) prioritizes exploring cheaper paths.
    -   Type: `Float`
-   `-em, --expansion-margin`: Additive score margin above the best candidate in a batch (cost units; `0` adds zero score slack while still respecting `min_expand_states`, `inf` disables filtering).
    -   Type: `Float`
-   `-vm, --vmap_size`: The number of different initial states to solve in parallel using `jax.vmap`.
    -   Type: `Integer`
-   `--debug`: Disables JIT compilation for easier debugging.
    -   Type: `Flag`
-   `--profile`: Enables `jax.profiler` and saves a trace to `tmp/tensorboard`.
    -   Type: `Flag`
-   `--show_compile_time`: Prints the JIT compilation time.
    -   Type: `Flag`

### Heuristic Options

These options determine which heuristic function guides the search.

-   `-nn, --neural`: Use the default neural network heuristic (shorthand for `--model default`).
    -   Type: `Flag`
-   `--model`: Registered pretrained model alias (e.g. `default`, `4M`, `hlg`, `conv`) or local checkpoint path (`.pkl`). Activates neural mode automatically.
    -   Type: `String`
-   `-q, --use-quantize`: Enable AQT quantized neural inference (requires `-nn` or `--model`).
    -   Type: `Flag`
-   `--quant-type`: Quantization configuration (`int8`, `int4`, `int4_w8a`, `int8_w_only`).
    -   Type: `Choice`

### Visualization Options (`@visualize_options`)

These options control how the final solution path is displayed.

-   `-vt, --visualize_terminal`: Renders the solution path step-by-step in the terminal.
    -   Type: `Flag`
-   `-vi, --visualize_imgs`: Generates an image for each step of the solution and saves them, along with a GIF animation, in a timestamped folder within `tmp/`.
    -   Type: `Flag`
-   `-mt, --max_animation_time`: Sets the maximum duration for the generated GIF animation, in seconds. The frame rate is adjusted to fit this duration.
    -   Type: `Integer`
    -   Default: `10`
