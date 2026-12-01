# Beam Search Command (`beam`)

The `beam` command solves a puzzle using Beam Search. Beam Search is a heuristic search algorithm that explores a graph by expanding the most promising node in a limited set. It is like a breadth-first search that optimizes memory usage by only storing a fixed number of best states at each level (the "beam width"). It is not guaranteed to find the optimal solution but is often much faster and more memory-efficient than A*.

## Usage

The basic syntax for the `beam` command is:

```bash
uv run beam [OPTIONS]
```

Example:

```bash
uv run beam -p rubikscube -nn -b 10000
```

## Options

The `beam` command uses option groups similar to `astar`, but the search behavior is governed by beam search principles.

### Puzzle Options (`@puzzle_options`)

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

For Beam Search, some options have specific implications:

-   `-b, --batch_size`: **Critical for Beam Search.** This effectively sets the **Beam Width** (or a multiple of it, depending on implementation details). It limits the number of nodes kept at each step.
    -   Type: `Integer`
    -   Default: `10000`
-   `-m, --max_node_size`: The maximum number of nodes to explore.
    -   Type: `String`
-   `-w, --cost_weight`: The weight `w` for the path cost.
    -   Type: `Float`
-   `-em, --expansion-margin`: Additive score margin above the best candidate in the beam (cost units; `0` keeps only exact best-score ties, `inf` disables margin filtering).
    -   Type: `Float`
-   `-vm, --vmap_size`: The number of different initial states to solve in parallel.
    -   Type: `Integer`
-   `--debug`: Disables JIT compilation.
    -   Type: `Flag`
-   `--profile`: Enables profiler.
    -   Type: `Flag`
-   `--show_compile_time`: Prints compilation time.
    -   Type: `Flag`

### Heuristic Options

-   `-nn, --neural`: Use the default neural network heuristic (shorthand for `--model default`).
    -   Type: `Flag`
-   `--model`: Registered pretrained model alias, `hf://` URI, or local checkpoint path (`.safetensors`/`.pkl`). Activates neural mode automatically.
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
