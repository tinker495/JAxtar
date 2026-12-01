# Q-Beam Search Command (`qbeam`)

The `qbeam` command solves a puzzle using a variation of Beam Search guided by a Q-function (Q-Beam). Instead of a standard heuristic $h(n)$, it uses the learned Q-values $Q(s, a)$ to score and select nodes. This allows for beam search strategies driven by reinforcement learning models.

## Usage

The basic syntax for the `qbeam` command is:

```bash
uv run qbeam [OPTIONS]
```

Example:

```bash
uv run qbeam -p rubikscube -nn -b 5000
```

## Options

The `qbeam` command combines beam search mechanics with Q-function options.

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

For Q-Beam Search:

-   `-b, --batch_size`: **Critical.** Sets the **Beam Width** (or capacity) for the search.
    -   Type: `Integer`
    -   Default: `10000`
-   `-m, --max_node_size`: The maximum number of nodes to explore.
    -   Type: `String`
-   `-w, --cost_weight`: The weight `w` for the path cost in the priority calculation.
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

### Q-Function Options

-   `-nn, --neural`: Use the default neural network Q-function (shorthand for `--model default`).
    -   Type: `Flag`
-   `--model`: Registered pretrained model alias, `hf://` URI, or local checkpoint path (`.safetensors`/`.pkl`). Activates neural mode automatically.
    -   Type: `String`
-   `-q, --use-quantize`: Enable AQT quantized neural inference (requires `-nn` or `--model`).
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
