# Iterative Deepening Q\* Command (`id_qstar`)

The `id_qstar` command solves a puzzle using the Iterative Deepening Q\* (ID-Q\*) search algorithm. This is an experimental algorithm that adapts the principles of IDA\* to use learned Q-values. It performs iterative deepening search guided by Q-value estimates.

## Usage

The basic syntax for the `id_qstar` command is:

```bash
uv run id_qstar [OPTIONS]
```

Example:

```bash
uv run id_qstar -p rubikscube -nn
```

## Options

The `id_qstar` command uses similar option groups to the `qstar` command.

### Puzzle Options (`@puzzle_options`)

-   `-p, --puzzle`: Specifies the puzzle to solve.
-   `-pargs, --puzzle_args`: JSON string for additional puzzle arguments.
-   `-h, --hard`: Use a hard version of the puzzle.
-   `-s, --seeds`: Comma-separated list of seeds.

### Search Options (`@search_options`)

-   `-m, --max_node_size`: Max nodes to explore.
-   `-b, --batch_size`: Batch size.
-   `-w, --cost_weight`: Path cost weight.
-   `-pr, --pop_ratio`: Pop ratio.
-   `-vm, --vmap_size`: Parallel solve size via vmap.
-   `--debug`: Disable JIT.
-   `--profile`: Enable profiling.
-   `--show_compile_time`: Print compile time.

### Q-Function Options

-   `-nn, --neural`: Use the default neural network Q-function (shorthand for `--model default`).
-   `--model`: Registered pretrained model alias, `hf://` URI, or local checkpoint path (`.safetensors`/`.pkl`). Activates neural mode automatically.
-   `-q, --use-quantize`: Enable AQT quantized neural inference (requires `-nn` or `--model`).
-   `--quant-type`: Quantization preset (`int8`, `int4`, `int4_w8a`, `int8_w_only`).

### Visualization Options (`@visualize_options`)

-   `-vt, --visualize_terminal`: Render path in terminal.
-   `-vi, --visualize_imgs`: Generate images/GIF.
-   `-mt, --max_animation_time`: Max GIF duration.
