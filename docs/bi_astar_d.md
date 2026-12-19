# Bidirectional A\* Deferred Command (`bi_astar_d`)

The `bi_astar_d` command solves a puzzle using the Bidirectional A\* Deferred search algorithm. This combines bidirectional search (forward and backward) with deferred node expansion. It is useful for reducing the search space in complex problems where node expansion is costly.

## Search Correctness Notes

- Both directions use the same action-major batch insertion helper before deferred popping.
- Deferred pop selection is based on the merged final key batch, so `expansion_margin` and `min_expand_states` apply to the actual post-merge frontier.
- Path reconstruction diagnostics are standardized via `PATH_RECONSTRUCTION_DIAGNOSTIC` payloads.

## Usage

The basic syntax for the `bi_astar_d` command is:

```bash
uv run bi_astar_d [OPTIONS]
```

Example:

```bash
uv run bi_astar_d -p rubikscube -nn
```

## Options

The `bi_astar_d` command uses the same option groups as `bi_astar`.

### Puzzle Options (`@puzzle_options`)

-   `-p, --puzzle`: Specifies the puzzle to solve.
-   `-pargs, --puzzle_args`: JSON string for additional puzzle arguments.
-   `-h, --hard`: Use a hard version of the puzzle.
-   `-s, --seeds`: Comma-separated list of seeds.

### Search Options (`@search_options`)

-   `-m, --max_node_size`: Max nodes to explore.
-   `-b, --batch_size`: Batch size for GPU processing (`1K = 1,000`, `2^10 = 1,024`; GPU container workload validation starts at `1,024`).
-   `-w, --cost_weight`: Path cost weight.
-   `-em, --expansion-margin`: Additive score margin above the best candidate in a batch (cost units).
-   `-vm, --vmap_size`: Parallel solve size via vmap.
-   `--debug`: Disable JIT.
-   `--profile`: Enable profiling.
-   `--show_compile_time`: Print compile time.
-   `--search-preset`: Apply shared puzzle-specific search presets (`default`, `small_batch` [`1,024`], `large_batch` [`262,144`], `deepcubea` [paper setting], `cayleypy` [`2^18, cw=0.9`], or `smoke` [`128`, non-GPU functional check]).

### Heuristic Options

-   `-nn, --neural`: Use the default neural network heuristic (shorthand for `--model default`).
-   `--model`: Registered pretrained model alias or local checkpoint path (`.pkl`). Activates neural mode automatically.
-   `-q, --use-quantize`: Enable quantized neural inference (requires `-nn` or `--model`).
-   `--quant-type`: Quantization preset (`int8`, `int4`, `int4_w8a`, `int8_w_only`).

### Visualization Options (`@visualize_options`)

-   `-vt, --visualize_terminal`: Render path in terminal.
-   `-vi, --visualize_imgs`: Generate images/GIF.
-   `-mt, --max_animation_time`: Max GIF duration.

## Related Commands

```bash
uv run benchmark bi-astar-d --puzzle rubikscube [OPTIONS]
uv run benchmark bi-astar-d --benchmark rubikscube-deepcubea [OPTIONS]
```

Training-time evaluation can also use this algorithm via:

```bash
uv run distance_train heuristic --eval-search-metric bi_astar_d
```

## Low-memory functional smoke check (non-GPU workload)

To verify end-to-end execution on a tightly memory-constrained machine without OOM, run a small functional smoke check. Configurations with `batch_size < 1,024` are tagged `gpu_workload_eligible=False` and excluded from GPU container workload validation:

```bash
uv run benchmark bi-astar-d \
  --benchmark rubikscube-deepcubea \
  --num-eval 1 \
  --batch-size 16 \
  --max-node-size 4096 \
  --model heuristic/neuralheuristic/model/params/rubikscube_3_v2.pkl
```

For low-memory **GPU container workload validation**, keep `--batch-size` at or above `1024` (standard sweep: `1024,4096,16384`) and lower `--max-node-size` (and optionally enable `-q`) instead:

```bash
uv run benchmark bi-astar-d \
  --benchmark rubikscube-deepcubea \
  --sample-limit 5 \
  --batch-size 1024 \
  --max-node-size 65536
```
