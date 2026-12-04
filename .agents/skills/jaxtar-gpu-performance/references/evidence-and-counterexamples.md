# Offline Evidence Rubric, Denominators, and Empirical Pitfalls

Disclosed reference for `jaxtar-gpu-performance`. Consult when assigning Tier 1–4 labels, interpreting prior GPU profile denominators, inspecting offline XLA/PTX artifacts, or screening hypotheses against recurring CUDA-Graph failure modes.

## 1. Tier 1–4 Evidence Rubric

Keep **structural resource claims** (guaranteed work/byte reduction at a named shape) distinct from **elapsed GPU latency hypotheses**.

| Tier | Valid claim scope | Required evidence |
|---|---|---|
| **Tier 1** | Scoped, guaranteed resource reduction (allocated temporary bytes, eliminated giant broadcast/scatter, eliminated host-device transfer) at a named shape and caller. **Never use Tier 1 for unmeasured GPU latency.** | Caller-level HLO/thunk/allocation proof + equivalence check. State GPU latency on its own evidence level (`unmeasured` until hardware run). |
| **Tier 2** | Strong latency hypothesis reaching a hot, verified workload, supported by targeted measurements or prior paired hardware evidence on the same bottleneck. | Caller-verified reach, clean HLO/thunk delta without CUDA-Graph hazards, and named outstanding hardware/coverage question. |
| **Tier 3** | Conditional latency hypothesis whose net gain depends on occupancy, sparsity, graph mode, call frequency, precision, or an added operation (`lax.cond`, extra gather/scatter). | Explicit compensating cost and the concrete paired experiment distinguishing a win from a regression. |
| **Tier 4** | Weak common-path relevance, neutral/adverse prior evidence, or speculative cleanup lacking discriminating hardware signal. | Record what changed in baseline or lock before reopening a previously closed mechanism. |

## 2. Denominator Discipline

Mixing denominators overstates expected end-to-end speedup by 3–10×. Label every cited percentage with its denominator:

| Metric / Denominator | Typical composition (RTX 4080 SUPER reference) | Pitfall to avoid |
|---|---|---|
| **All GPU kernel time** (`CB_OFF` CUPTI) | Neural inference is **66.0–97.3%** on FP32 tracks (`15-Puzzle` / `Cube`). | Never assume a 30% OPEN/hash cut yields a 30% FP32 wall-time win; apply Amdahl's law to the non-neural share. |
| **Non-neural GPU time** (`Xtructure v0.1.4` release notes) | OPEN + hash accounts for **66.0–82.7%** of non-neural device time. | Never cite this as "75% of total GPU time." Use `int8` or analytic models to unmask non-neural gains during hardware triage. |
| **Whole-solve wall time vs `ms/step`** | Includes post-search `to_solution_trace` host recovery (can be 60–85% of short solves). | Keep search-loop step time separate from trace-recovery time and JIT compile time. |
| **Graph-on (`CB_ON`) vs Graph-off (`CB_OFF`)** | `kCommandBuffer=1` amortizes small kernel launches; `CB_OFF` exposes per-stage CUPTI kernel counts/durations. | Never judge CUDA-Graph latency from `CB_OFF` launch counts alone. |

## 3. Offline GPU Compiler Inspection Checklist

Compile the **actual public solver step** (not a micro-kernel) to the target SM (e.g., `sm_89`) with production `SEARCH_COMPILER_OPTIONS`:

| Artifact | What to check | What it does NOT prove |
|---|---|---|
| **Optimized HLO** | Elimination of full-capacity broadcasts/scatters (e.g., `u32[max_nodes+1]` sentinel patterns), extra `sort`/`cumsum` ops, redundant gathers. | Whether XLA fuses or hides remaining ops at runtime. |
| **Allocated temporary bytes** | Static peak buffer footprint per compiled executable. | Dynamic runtime allocator behavior or VRAM pressure with checkpoints loaded. |
| **Final thunk schedule** | Counts of `kCommandBuffer`, `kConditional`, `kWhile`, `kCopy`, `kCustomKernel`, `kCublasLtMatmul`. Flag increases in `kConditional` or `kCopy`. | Actual elapsed GPU time or whether conditional thunks execute dynamically. |
| **PTX** | Predicated guards on atomic updates/writes, memory access coalescing, register/spill indicators. | Real occupancy, L2 cache behavior, or command-buffer replay overhead. |

## 4. Empirical Pitfalls & Counterexamples (from 38 Measured PRs)

Screen every new hypothesis against these empirically observed hardware failure patterns before drafting:

| Failure Pattern | Why offline intuition failed on physical RTX 4080 SUPER | Historical counterexamples |
|---|---|---|
| **`jax.lax.cond` inside CUDA Graph** | Increased `kConditional` (`7 → 8/9`) and custom kernels, regressing `bi_astar_d` (`-1.72%` to `-2.08%`) and `B=10k` (`-1.31%`). | [JAxtar #85](https://github.com/tinker495/JAxtar/pull/85), [Xtructure #69](https://github.com/tinker495/Xtructure/pull/69) |
| **Fewer kernels at higher memory/gather cost** | Under `kCommandBuffer=1`, full-bucket gather + compare memory traffic outweighed `-6/-8` kernel launches (`Cube -1.15%`, `B=10k VRAM +128 MiB`). | [Xtructure #67](https://github.com/tinker495/Xtructure/pull/67), [JAxtar #90](https://github.com/tinker495/JAxtar/pull/90) |
| **Loop-carry or copy growth** | Carrying extra state tensors or re-indexing wide payloads added `kCopy`/`kCustomKernel` and regressed target paths (`id_astar p256 -1.24%`, VRAM `+6 MiB`). | [JAxtar #87](https://github.com/tinker495/JAxtar/pull/87), [JAxtar #91](https://github.com/tinker495/JAxtar/pull/91) |
| **Tail serial dependency** | Replacing an independent `sum` with `prefix[-1]` serialized the tail and regressed `bi_astar_d` (`-1.15%` standalone, `-1.01%` on stack, `+7.8 MiB`). | [JAxtar #89](https://github.com/tinker495/JAxtar/pull/89) |
| **Uncalled code path / mode gating** | `chunked_masked_eval` is never invoked by eager `astar` or `astar_d(look_ahead_pruning=False)`; always verify actual callers in `config/algorithm_registry.py`. | [JAxtar #90](https://github.com/tinker495/JAxtar/pull/90), [JAxtar #127](https://github.com/tinker495/JAxtar/pull/127) |
| **Subsumed by a stronger co-candidate** | Standalone `+1.33%` or `+3.20%` vanished (`0%` marginal gain) once the stronger root-cause patch (`unique_indices=True` or short-path `<64` buffer) entered the stack. | [Xtructure #74](https://github.com/tinker495/Xtructure/pull/74) (under [#70](https://github.com/tinker495/Xtructure/pull/70)), [JAxtar #130](https://github.com/tinker495/JAxtar/pull/130) (under [#131](https://github.com/tinker495/JAxtar/pull/131)) |
| **Negative stack interaction** | Standalone neutral/slight win regressed or cancelled a stronger winner when stacked (`int8`/`pop01`/`astard` `-0.3%` to `-1.0%`, or cancelling `#98` on Cube). | [Xtructure #68](https://github.com/tinker495/Xtructure/pull/68), [Xtructure #97](https://github.com/tinker495/Xtructure/pull/97) |
| **Neutral change with complexity/VRAM tax** | Wall-clock CI spanned `1.00x` while adding multi-file masks, extra code paths, or `+6–8 MiB` VRAM; close as perf PR (reopen pure cleanup separately if warranted). | [JAxtar #88](https://github.com/tinker495/JAxtar/pull/88), [Xtructure #83](https://github.com/tinker495/Xtructure/pull/83), [Xtructure #84](https://github.com/tinker495/Xtructure/pull/84) |
| **High-yield patterns that consistently won** | Removing full-table `u32[max_nodes+1]` broadcasts (`unique_indices=True`), `clz` dynamic heap depth bounds, skipping 0-refill overflow, reducing sort key width (`3 → 2`), eliminating wasted host trace work (`<64` short-path buffer, unused bi-trace reads, GPU-resident beam indices), and sharing goal coordinate lookup in puzzle-aware evaluators. | [Xtructure #66](https://github.com/tinker495/Xtructure/pull/66), [#70](https://github.com/tinker495/Xtructure/pull/70), [#71](https://github.com/tinker495/Xtructure/pull/71), [#72](https://github.com/tinker495/Xtructure/pull/72), [#98](https://github.com/tinker495/Xtructure/pull/98); [JAxtar #86](https://github.com/tinker495/JAxtar/pull/86), [#93](https://github.com/tinker495/JAxtar/pull/93), [#96](https://github.com/tinker495/JAxtar/pull/96), [#126](https://github.com/tinker495/JAxtar/pull/126), [#131](https://github.com/tinker495/JAxtar/pull/131), [#132](https://github.com/tinker495/JAxtar/pull/132), [#133](https://github.com/tinker495/JAxtar/pull/133) |
