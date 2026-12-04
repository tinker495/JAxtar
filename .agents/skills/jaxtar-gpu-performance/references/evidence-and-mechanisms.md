# Offline Evidence Rubric, Denominators, and Execution Mechanisms

Disclosed reference for `jaxtar-gpu-performance`. Consult when assigning Tier 1–4 labels, separating performance denominators, inspecting offline XLA/PTX compiler outputs, or screening hypotheses against hardware failure mechanisms.

## 1. Tier 1–4 Evidence Rubric

Keep **structural resource claims** (guaranteed work/byte reduction at a named shape) separate from **elapsed GPU latency hypotheses**.

| Tier | Valid claim scope | Required evidence |
|---|---|---|
| **Tier 1** | Scoped, guaranteed structural resource reduction (allocated temporary bytes, eliminated full-capacity broadcast/scatter, eliminated host-device transfer) at a named shape and caller. Reserve latency claims for hardware measurement. | Caller-level HLO/thunk/allocation proof + equivalence check. Label elapsed GPU latency `unmeasured` until run on hardware. |
| **Tier 2** | Strong latency hypothesis reaching a verified hot caller, backed by targeted measurements or prior paired hardware evidence on the same bottleneck. | Caller-verified reach, clean HLO/thunk delta without CUDA-Graph hazards, and the specific hardware question remaining. |
| **Tier 3** | Conditional latency hypothesis whose net gain depends on occupancy, sparsity, graph mode, call frequency, precision, or an added op (`lax.cond`, extra gather/scatter). | Explicit compensating cost and the paired experiment distinguishing a win from a regression. |
| **Tier 4** | Weak common-path relevance, neutral/adverse prior history on the same subsystem, or speculative cleanup lacking discriminating hardware signal. | State what changed in the baseline or lock before reopening a mechanism previously rejected in PR history. |

## 2. Denominator Discipline

Always tag cited percentages with their exact denominator so Amdahl's law is never obscured:

| Metric / Denominator | What it measures | Interpretation rule |
|---|---|---|
| **All GPU kernel time** (`CB_OFF` CUPTI) | Every device kernel including neural evaluator inference. | On FP32 neural workloads, neural inference dominates total kernel time; apply Amdahl's law when projecting non-neural cuts onto wall time. |
| **Non-neural GPU time** | Search data-structure kernels (OPEN queue, hash table, frontier ops) excluding neural inference. | Distinguish non-neural share from total GPU share. Use `int8` or analytic evaluators during hardware triage to unmask non-neural changes. |
| **Whole-solve wall time vs `ms/step`** | Whole-solve includes post-search host trace recovery (`to_solution_trace`); `ms/step` isolates the search loop. | Report search-loop step time, trace-recovery time, and JIT compile time separately. |
| **Graph-on (`CB_ON`) vs Graph-off (`CB_OFF`)** | `CB_ON` (`kCommandBuffer=1`) replays device graphs and amortizes launch overhead; `CB_OFF` exposes per-stage CUPTI kernel counts and durations. | Validate wall-clock latency under `CB_ON`; use `CB_OFF` CUPTI strictly for causal attribution. |

## 3. Offline GPU Compiler Inspection Checklist

Compile the **actual public solver step** (not an isolated micro-kernel) for the target SM with production `helpers/jax_compile.py::SEARCH_COMPILER_OPTIONS`:

| Artifact | What to check | What it leaves unmeasured |
|---|---|---|
| **Optimized HLO** | Elimination of full-capacity broadcasts/scatters (e.g., table-sized sentinel patterns), extra `sort`/`cumsum` ops, redundant gathers. | Runtime fusion efficiency and dynamic latency. |
| **Allocated temporary bytes** | Static peak buffer footprint per compiled executable. | Dynamic allocator behavior and VRAM pressure with checkpoints loaded. |
| **Final thunk schedule** | Counts of `kCommandBuffer`, `kConditional`, `kWhile`, `kCopy`, `kCustomKernel`, `kCublasLtMatmul`. Flag any growth in `kConditional` or `kCopy`. | Actual elapsed GPU time and dynamic conditional branch frequency. |
| **PTX** | Predicated guards on atomic updates/writes, memory coalescing, register/spill indicators. | Real occupancy, L2 cache behavior, and command-buffer replay overhead. |

## 4. Abstract Hardware Failure Mechanisms

Screen every hypothesis against these structural failure modes (and verify subsystem-specific precedents via Step 1 live history recon):

| Mechanism | Why offline intuition fails on physical CUDA GPUs | Screening action |
|---|---|---|
| **`jax.lax.cond` inside CUDA Graph** | Under `kCommandBuffer=1`, adding branches grows `kConditional` and custom-kernel overhead, often regressing total latency even when skipped work looks large. | Flag any new `lax.cond` inside search loops as a CUDA-Graph hazard (`Tier 3` max pre-hardware) requiring paired `CB_ON` measurement. |
| **Fewer kernels at higher memory/gather cost** | Command buffers already amortize small launches; replacing cheap kernels with wider gathers, full-bucket comparisons, or extra copies trades launch count for memory traffic and VRAM. | Compare total bytes read/written and allocated temporary bytes, not kernel count alone. |
| **Loop-carry or copy growth** | Carrying extra state tensors across `while_loop` iterations or re-indexing wide payloads adds `kCopy`/`kCustomKernel` overhead and Peak VRAM. | Inspect `while` carry width and `kCopy` count in the compiled solver step. |
| **Tail serial dependency** | Reusing a sequential scan tail (`prefix[-1]`) instead of an independent reduction serializes downstream work. | Check whether an apparent op reduction introduces a data dependency on the critical path. |
| **Mode-gated or uncalled path** | Shared helpers may be bypassed by specific solver modes (e.g., eager vs deferred look-ahead, analytic vs neural). | Confirm actual caller reach in `config/algorithm_registry.py::SEARCH_ALGORITHM_CATALOG` before estimating impact. |
| **Subsumed or conflicting co-candidate** | A standalone gain can drop to zero or regress when stacked with a stronger root-cause patch touching the same stage. | Specify stack/LOO comparison arms against active co-candidates discovered in Step 1 history recon. |
| **Neutral diff with complexity/VRAM tax** | Changes that add multi-file masks, branching paths, or VRAM without a statistically clear speedup or resource win fail the performance bar. | Separate pure code simplifications from performance PRs rather than bundling them as latency wins. |
