# Offline Evidence Rubric, Kernel-Chain Ownership, and Execution Mechanisms

Disclosed reference for `jaxtar-gpu-performance`. Consult when tracing a compiled solver hotspot to its owning repository (`PuXle`, `Xtructure`, `JAxtar`), assigning Tier 1–4 labels, separating denominators, inspecting offline XLA/PTX compiler artifacts, or screening against hardware failure mechanisms.

## Benchmark workload

Unless the user specifies a different workload, measure common kernels and operations with the registered `benchmark` command at **10K (10,000) search lanes**. Start from a synchronized checkout with the benchmark data and default checkpoint available. For a short paired run, replace `astar` with the affected solver's CLI name.

```bash
uv run --no-sync benchmark astar -b 10K --sample-limit 6
```

- Resolve the dataset, model, and solver preset through `cli/benchmark_commands.py` and `cli/options.py`. The current A* example uses `rubikscube-deepcubea`, the default model, 20M nodes, cost weight 0.6, and infinite expansion margin. ID solvers inherit the benchmark's bound step (1) and maximum path length (256). Prefer the resolved settings when presets change.
- Check `config.json` and `results.csv` for the actual configuration and ordered sample IDs. Replay the same IDs, limits, checkpoint, and precision on every arm. The sample limit shortens the run without changing the batch. Extend the paired sample set for uncertain results. Split sustained runs into identical ID blocks if cooling requires it.
- Compile the same caller and shapes offline. Keep smaller batches, generated puzzles, alternative models, quantization, and ID depth 512 as separate diagnostic or guardrail tracks. If capacity prevents the primary run, report the constraint and leave that result unmeasured.
- Pair synchronized `search_time_s` with generated nodes, solved status, cost, actions, and legal replay. Measure path reconstruction, verification, standalone model evaluation, and compilation separately when touched. Attribute gains to the measured phase. A faster post-search operation alone does not establish faster search.
- Time elapsed work with a monotonic clock such as `time.perf_counter()`. If a reported duration falls outside the interval around the same synchronized call, preserve the raw output and repeat the affected pair. Record the clock used for the comparison.
- Apply the [Gate 1 scope](../../jaxtar-gpu-pr-triage/references/classification-and-harness.md#gate-1-by-measured-phase) to the claimed operation. Use the [paired measurement plan](../../jaxtar-gpu-pr-triage/references/classification-and-harness.md#paired-measurements) for fresh and saved observations.

## 1. Target Scope & Kernel-Chain Ownership Map (`PuXle → Xtructure → JAxtar`)

A compiled `JAxtar` search executable (`jit_astar`, `jit_astar_d`, `jit_qstar`, `jit_bi_*`, `jit_id_*`, `jit_beam`) fuses JAX kernels across all three repositories. Optimize **shared, puzzle-agnostic infrastructure** first so every accepted change compounds across puzzles and solver families; trace every hot XLA op or memory allocation back to its **source owner** (cross-check `JAxtar/AGENTS.md`, `CONTEXT.md`, and `CODING_STANDARDS.md#cross-repository-ownership`):

| Scope | Kernel-Chain Stage | Owning Repo | Representative Modules & Operations | Patch Target Rule |
|---|---|---|---|---|
| **Default (Shared)** | **Shared puzzle abstractions & batched runtime** | **`PuXle`** (`tinker495/PuXle`) | `puxle/core/*` (`Puzzle`, `batched_get_neighbours`, inverse-transition contracts, `WorldModelPuzzle`, `trajectory`, shared state/config schemas) | Patch `PuXle` core directly when shared transition plumbing, batching, or trajectory ops dominate HLO/CUPTI. Route bitpack/unpack codec costs to `Xtructure`. |
| **Default (Shared)** | **Batched data structures, bitpacking, hashing & masked array ops** | **`Xtructure`** (`tinker495/Xtructure`) | `xtructure/bgpq/*`, `xtructure/hashtable/*`, `xtructure/stack/*`, `xtructure/queue/*`, `xtructure/numpy/*` (`unique_mask`, `update_on_condition`, `take`, `where`), `xtructure/core/{hash,packing,bitpack_accessors}.py`, `xtructure/core/layout/bitpack.py` (`from_unpacked`, `set_unpacked`, `*_unpacked`) | Patch `Xtructure` directly when heap insert/delete, hash probing/insertion, deduplication, conditional scatter, lane hashing, packed row storage, or bitpack/unpack codec ops are the bottleneck. |
| **Default (Shared)** | **Search loop & in-search evaluation** | **`JAxtar`** (`tinker495/JAxtar`) | `JAxtar/{stars,bi_stars,id_stars,beamsearch,utils}/*`, `qfunction/*`, shared neural batching/inference utilities in `neural_util/*` | Patch `JAxtar` when candidate selection, chunked masked eval, search loop control flow, or shared neural inference owns the bottleneck. |
| **Opt-in only (Leaf)** | **Single-puzzle transitions, analytic heuristics & puzzle-specific preprocessing** | **`PuXle`** or **`JAxtar`** | `puxle/puzzles/<puzzle>.py`, `heuristic/<puzzle>*.py`, puzzle-specific helpers in `neural_util/preprocessing.py`, or single-size/metric branches (e.g., `if puzzle_size == 3:`) | **Out of scope for general optimization sweeps.** Investigate or draft only when the user explicitly requests optimizing that specific puzzle. |

### Search kernel discovery

For kernel and mixed optimization sweeps, start with the warm, synchronized call in `cli/search_outcome.py::measure_search`, from `search_fn` through `solved.block_until_ready()`. Classify work by the executing caller across all three repositories. Writing parents or evaluating masked batches on each expansion counts as in-search work. Walking those parents in `to_solution_trace`, replaying actions, loading a checkpoint, or packing inputs only during setup belongs to a separate phase. Follow explicit user priorities for those phases or for whole-solve latency.

1. **Profile the baseline before choosing edits.** Use the [resolved 10K workload](#benchmark-workload) and record search milliseconds and generated nodes per sample. Reuse a profile only if its revisions, settings and inputs match. For GPU, use `CB_ON` for elapsed time and a targeted baseline `CB_OFF` CUPTI trace for attribution. On TPU, use synchronized timings and XProf. Offline, rank by repeated work or bytes in the compiled caller and label latency unmeasured. Candidate profiling still follows the triage gates.
2. **Rank independent opportunities.** Inspect the active loop for expansion and masking, hash probes and deduplication, queue or top-k selection, gathers and scatters, and batched inference. Keep a local shortlist by solver with the caller, owner, calls per solve, device time or bytes, removable work, added cost and a measurement that would disprove the idea. Prioritize plausible absolute savings per solve and reach across callers. Group variants of the same mechanism. Avoid double-counting overlapping events or treating `CB_OFF` totals as `CB_ON` savings.
3. **Move to the next hotspot after a rejection.** Check prior decisions, then try an independent mechanism or another active solver family in scope. Refresh the profile when merges change the hot path. Keep kernel and other common-operation results in separate lists. For a kernel count, report any shortfall with the rejected mechanisms and remaining evidence gaps. Setup or recovery wins never fill a kernel slot.

### Push-Down Seam Simplification & Downstream Compression (Preferred Pattern)

High-leverage optimizations often span two layers: the lower layer (`Xtructure` or `PuXle`) absorbs an invariant behind a **simpler, deeper public API**, and `JAxtar` **adopts the new seam and deletes caller glue** (net code compression + cleaner ownership + fewer copies/branches). Actively look for these caller smells in `JAxtar` before settling for a single-repo micro-patch:

- **Caller-side container/op guards:** `lax.cond`, empty-mask checks, or zero-row wrappers around `Xtructure` container operations (`BGPQ`, `HashTable`, `Stack`, `Queue`, `xnp.*`) → push zero-trip/masked handling into the owning `Xtructure` method (cf. `BGPQ.insert_sorted_masked`, `BGPQ.min_key`, `BGPQ.insert_rows` in `CONTEXT.md`) and delete the `JAxtar` guard.
- **Caller-side sentinel, duplicate-write, or packed-storage math:** `jnp.where(mask, idx, cap)` OOB `mode="drop"` scatters, manual first-writer election, or direct `val_store`/`pack_rows` slot indexing inside `JAxtar` → push masked batch scatter / scalar-value / `unique_indices` fast paths into `Xtructure` (`xnp.update_on_condition`, `Stack`/`Queue` masked batch seams) and compress `JAxtar` to one declarative call.
- **Repeated multi-call probe/transition chains:** duplicate `HashTable` lookup+insert probing or repeated `PuXle` neighbour expansion + illegal-action/cost masking + repacking across solvers → expose a single fused/reusable public seam in `Xtructure` or `PuXle` (cf. `HashTable.lookup_parallel_with_probe`, `Benchmark.get_sample(..., include_path=False)`) and shrink every `JAxtar` caller.
- **Chained 2-PR delivery contract:** ship **PR 1 (`Xtructure` or `PuXle`)** adding/simplifying the public seam (keeping existing callers unbroken until migration) + **PR 2 (`JAxtar`)** adopting the seam, deleting obsolete boilerplate, and declaring `Depends on: <owner/repo>#<PR>` so hardware triage benchmarks them together as a **coupled 2-repo overlay** and merges `PR 1 → @main uv.lock sync → PR 2`.

## 2. Tier 1–4 Evidence Rubric (Offline / CPU-Only Drafts)

Applies only when authoring pre-hardware Draft PRs without an attached GPU or TPU (when physical hardware is available, pre-triage locally and publish Ready-for-Review KEEP PRs directly without `[TierN]` tags). Keep **structural resource claims** (guaranteed work/byte reduction at a named shape) separate from **elapsed accelerator latency hypotheses**. All Tier 1–4 drafts must satisfy the **Default (Shared)** scope above unless the user explicitly opted into a specific puzzle.

| Tier | Valid claim scope | Required evidence |
|---|---|---|
| **Tier 1** | Material, guaranteed structural resource reduction at the **benchmark shape**: either multi-MiB / `>=5%` cut in combined `temp_size_in_bytes + output_size_in_bytes`, OR per-step/per-path D2H sync, `kConditional`, or `kCopy` elimination on a hot path. Excludes toy-shape claims (`B=16`), sub-KiB scalar temp cuts, and one-shot initialization kernel cuts (`-2` setup kernels). Reserve latency claims for hardware measurement. | Caller-level production-shape HLO/thunk/`memory_analysis()` proof (confirming combined `temp + output` shrinks with no aliasing growth) + equivalence check. Label elapsed GPU latency `unmeasured` until run on hardware. |
| **Tier 2** | Strong latency hypothesis reaching a verified hot caller across the kernel chain, backed by targeted measurements or prior paired hardware evidence on the same bottleneck. | Caller-verified reach, clean HLO/thunk delta without CUDA-Graph hazards, and the specific hardware question remaining. |
| **Tier 3** | Conditional latency hypothesis whose net gain depends on occupancy, sparsity, graph mode, call frequency, precision, or an added op (`lax.cond`, extra gather/scatter). | Explicit compensating cost and the paired experiment distinguishing a win from a regression. |
| **Tier 4** | Weak common-path relevance, neutral/adverse prior history on the same subsystem, or speculative cleanup lacking discriminating hardware signal. | State what changed in the baseline or lock before reopening a mechanism previously rejected in PR history. |

## 3. Denominator Discipline

Always tag cited percentages with their exact denominator so Amdahl's law is never obscured:

| Metric / Denominator | What it measures | Interpretation rule |
|---|---|---|
| **All GPU kernel time** (`CB_OFF` CUPTI) | Every device kernel including neural evaluator inference, `PuXle` transitions, and `Xtructure` data structures. | On FP32 neural workloads, neural inference dominates total kernel time; apply Amdahl's law when projecting non-neural cuts onto wall time. |
| **Non-neural GPU time** | Search data-structure (`Xtructure`), transition (`PuXle`), and frontier (`JAxtar`) kernels excluding neural inference. | Distinguish non-neural share from total GPU share. Use `int8` or analytic evaluators during hardware triage to unmask non-neural changes. |
| **Whole-solve wall time vs `ms/step`** | Whole-solve includes post-search host trace recovery (`to_solution_trace`); `ms/step` isolates the search loop. | Report search-loop step time, trace-recovery time, and JIT compile time separately. |
| **Graph-on (`CB_ON`) vs Graph-off (`CB_OFF`)** | `CB_ON` (`kCommandBuffer=1`) replays device graphs and amortizes launch overhead; `CB_OFF` exposes per-stage CUPTI kernel counts and durations. | Validate wall-clock latency under `CB_ON`; use `CB_OFF` CUPTI strictly for causal attribution. |

### Using PR history

Run the [history tool](../scripts/pr_history.py) with Python 3.10+ and an authenticated GitHub CLI. From the JAxtar checkout, save one JSON snapshot per study checkpoint under the ignored `runs/` directory.

```bash
mkdir -p runs/beam-study
python .agents/skills/jaxtar-gpu-performance/scripts/pr_history.py \
  --topic beam --limit 10 > runs/beam-study/history-before.json
```

GitHub searches titles, bodies, and conversation comments in all PR states. Each repository returns its most recently updated matches. Check `searches` for `capped` results, then narrow the topic or raise `--limit`. Use the local path log to find changes whose filenames never appear in the discussion. Include known PRs using `--pr 'owner/repo#number'` even if the topic no longer matches. A nonzero exit and entries in `errors` identify missing coverage. Retry the failed lookups or record the gap in the handoff.

For each candidate, compare the proposed mechanism with the closest previous attempt.

- Follow `decision_sources` to the rewritten PR summary or dated triage comment. An empty list means the tool recognized no explicit disposition. The `comments` index includes a dated permalink and preview for every conversation comment, including older reports written in prose. Read successive decisions for later scope changes or reversals. Use `--pr` with `--full-text` to retain the original tables, hardware, measured SHA and comparison arms locally.
- Check a prior KEEP against the current caller and lock. If it already removed the work, drop the duplicate. Use `shared_files` to inspect overlapping diffs and choose a parent or leave-one-out comparison.
- For a CLOSE or HOLD, record its disqualifier, what changed since measurement, and the track that would distinguish the new hypothesis. If the same disqualifier still applies, spend the hardware run on another candidate.

In the handoff, cite the prior source URL alongside that decision and the next experiment. Verify any speedup against its measured revision, workload and denominator. The reported base/head SHAs describe the PR as fetched and can differ from the tested revisions in the source.

## 4. Offline GPU Compiler Inspection Checklist

Compile the **actual downstream public `JAxtar` solver step** (not an isolated micro-kernel or toy `B=16` shape) at the resolved benchmark shape for the target SM with production `JAxtar/utils/jax_compile.py::SEARCH_COMPILER_OPTIONS` and `--xla_dump_to=<dir>`:

| Artifact | Exact Source | What to check | What it leaves unmeasured |
|---|---|---|---|
| **Optimized HLO** | `*.after_optimizations.txt` | Elimination of full-capacity broadcasts/scatters, extra `sort`/`cumsum`/`while` ops, redundant gathers, or `Xtructure` unpack-repack / `PuXle` transition chains across all active bit-widths (`3/4/5`-bit) and batch sizes. | Runtime fusion efficiency and dynamic latency. |
| **Static memory bytes** | `compiled.memory_analysis()` (`temp_size_in_bytes`, `output_size_in_bytes`, and `temp + output`) | Combined static temporary + output footprint at the benchmark shape. Reject any change where `output` shrinks while `temp` grows and net `temp + output` regresses. | Dynamic allocator behavior and VRAM pressure with checkpoints loaded. |
| **Final thunk sequence** | `*.thunk_sequence.txt` | Counts of `kCommandBuffer`, `kConditional`, `kWhile`, `kCopy`, `kCustomKernel`, `kCublasLtMatmul`. Flag any growth in `kConditional` or `kCopy`. | Actual elapsed GPU time and dynamic conditional branch frequency. |
| **PTX** | Dumped `.ptx` modules | Predicated guards on atomic updates/writes, memory coalescing, register/spill indicators. | Real occupancy, L2 cache behavior, and command-buffer replay overhead. |

### Pair offline compiler observations

Use the skill's [comparison helper](../scripts/offline_comparison.py) in a local
study driver. From the repository root, put
`.agents/skills/jaxtar-gpu-performance/scripts` on `PYTHONPATH`. Start a fresh
JSONL file per arm under `runs/<study>/`. After each compilation, pair the memory
analysis with that executable's final numbered `.thunk_sequence.txt` or
`.thunk_sequence.txt.gz` dump. Write one line per distinct case.

```python
from offline_comparison import comparison_table, snapshot

settings = dict(
    solver=solver,
    puzzle=puzzle_name,
    batch_size=batch_size,
    max_nodes=max_nodes,
    max_path_len=max_path_len,
    input_sha256=input_digest,
    target_sha256=target_config_digest,
    jax_version=jax.__version__,
    precision=precision,
    compiler_options=compiler_options,
    xla_flags=shared_xla_flags,
    solver_options=solver_options,
    lock=lock_digest,
)
with arm_path.open("a", encoding="utf-8") as stream:
    print(snapshot(case, settings, compiled.memory_analysis(), thunk_path), file=stream)

# Once both arms are complete, join by case name in any order.
with baseline_path.open(encoding="utf-8") as base, candidate_path.open(encoding="utf-8") as new:
    print(comparison_table(base, new))
```

Use the same descriptive case name in both arms, including shape and variant.
Supply full SHA-256 digests, positive dimensions and the effective solver and
compiler options as JSON objects. Represent infinite bounds as strings. Include
checkpoint or dataset hashes when applicable. Keep revision SHAs and dump paths
separate. The helper compares all settings and reports missing, duplicate or
mismatched cases before returning a table.

Capture after compilation finishes and archive each original dump. The numbered
XLA dumps used here have no final entry count. Losing a final independent entry can leave valid
numbering. Check a restored dump against its own snapshot's `thunk_sha256`
(SHA-256 of the uncompressed bytes). Inspect HLO and PTX for causes and measure
latency and peak memory on hardware before drawing performance conclusions.

## 5. Abstract Hardware Failure Mechanisms

Screen every hypothesis against these structural failure modes (and verify subsystem-specific precedents via Step 1 live 3-repo history recon):

| Mechanism | Why offline intuition fails on physical CUDA GPUs | Screening action |
|---|---|---|
| **Single-puzzle or single-size niche specialization** | Optimizing a leaf heuristic (`heuristic/<puzzle>.py`), single-puzzle transition (`puxle/puzzles/<puzzle>.py`), or single-size branch adds permanent branching and maintenance surface while delivering zero benefit to the shared search stack. | Verify via modified paths and `SEARCH_ALGORITHM_CATALOG` reach that the patch improves a shared puzzle-agnostic layer across puzzles; skip leaf specializations unless explicitly requested by the user. |
| **Downstream workaround for an upstream bottleneck** | Micro-patching `JAxtar` around an expensive `PuXle` core or `Xtructure` bitpack/unpack/hash/dedup/packing op misses the root cost, duplicates representation invariants, and often adds compensating gathers or masks. | Trace the fused HLO/CUPTI hotspot to its owning module first; convert caller-side workarounds into a **chained `PuXle`/`Xtructure` seam-simplification + `JAxtar` compression PR pair** (or a single-repo upstream fix when the existing seam is already clean). |
| **`jax.lax.cond` inside CUDA Graph** | Under `kCommandBuffer=1`, adding branches grows `kConditional` and `kCopy` overhead, often regressing total latency even when skipped work looks large. | Flag any new `lax.cond` inside search loops as a CUDA-Graph hazard (`Tier 3` max pre-hardware) requiring paired `CB_ON` measurement. |
| **Fewer kernels at higher memory/gather cost** | Command buffers already amortize small launches; replacing cheap kernels with wider gathers, extra `cumsum`/multi-key `lexsort`, or extra copies trades launch count for memory traffic and VRAM. | Compare total bytes read/written, `kCopy` count, and allocated temporary bytes, not kernel count alone. |
| **Loop-carry or copy growth** | Carrying extra state tensors across `while_loop`/`scan` iterations or re-indexing wide payloads adds `kCopy`/`kCustomKernel` overhead and Peak VRAM. | Inspect `while` carry width and `kCopy` count in `*.thunk_sequence.txt`. |
| **Tail serial dependency** | Reusing a sequential scan tail (`prefix[-1]`) instead of an independent reduction serializes downstream work. | Check whether an apparent op reduction introduces a data dependency on the critical path. |
| **Mode-gated or uncalled path** | Shared helpers may be bypassed by specific solver modes (e.g., eager vs deferred look-ahead, analytic vs neural, puzzle size/metric). | Confirm actual caller reach in `config/algorithm_registry.py::SEARCH_ALGORITHM_CATALOG` before estimating impact. |
| **Subsumed or conflicting co-candidate** | A standalone gain can drop to zero or regress when stacked with a stronger root-cause patch across `PuXle`, `Xtructure`, or `JAxtar`. | Specify stack/LOO comparison arms against active co-candidates discovered in Step 1 3-repo history recon. |
| **Output-to-temp buffer aliasing break** | Shrinking an output/carry buffer (e.g., bounding a trace prefix) can break XLA buffer aliasing in past runs (`B=4096, mpl=512`), causing `temp_size_in_bytes` to spike and net Peak VRAM to grow despite smaller `output_bytes`. | Compile at the benchmark shape and verify combined `temp + output` shrinks; disqualify from `Tier 1` if `temp` expands past the `output` cut. |
| **Removing specialized fast paths for a general gather** | Deleting power-of-two/nibble (`2/4`-bit) codec fast paths in favor of uniform multi-byte gather + shift shrinks scalar micro-HLO while regressing batched throughput across `3/4/5`-bit workloads. | Keep specialized fast paths intact or prove via batched HLO at the benchmark shape across every active bit-width (`3/4/5`-bit) that total work and copies decrease. |
| **OOB `mode="drop"` scatter guards** | Turning masked updates into out-of-bounds `mode="drop"` scatter indices adds per-lane bounds/predication overhead and timing jitter in large batches while eliminating zero thunks or dynamic kernels. | Verify actual `kCopy`/`kCustomKernel` reduction at the benchmark shape before claiming a gain; screen as `Tier 3` max without kernel-count proof. |
| **Neutral diff with complexity/VRAM tax** | Changes that add multi-file masks, branching paths, or VRAM without a statistically clear speedup or resource win fail the performance bar. | Separate pure code simplifications from performance PRs rather than bundling them as latency wins. |
| **Behavioral-seam bypass & sub-percent `CB_ON` micro-tweaks** | Re-implementing `Xtructure` conditional scatter or packed container storage in `JAxtar` passes import checks (`check_seam_leaks.py`) while violating `CONTEXT.md` ownership; single-kernel (`0–1` `kCustomKernel`, `0 B` memory) scalar/boolean CSE tweaks are amortized to noise (`<0.2%`) or regress under command buffers. | Verify `CONTEXT.md` behavioral-seam ownership before drafting (convert bypass ideas into a chained `Xtructure` seam-simplification + `JAxtar` compression pair), and discard `0–1` `kCustomKernel` / `0 B` scalar micro-tweaks locally (or split cleanups out of perf drafts). |
| **`jax.lax.top_k` full-sort fallback at `k >= 256`** | XLA:GPU dispatches the dedicated `__gpu$TopK` kernel only for small `k` (`k <= 128`); at `k >= 256`, `TopkDecomposer` falls back to full `cub_sort_pairs` with unfused `negate`, `iota`, `is_finite`, and `slice` kernels, running slower than `jax.lax.sort_key_val` + slice while dropping sort stability. | Inspect `compiled.as_text()` for `__gpu$TopK` vs `cub_sort_pairs` before replacing `sort_key_val` + slice with `top_k`, and confirm net device time with a `fori_loop`-batched microbenchmark when `k > 128`. |
