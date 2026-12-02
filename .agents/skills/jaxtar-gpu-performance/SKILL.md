---
name: jaxtar-gpu-performance
description: Investigate and rank JAxtar GPU search optimizations, trace shared bottlenecks across solvers and dependencies, verify equivalent results, design paired hardware experiments, and reassess draft PRs after measurement or merge.
---

# Investigate GPU search performance

Use this workflow for an issue, a set of experimental PRs, or a new measurement on a merged revision. Read the root `AGENTS.md` and `CODING_STANDARDS.md` for repository conventions. The [worked example](references/worked-example.md) follows issues #83 and #92 through their overlapping experiments, closures, releases and current-baseline follow-up.

## 1. Establish the workload

- Pin the base, PR target and candidate commits. Record PuXle and Xtructure commits from each `uv.lock`, installed module paths, JAX/jaxlib versions, device, backend, precision, checkpoint and dataset hashes. A before/after release comparison includes dependency changes. Isolate a candidate on the same lock to attribute its effect.
- Read the issue, measured PR comments **including closed PRs**, merged successors and release notes. For each observation record algorithm, input IDs, batch, capacity, model, precision, graph mode, denominator, sample count and baseline. Keep whole-solve, step, device-kernel, non-neural and host-trace measurements distinct.
- Follow the registered builder in `config/algorithm_registry.py` and its actual work. Check eager A*, A*-D and Q*, their bidirectional variants, Beam/Q-Beam and IDA*/ID-Q*. Identify which evaluator, OPEN operation, hash primitive or result reader each path calls. Record qualifying modes, hotness and exclusions. A shared API can select different implementations for sorted rows, reverse search or a different model blueprint.

Start in a checkout with its locked environment. The small CPU command exercises the normal search entry point. Use the benchmark help to select an exact dataset and inspect that revision's available options.

```bash
uv sync --locked --group dev
JAX_PLATFORMS=cpu uv run --no-sync astar -p n-puzzle-3 -b 16 -m 8192 -w 0.6 -s 1
uv run --no-sync benchmark --help
uv run --no-sync benchmark qstar --help
```

## 2. Eliminate or falsify one hypothesis

State the owner, precondition, work removed and compensating cost. Count affected rows, searches, transfers, synchronizations or bytes at a named shape. Check active masks, duplicate first-winner and equal-key ordering, collisions, stale slots, overflow/refill, sentinels, empty/full batches and exceptional input handling where relevant. Preserve forward/backward cost and action semantics, reconstruction and termination. Keep a search-policy change and its quality tradeoffs explicit.

Run baseline and candidate through the actual public solver or evaluator with the same inputs. Compare solved set, replayed action legality, goal, path cost and generated work. Compare the trace, ordering, workload counters or all result leaves when the hypothesis promises exact equivalence. Match unsupported baseline failures separately. JAxtar, PuXle and Xtructure own different invariants. Inspect the owner's public API and apply the repository's seam check for cross-repository calls.

| Evidence | What to record |
|---|---|
| CPU execution | Inputs, equivalence checks and actual failures. Label any timing with its backend. |
| Offline GPU compilation | Target SM, versions, shapes, compiler flags and affected public caller. Compare optimized HLO, allocated temporary bytes, final thunk schedule and PTX for predication, memory access or atomics where relevant. |
| Physical GPU | Device/driver, clocks/power/thermal state, graph mode, synchronized time per solve/step, peak memory and paired uncertainty. Use a separate profile for kernel durations, memory traffic and actual launch counts. |

An HLO operation may fuse, a thunk in a conditional may never run, and PTX may be predicated. XLA temporary bytes describe a compiled allocation. Test elapsed time and peak device use on hardware. If hardware is unavailable, finish equivalence, caller-level compilation and the concrete hardware plan, and record GPU latency as unmeasured.

## 3. Measure independent patches and their combination

1. Preselect input IDs across the relevant puzzle/model and batch sizes, including active ratios or precision modes known to regress. State the minimum meaningful win and acceptable time, peak-memory and quality limits for this experiment.
2. Build each revision once per shape. Warm compilation and model loading outside the timed section. On the same physical GPU, use authentic dataset states and checkpoints, alternate order (AB/BA), consume results with `jax.block_until_ready`, and replay the returned actions on the corresponding initial states. If run order correlates with clock or thermal drift, repeat counterbalanced ABBA and BAAB blocks and compare both directions. For an in-process runner, time from the solver call through synchronization. Preserve raw per-instance observations in the local experiment record.
3. Measure the normal command-buffer configuration for the release decision. Collect a separate graph-off diagnostic trace and verify the executable received the intended compiler options. Keep workload counters and profiling in separately labeled runs if instrumentation changes execution. The workload-signature option is supported on A*, A*-D and Q* at the recorded revision.
4. Compare base, each independent arm and their stack. If gains interact, remove one arm from the stack to measure its marginal effect. Compute within-ID median times across repeats, then the paired base/candidate time ratio. Report the median of those paired ratios with a 95% bootstrap interval resampling input IDs together across arms, sample size, repetition count and memory scope. Measure the combined arm directly because individual speedups overlap. A result spanning 1 supports an inconclusive verdict for that metric. Recheck correctness and critical regressions in every selected domain.

For example, on a CUDA host with the dataset and Conv checkpoint available, the following selects two 15-Puzzle inputs. Use distinct output directories for each revision. A representative sample and repeated paired runs are needed for a timing conclusion. Benchmark artifacts follow [the repository logging format](../../../docs/benchmark_logging.md).

```bash
JAX_PLATFORMS=cuda uv run --no-sync benchmark astar \
  --benchmark slide15-deepcubea --model conv --sample-ids 0,1 \
  --batch-size 1000 --max-node-size 32000000 --cost-weight 0.6 \
  --pop-ratio inf --output-dir runs/gpu-research/base-astar
```

## 4. Rank, publish and revisit

| Tier | Evidence for the named claim |
|---|---|
| 1 | The stated work or allocation is guaranteed to shrink under explicit preconditions and was verified on the affected path. Name the resource and shape. Give GPU latency its own evidence level. |
| 2 | A verified mechanism reaches an important workload. A targeted run or prior paired evidence supports testing it first. Name the outstanding hardware or coverage question. |
| 3 | Savings depend strongly on occupancy, sparsity, graph mode, call frequency, or an added operation. Name the experiment that distinguishes a win from a regression. |
| 4 | Common-path relevance is weak, measurements are neutral/adverse, or the hypothesis lacks discriminating evidence. Record what changed before reopening a closed idea. |

When requested, open a separate draft PR per independently applicable patch in its owning repository. Use `[TierN]` in the title for confidence in the primary performance claim, normally elapsed GPU time. Mark an unconditional work/byte reduction separately as, for example, “Tier 1 for temporary bytes at this shape”. In the Korean body identify the metric the tier describes, affected/excluded callers, base and target SHAs, correctness result, compiler/hardware evidence, counterexample, hardware plan, comparison arms and disposition criteria. Link the issue and related trials. When feedback arrives, first rerank the existing authorized drafts and update their titles and bodies, including the reason for keeping, revising or closing each. Then open genuinely distinct new candidates. After publication, re-read each PR to verify its URL, draft state, base and head SHA, targets, tier title and the published hardware plan. Rebase the ledger after merge and remove work already present in the new lock. Refer to `AGENTS.md` for the repository's validation gates and local artifact policy.
