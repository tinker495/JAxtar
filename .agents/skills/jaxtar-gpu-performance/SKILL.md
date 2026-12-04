---
name: jaxtar-gpu-performance
description: Use when investigating JAxtar or Xtructure GPU search bottlenecks, auditing solver call paths, proposing or drafting optimization PRs (especially without a physical GPU), or rebaselining candidate ideas after merges or hardware measurements.
---

# Investigate and Draft GPU Search Optimizations

Produce **caller-verified**, **honest-evidence**, **triage-ready** optimization drafts across `JAxtar` and `Xtructure`. Follow `AGENTS.md` (locked `uv`, protected tests, Korean PR bodies, local `runs/` artifacts) and `CODING_STANDARDS.md` (ownership review, `check_seam_leaks.py`).

- **Paired skill:** To adjudicate open optimization PRs on a physical CUDA GPU as KEEP vs CLOSE, **load `jaxtar-gpu-pr-triage`**.
- **Reference:** Read [`references/evidence-and-counterexamples.md`](references/evidence-and-counterexamples.md) when assigning Tier 1–4 labels, checking denominators, inspecting offline XLA/PTX outputs, or screening against empirical CUDA-Graph pitfalls.

## 1. Pin Baseline and Audit Callers

1. Record `JAxtar`, `Xtructure`, and `PuXle` SHAs from `uv.lock`, plus JAX version, backend, precision, checkpoint, and dataset hashes. Isolate one algorithmic diff on a fixed lock; separate dependency bumps from code changes.
2. Read the issue, release notes, and **open + closed** PR measurements. Tag every prior figure with its denominator: keep **all-GPU kernel time** (FP32 neural is typically 66–97%), **non-neural GPU time** (OPEN+hash is 66–83%), wall time, `ms/step`, and host trace time distinct.
3. Audit all 10 builders in `config/algorithm_registry.py` (`astar`, `astar_d`, `qstar`, `bi_astar`, `bi_astar_d`, `bi_qstar`, `beam`, `qbeam`, `id_astar`, `id_qstar`). Label each **affected**, **mode-gated** (`look_ahead_pruning`, `pop_ratio < inf`, reverse search, analytic vs neural), or **unaffected** (negative control).
4. Run the locked CPU smoke and check the revision's live CLI flags:

```bash
uv sync --locked --group dev
JAX_PLATFORMS=cpu uv run --no-sync astar -p n-puzzle-3 -b 16 -m 8192 -w 0.6 -s 1
uv run --no-sync benchmark --help
```

**Done when:** Lock SHAs, denominator-tagged evidence, and a 10-solver reach matrix are written down.

## 2. Falsify One Hypothesis and Verify Ownership

1. Scope one PR to **one independently stackable patch** in its owning repo; split unrelated perf or cleanup changes into separate branches and PRs.
2. Verify layer and cross-repo ownership (`python .github/scripts/check_seam_leaks.py`):
   - Keep `JAxtar/` strictly puzzle-agnostic Search Core; place puzzle helpers in `heuristic/`, `neural_util/`, or `PuXle` (and keep `heuristic/`, `neural_util/`, `qfunction/`, `train_util/` free of `JAxtar` imports—only `config/algorithm_registry.py` wires builders).
   - Keep hash probing, sentinels, padding, and duplicate-write resolution in `Xtructure`; puzzle transitions/encodings in `PuXle`; candidate selection, costs, and priorities in `JAxtar`.
3. Quantify removed work vs compensating cost at named shapes. Flag **CUDA-Graph hazards** (`helpers/jax_compile.py::SEARCH_COMPILER_OPTIONS` runs search loops under `kCommandBuffer=1` with `CONDITIONAL,WHILE`): `jax.lax.cond`, scattered gathers, extra copies, and wider loop carries often regress on GPU even when HLO kernel counts drop.
4. Check edge invariants: active masks, first-winner/tie order, collisions, stale slots, overflow/refill, saturated-heap eviction, empty/full batches, and fallback boundaries (`>= 64` trace recovery). Request separate approval for any search-policy or quality tradeoff.

**Done when:** Owner, layer direction, removed-vs-added work, CUDA-Graph risks, and applicable edge invariants are verified.

## 3. Collect Honest Local Evidence

1. **CPU equivalence:** Run baseline vs candidate through every affected public solver on identical inputs. Verify solved set, replayed action legality, goal, path cost, generated work, and exact traces/workload counters. Write a local oracle in `runs/` for edge states unreachable in normal search (or when a pre-existing `main` bug breaks a builder) and report exact coverage.
2. **Offline GPU compilation:** Compile the public solver step for the target SM (e.g., `sm_89`) with production `SEARCH_COMPILER_OPTIONS`. Record optimized HLO, temporary bytes, thunk schedule (`kCommandBuffer`, `kConditional`, `kWhile`, `kCopy`, `kCustomKernel`), and PTX predication/atomics.
3. **Honest labeling:** Tag every observation **CPU execution**, **Offline GPU compilation**, or **Physical GPU**. Without a physical GPU run, mark elapsed GPU latency **unmeasured**.

**Done when:** Affected public callers pass equivalence, caller-level HLO/thunk/PTX deltas are logged, and unmeasured GPU latency is explicit.

## 4. Rank and Publish a Triage-Ready Draft PR

1. Assign `[TierN]` per [`references/evidence-and-counterexamples.md`](references/evidence-and-counterexamples.md): use `[Tier2]`–`[Tier4]` for pre-hardware latency hypotheses; reserve `Tier 1` strictly for verified structural resource reductions at a named shape while listing GPU latency separately as unmeasured.
2. Open one **Draft** PR per patch in its owning repo (naming its parent branch if stacked). Write the Korean PR body with a **Triage Handoff Spec** for `jaxtar-gpu-pr-triage`:
   - Tier metric, evidence class, base/parent & `uv.lock` SHAs, and ownership verdict
   - Affected callers, negative-control callers, and boundary/fallback tracks
   - Expected HLO/thunk/CUPTI signature, compensating cost, and prior counterexamples
   - Comparison arms (standalone, parent, stack/LOO) and explicit CLOSE criteria
3. After hardware feedback or merges land, re-rank, update, or close existing drafts against the new lock before opening new candidates; re-read every PR to verify URL, draft state, SHAs, tier title, and handoff spec.

**Done when:** Draft PRs are independent, pass static/seam/CPU gates, carry complete Triage Handoff Specs, and match GitHub metadata.

## Red Flags — STOP and Fix

| Excuse | Required Fix |
|---|---|
| "CPU +5% / HLO -4 kernels → `[Tier1]` GPU speedup" | Mark GPU latency **unmeasured**; use `[Tier2]`–`[Tier3]` (Tier 1 = verified bytes/allocations only). |
| "v0.1.4 says OPEN+hash is 75% of GPU time" | State denominator: **non-neural** GPU time (neural is 66–97% of all FP32 GPU kernel time). |
| "Share SlidePuzzle helper under `JAxtar/`" | Move to `heuristic/`, `neural_util/`, or `PuXle`; keep Search Core puzzle-agnostic. |
| "Add `jax.lax.cond` to skip inactive rows" | Flag as a CUDA-Graph hazard (`kConditional` growth); require graph-on paired measurement. |
| "Bundle patches / test only eager `astar`" | One patch per PR; `eager A*` is one of 10 registered algorithms (not JAX eager mode)—audit all 10 builders. |
