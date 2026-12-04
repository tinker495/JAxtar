---
name: jaxtar-gpu-performance
description: Use when profiling JAxtar or Xtructure GPU search bottlenecks, drafting optimization PRs without hardware, or rebaselining open drafts after merges or measurements.
---

# Investigate and Draft GPU Search Optimizations

Produce **caller-verified**, **honest-evidence**, **triage-ready** optimization drafts across `JAxtar` and `Xtructure`. Follow [AGENTS.md](../../../AGENTS.md) (locked `uv`, protected tests, Korean PR bodies, local `runs/` artifacts) and [CODING_STANDARDS.md](../../../CODING_STANDARDS.md) (package layer boundaries and cross-repository ownership).

- **Reference:** Read [`references/evidence-and-mechanisms.md`](references/evidence-and-mechanisms.md) when assigning Tier 1–4 labels, separating metric denominators, inspecting offline XLA/PTX artifacts, or screening against CUDA-Graph execution hazards.
- **Handoff:** Format every draft PR with a **Triage Handoff Spec** for manual physical-GPU adjudication via `/jaxtar-gpu-pr-triage`.

## 1. Pin Baseline, Recon History, and Audit Callers

1. **Pin baseline:** Record `JAxtar`, `Xtructure`, and `PuXle` SHAs from `uv.lock`, plus JAX version, backend, precision, checkpoint, and dataset hashes. Isolate one algorithmic change on a fixed lock; separate dependency bumps into their own PR.
2. **Recon live repository history** scoped to the target subsystem/files so every run reflects recent merges, reverts, and rejected experiments:
   - **Local git (always run):** inspect recent commits, reverts, and `perf` changes touching the target paths in `JAxtar` (and `Xtructure` when available):
     ```bash
     git log -n 20 --oneline -- <target_paths>
     git log -n 20 --oneline --grep='perf\|revert'
     ```
   - **GitHub PR & issue history (when `gh` / network is available):** query open and closed PRs and issues touching the subsystem across `tinker495/JAxtar` and `tinker495/Xtructure`, then inspect hardware verdict comments (`gh pr view <num> --repo <owner/repo> --comments`) on relevant closed or merged PRs:
     ```bash
     gh pr list --repo tinker495/JAxtar --state all --search "<subsystem_or_file>" --limit 20 --json number,state,title,updatedAt
     gh pr list --repo tinker495/Xtructure --state all --search "<subsystem_or_file>" --limit 20 --json number,state,title,updatedAt
     gh issue list --repo tinker495/JAxtar --state all --search "perf" --limit 10 --json number,state,title
     ```
     Tag every cited prior figure with its exact denominator per [`references/evidence-and-mechanisms.md`](references/evidence-and-mechanisms.md).
   - **Offline / shallow fallback:** when GitHub history is unreachable, record `GitHub closed-PR history: unavailable (offline)` in the handoff spec so hardware triage checks for prior rejections before benchmarking.
3. **Audit live registered solvers:** Read `config/algorithm_registry.py::SEARCH_ALGORITHM_CATALOG` directly (rather than assuming a fixed solver list). Trace every registered builder's call path and label it **affected**, **mode-gated** (`look_ahead_pruning`, `pop_ratio < inf`, reverse search, analytic vs neural), or **unaffected** (negative control).
4. **Run the locked CPU smoke and inspect live CLI flags:**
   ```bash
   uv sync --locked --group dev
   JAX_PLATFORMS=cpu uv run --no-sync astar -p n-puzzle-3 -b 16 -m 8192 -w 0.6 -s 1
   uv run --no-sync benchmark --help
   ```

**Done when:** Lock SHAs, scoped local + GitHub history findings (or explicit offline note), denominator-tagged prior figures, and a complete `SEARCH_ALGORITHM_CATALOG` reach matrix are recorded.

## 2. Falsify One Hypothesis and Verify Ownership

1. Scope one PR to **one independently stackable patch** in its owning repository; split unrelated optimizations or cleanups into separate branches and PRs.
2. Verify package layer boundaries ([AGENTS.md](../../../AGENTS.md)) and cross-repository invariant ownership ([CODING_STANDARDS.md](../../../CODING_STANDARDS.md#cross-repository-ownership)), then run `python .github/scripts/check_seam_leaks.py`.
3. Quantify removed work versus compensating cost at named shapes. Evaluate CUDA-Graph hazards under `helpers/jax_compile.py::SEARCH_COMPILER_OPTIONS` (`kCommandBuffer=1` with `CONDITIONAL,WHILE`) using the failure mechanisms in [`references/evidence-and-mechanisms.md`](references/evidence-and-mechanisms.md).
4. Verify edge invariants: active masks, first-winner/tie order, collisions, stale slots, overflow/refill, saturated-heap eviction, empty/full batches, and fallback boundaries (e.g., short-path vs long-path trace recovery). Request separate approval for any search-policy or solution-quality tradeoff.

**Done when:** Owner, `check_seam_leaks.py` pass, removed-vs-added work, CUDA-Graph risks, and applicable edge invariants are verified.

## 3. Collect Honest Local Evidence

1. **CPU equivalence:** Run baseline vs candidate through every affected public solver on identical inputs. Verify solved set, replayed action legality, goal, path cost, generated work, and exact traces/workload counters. Write a local oracle under `runs/` for edge states unreachable in normal search (or when a pre-existing baseline bug blocks a builder) and report exact coverage.
2. **Offline GPU compilation:** Compile the actual public solver step for the target SM with production `SEARCH_COMPILER_OPTIONS`. Record optimized HLO, allocated temporary bytes, final thunk schedule (`kCommandBuffer`, `kConditional`, `kWhile`, `kCopy`, `kCustomKernel`, `kCublasLtMatmul`), and PTX predication/atomics.
3. **Explicit evidence tags:** Label every observation **CPU execution**, **Offline GPU compilation**, or **Physical GPU**. Mark elapsed GPU latency **unmeasured** until measured on physical hardware.

**Done when:** Affected public callers pass equivalence, caller-level HLO/thunk/PTX deltas are logged, and unmeasured GPU latency is explicit.

## 4. Rank and Publish a Triage-Ready Draft PR

1. Assign `[TierN]` per [`references/evidence-and-mechanisms.md`](references/evidence-and-mechanisms.md): use `[Tier2]`–`[Tier4]` for pre-hardware latency hypotheses; reserve `Tier 1` for guaranteed structural resource reductions at a named shape while stating GPU latency separately as `unmeasured`.
2. Open one **Draft** PR per patch in its owning repository (naming its parent branch if stacked). Write the Korean PR body containing a **Triage Handoff Spec**:
   - Tier metric, evidence class, base/parent & `uv.lock` SHAs, and ownership verdict
   - Live history recon findings (related merged/closed PRs reviewed, or `GitHub closed-PR history: unavailable (offline)`)
   - Affected callers, negative-control callers, and boundary/fallback tracks
   - Expected HLO/thunk/CUPTI signature, compensating cost, and CUDA-Graph risks
   - Comparison arms (standalone, parent, stack/LOO) and explicit CLOSE criteria
3. After hardware feedback or merges land, re-run Step 1 history recon and re-rank, update, or close existing drafts against the new lock before opening new candidates; re-read every published PR to confirm URL, draft state, SHAs, tier title, and handoff spec.

**Done when:** Draft PRs are independent, pass static/seam/CPU gates, carry complete Triage Handoff Specs, and match GitHub metadata.
