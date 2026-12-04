---
name: jaxtar-gpu-pr-triage
description: Use when evaluating open JAxtar or Xtructure optimization PRs on a physical CUDA GPU to classify KEEP (ready for review) vs CLOSE, running isolated multi-PR ablations or post-merge before/after checks, or posting hardware verdicts to GitHub.
---

# Triage and Classify GPU Optimization PRs

Adjudicate optimization PRs on physical CUDA hardware using **isolated overlays**, a **bit-identical gate**, **clean telemetry**, and **marginal utility** on top of co-selected winners. Promote only reproducible hardware wins to Ready for Review; close regressions, noise, and subsumed patches with measured evidence. Follow `AGENTS.md` (store harnesses/overlays/reports in `runs/<study>/`, write GitHub comments and local reports in Korean, preserve protected tests) and `CODING_STANDARDS.md` (ownership/layer audit).

- **Paired skill:** To investigate new bottlenecks, draft follow-up PRs, or rebaseline offline hypotheses after triage, **load `jaxtar-gpu-performance`**.
- **Reference:** Read [`references/classification-and-harness.md`](references/classification-and-harness.md) for the KEEP/HOLD/CLOSE matrix, overlay/import-hygiene recipe, autotuner/clock controls, caller-routing table, and SHA-pinned GitHub checklist.

```dot
digraph triage {
  "In perf cohort?" -> "Skip (untouched)" [label="no"];
  "In perf cohort?" -> "Gate 0 bit-identical?" [label="yes"];
  "Gate 0 bit-identical?" -> "CLOSE" [label="no"];
  "Gate 0 bit-identical?" -> "Clean idle GPU?" [label="yes"];
  "Clean idle GPU?" -> "Abort & re-run" [label="no"];
  "Clean idle GPU?" -> "Caller win (CI95>1, no flip)?" [label="yes"];
  "Caller win (CI95>1, no flip)?" -> "CLOSE" [label="no"];
  "Caller win (CI95>1, no flip)?" -> "Marginal win + guardrails?" [label="yes"];
  "Marginal win + guardrails?" -> "CLOSE" [label="no"];
  "Marginal win + guardrails?" -> "HEAD SHA same?" [label="yes"];
  "HEAD SHA same?" -> "HOLD Draft" [label="no"];
  "HEAD SHA same?" -> "KEEP (Ready)" [label="yes"];
}
```

## 1. Scope Cohort and Build Isolated Overlays

1. Restrict scope strictly to the target optimization PRs; leave unrelated open PRs (docs, CI, non-perf refactors) untouched. For a **post-merge before/after check**, build only `before_main` and `after_main` overlays and skip GitHub mutations in Phase 5.
2. Record `base` SHAs (`JAxtar`, `Xtructure`, `PuXle`) and each PR's `head.sha`, `base.ref`, and **parent branch** (stacked PRs compare against their parent, never `main`).
3. Preserve tracked repos untouched (safe with uncommitted WIP). Build per-arm **isolated overlays** under `runs/<study>/overlays/<arm>` via `git archive` + `git apply --3way` (verified via `diff -rq`). In the worker, purge cached `sys.modules` and editable `sys.meta_path` finders, prepend the overlay to `sys.path[0]`, and assert imported `__file__` + SHA-256.
4. Route every PR to its **actual call graph**: affected tracks, non-neural unmaskers (`int8` or analytic evaluators), negative controls (uncalled paths), and boundary/fallback inputs (`pop_ratio=0.1`, `B=10,000`, `Cube`, `>= 64` long paths). If a pre-existing `main` bug breaks a builder, isolate and time the exact changed GPU-resident path directly and state the limitation.

**Done when:** Cohort excludes unrelated PRs, overlays match target SHAs with clean tracked repos, and every PR has caller-verified tracks.

## 2. Pass Gate 0 (Bit-Identical Equivalence)

1. Run baseline vs candidate (and combined stack) under `--xla_gpu_autotune_level=0` across affected solver modes.
2. Assert **100% bit-identical** `actions`, `steps`, `generated_nodes`, `hashtable_size`, `ht_inserted`, `pq_delete_calls`, `pq_requeued_items`, and CPU replay (`bad_verify == 0`).
3. Use `autotune_level=0` to distinguish benign GEMM tie-breaking drift (disappears at level 0) from semantic defects (persists at level 0 → immediate **CLOSE** unless an approved search-policy change).
4. Run a local oracle in `runs/<study>/` for edge paths unreachable in normal search (e.g., saturated-heap eviction).

**Done when:** Every arm entering speed runs passes Gate 0 with `bad_verify == 0` (semantic failures immediately classified CLOSE).

## 3. Enforce Clean Telemetry and Run Stage 1 Screening

1. Verify idle GPU (`DEC = 0%`, host `GPU-Util ~ 0%`, zero unrelated compute jobs). If host load appears mid-run (e.g., Discord/Remote Desktop `GPU-Util > 5%`), **abort and discard contaminated passes**.
2. Control both dominant JAX/WSL2 variance sources:
   - **XLA GEMM autotuner drift (`±7%` bimodal noise):** Share one `xla_gpu_per_fusion_autotune_cache_dir` across arms (identical `kCublasLtMatmul` count) OR confirm with `--xla_gpu_autotune_level=0` across `default` and `highest` matmul precision.
   - **WSL2 boost-clock ramp (`210 MHz` `r0` spikes):** Run a `1.5s` GPU boost warmup before timed blocks (skip idle cooldowns that drop boost clocks) and log NVML telemetry (`thermal_events == 0`, `clock_cv <= 1.0%` or locked `clock_mae < 2.5%`).
3. Run counterbalanced passes (`AB/BA` 2-pass screen, 4-pass confirm; compile outside timing; `jax.block_until_ready` inside timing) on per-PR affected tracks + guardrail subsets. Compute per-ID medians and paired **95% bootstrap CI** of `Base/Arm`; drop clear standalone regressions and neutrals immediately.

**Done when:** Surviving candidates have clean-telemetry, counterbalanced, caller-verified standalone CIs and peak VRAM readings.

## 4. Verify Marginal Utility, Guardrails, and Attribution

1. Build the provisional winner stack via 3-way overlay merge and re-pass Gate 0.
2. Measure **marginal utility**: run **leave-one-out (`stack - X`)** on core winners (keep a PR whose removal regresses a key mode like `pop_ratio=0.1` or `int8_cube`) and **add-on (`stack + Y`)** on borderline candidates (close subsumed or interfering patches). Re-run `±1%` candidates under identical settings to expose **sign-flip noise** (`+1.0%` vs `-0.98%` → CLOSE).
3. Run full guardrails (`B=10,000`, `Cube`, `pop_ratio=0.1`, `A*-D`, `bi_*`, `id_*`, long-path fallback) on the final stack.
4. Capture **causal attribution**: `CB_ON` XLA HLO/Thunk counts (`kConditional`, `kWhile`, `kCopy`, `kCustomKernel`, `kCublasLtMatmul`, eliminated sentinel broadcasts) and `CB_OFF` CUPTI device kernel counts/ms per stage.

**Done when:** Final stack passes Gate 0, LOO/add-on checks, full guardrails, and HLO/CUPTI causal attribution.

## 5. Classify and Execute SHA-Pinned GitHub Disposition

1. Apply [`references/classification-and-harness.md`](references/classification-and-harness.md) KEEP/HOLD/CLOSE rules and `CODING_STANDARDS.md` ownership checks. For neutral simplifying diffs, still CLOSE on the perf bar and note they may reopen separately as non-perf cleanup.
2. **SHA-pinned pre-mutation check:** Immediately before any GitHub write, re-fetch every target PR and assert `state == "open"` AND `head.sha == benchmarked_sha`. If `head.sha` changed, **HOLD as Draft** until the new HEAD is verified.
3. Post **Korean** evidence comments with concrete tables (track, base→arm, Δ%, 95% CI, VRAM, clock CV/MAE, equivalence, HLO/CUPTI attribution, and rebase notes for overlapping KEEP files). Keep local `runs/` paths out of GitHub comments.
4. Mark KEEP drafts Ready for Review (when requested) and close CLOSE PRs. Re-verify final GitHub states, confirm tracked repos stay clean, and save `runs/<study>/REPORT.md` + `summary.json`.

**Done when:** Every in-scope PR has a SHA-pinned disposition (or HOLD on SHA drift), unrelated PRs are untouched, tracked repos are clean, and local `REPORT.md` is saved.

## Red Flags — STOP and Re-run / Hold

| Excuse | Required Fix |
|---|---|
| "Host `GPU-Util 14%` cancels in A/B / add cooldowns" | Host load poisons base + autotuner; abort & discard. Skip cooldowns—run `1.5s` boost warmup instead. |
| "`ht_inserted` drifted 12 nodes—probably benign noise" | Re-run Gate 0 at `--xla_gpu_autotune_level=0` to distinguish GEMM tie-breaking from a bug. |
| "`chunked_masked_eval` +0.2% on eager A* / stacked PR vs `main`" | Route to actual callers (`astar_d(la=True)`, `bi_astar_d`, `id_astar`); compare stacked PRs against their parent branch. |
| "Standalone +1.3% → KEEP even if `B+D` is -0.2% vs `B`" | Zero/negative marginal utility on winning stack → CLOSE as subsumed/interfering. |
| "New commit pushed after bench—mark Ready anyway" | SHA drift invalidates results; HOLD as Draft until new HEAD is verified. |
| "`git stash` in `JAxtar/` / touch docs PR / English comment with `runs/`" | Use `runs/` overlays with `meta_path` purging; skip non-perf PRs; post Korean comments with zero `runs/` paths. |
