---
name: jaxtar-gpu-pr-triage
description: Benchmark and classify JAxtar, PuXle, or Xtructure optimization PRs on physical GPU or TPU hardware.
disable-model-invocation: true
---

# Triage and Classify Accelerator Optimization PRs

Adjudicate candidate optimization PRs across the shared **`PuXle → Xtructure → JAxtar` JAX kernel chain** on physical GPU or TPU hardware using **parallel non-GPU subagent orchestration**, an **early-elimination funnel** (Generality & Ownership → Gate 0 → fast `CB_ON` structural/VRAM screen → Stage 1 hard cut), **isolated 3-repo overlays**, **clean telemetry**, and **marginal utility** on surviving finalists only. Follow each repository's `AGENTS.md` (keep harnesses/overlays/reports in `runs/<study>/`, write GitHub PR bodies and local reports in Korean, preserve protected tests) and `CODING_STANDARDS.md` (package boundaries and cross-repository ownership).

- Use the [10K benchmark workload](../jaxtar-gpu-performance/references/evidence-and-mechanisms.md#benchmark-workload) for primary comparisons. Check the effective settings and sample IDs before pairing results across arms.
- Preserve the caller classification from [Search kernel discovery](../jaxtar-gpu-performance/references/evidence-and-mechanisms.md#search-kernel-discovery) through the final report. A KEEP for setup or recovery belongs under that phase and contributes only to the corresponding operation total.
- **Reference:** Read [`references/classification-and-harness.md`](references/classification-and-harness.md) for the KEEP/HOLD/CLOSE matrix, the **Early-Elimination Funnel & Parallel Orchestration Matrix** (§2), 3-repo isolated overlay & import-hygiene recipe (§3), autotuner/clock/thermal/VRAM/WDDM/compile-cache controls (§4), subsystem-to-track routing guide (§5), and SHA-pinned PR-body rewrite checklist (§6), and [`../jaxtar-gpu-performance/references/evidence-and-mechanisms.md`](../jaxtar-gpu-performance/references/evidence-and-mechanisms.md) §1 for the authoritative **Target Scope & Kernel-Chain Ownership Map**.
- **Reachability Helper:** Run [`scripts/solver_reachability.py`](scripts/solver_reachability.py) (`--modified-files <paths...>`, pure AST, `<0.2s`, no GPU) to map modified files to `affected_solvers` vs `unaffected_solvers` across `SEARCH_ALGORITHM_CATALOG`.
- **PR Body Format:** Invoke the active `pr` skill when rewriting triaged PR bodies so post-triage PRs match the local triaging agent's readable format (`## Summary`, `## Evidence`, `## Merge Danger`) instead of retaining raw remote handoff specs.
- **Follow-up:** Load `jaxtar-gpu-performance` to investigate newly exposed bottlenecks across `PuXle`, `Xtructure`, and `JAxtar` or rebaseline open drafts after triage merges.

## 1. Parallel Phase 1 Recon, Gate E0 (Generality & Ownership), and Standalone Overlays

1. **Fan out read-only Phase 1 work to parallel subagents before touching the GPU:**
   - **Subagent A (`research` — Cohort, Gate E0 & History Recon):** fetch all candidate PRs across `JAxtar`, `PuXle`, and `Xtructure` (`repo`, `head.sha`, `base.ref`, `mergeable`, CI checks, changed files), leave unrelated open PRs untouched, identify any **chained upstream-seam + downstream-`JAxtar` PR pairs** (`Depends on: <owner/repo>#<num>`), enforce **Gate E0 (Generality Gate)** against [`../jaxtar-gpu-performance/references/evidence-and-mechanisms.md`](../jaxtar-gpu-performance/references/evidence-and-mechanisms.md) §1 (fail-fast **CLOSE** on unrequested leaf/single-puzzle/single-size PRs before building overlays), inspect `git log -n 20 --oneline -- <touched_paths>`, and run [`../jaxtar-gpu-performance/scripts/pr_history.py`](../jaxtar-gpu-performance/scripts/pr_history.py) (`--topic "$subsystem" --pr "owner/repo#$number"`, e.g., `tinker495/Xtructure#119`) per subsystem.
   - **Subagent B (`research` — Ownership, Reachability & Oracle Routing):** audit every surviving diff against `CODING_STANDARDS.md` **and** `CONTEXT.md` behavioral seams (static `check_seam_leaks.py` alone does not catch `xnp.update_on_condition` or packed `Stack`/`Queue`/`HashTable` layout bypasses). Fail-fast **CLOSE at Gate E0** (0 GPU) any unambiguous ownership `VIOLATION` that has a clear owning-repo seam alternative (documenting the compliant push-down seam pair in the PR body); advance only ownership-clean or genuinely ambiguous diffs. Run [`scripts/solver_reachability.py`](scripts/solver_reachability.py) on surviving touched files to route affected tracks/unmaskers/negative controls, and extract exact internal symbol signatures for Gate 0 edge oracles.
   - **Main agent (concurrently):** record pinned `base` SHAs (`JAxtar`, `PuXle`, `Xtructure`) and active JAX version, reuse verified harness modules (`overlay_utils.py`, `worker.py`, `attribution.py`, `apply_github_actions.py`) from the latest `runs/pr-perf-review-*/` study, and build **standalone overlays** (`base` + each Gate-E0-surviving independent PR) plus **coupled 2-repo overlays** (`base` + upstream seam PR + dependent downstream `JAxtar` compression PR; defer multi-winner stack overlays until Phase 4 finalists emerge) in parallel via `ProcessPoolExecutor` per [`references/classification-and-harness.md`](references/classification-and-harness.md) §3. For `CONFLICTING` PRs, evaluate an exact semantic port on `origin/main` (compare stacked PRs against their parent branch).
2. **Post-merge shortcut:** for a post-merge before/after check, build only `before_main` and `after_main` overlays and stop after Phase 5 (skip GitHub mutations).

**Done when:** Gate E0 niche and unambiguous ownership-violation PRs are filtered before overlay builds, 3-repo history and ownership audits are complete, standalone/coupled-pair overlays pass SHA-256 parity and `check_seam_leaks.py` with clean tracked repos, and every surviving PR has reachability-verified tracks.

## 2. Pass Gate 0 (Bit-Identical Equivalence) ‖ Draft PR Body Skeletons

1. Run baseline vs each standalone candidate under `--xla_gpu_autotune_level=0` and `jax_default_matmul_precision="highest"` (oracle-first + `jax.jit(jax.vmap(...))` mask sweeps). Aggregate `results/gate0/summary.json` across all `<arm>.json` files.
2. Assert **100% bit-identical** `actions`, `steps`, `generated_nodes`, `hashtable_size`, `ht_inserted`, `pq_delete_calls`, `pq_requeued_items`, `solved_cost`, and trace digests against `base`, plus independent CPU solution replay (`bad_verify == 0`; in weighted search, parent reopening can yield replayed cost `<=` reported `solved_cost`, so compare `solved_cost` bit-identically against `base`). Immediately **CLOSE** any persistent semantic mismatch or edge-oracle failure.
3. **Overlap non-GPU work while Gate 0 runs:** spawn a non-GPU subagent (or run under `CUDA_VISIBLE_DEVICES=""`) to write `ownership_audit.md` and draft static Korean `pr`-format body skeletons (`## Summary` diff-sketches, scope, `## Merge Danger`) for every PR in the cohort.

**Done when:** Every surviving standalone arm passes Gate 0 with zero mismatches (`bad_verify == 0`) and static PR body skeletons exist.

## 3. Screen the measured phase at Gate 1

Choose the [Gate 1 route](references/classification-and-harness.md#gate-1-by-measured-phase) for each Gate 0 survivor. Name the operation, its timing boundaries, and the work covered by the compiled program before comparing HLO. For example, unchanged solver HLO can serve as a control when the change speeds up path reconstruction.

Collect `CB_ON` attribution for 1–2 affected configurations before Stage 1 timing. Record `*.thunk_sequence.txt`, normalized `*after_optimizations.txt` SHA-256, `compiled.memory_analysis()`, and spin-free `peak_bytes_in_use` where applicable. Point `--xla_dump_to` at a temporary directory and delete raw dumps after extracting metrics unless `--keep-dumps` is set. Static comparisons can run while host video decode clears.

**Done when:** Each survivor has a primary metric, supporting observations, and an explicit route to Immediate CLOSE, Fast-Track, or full Stage 1.

## 4. Enforce Clean Telemetry and Run Stage 1 Screening (`AB/BA`) — Hard Early Cut

Follow the [paired measurement plan](references/classification-and-harness.md#paired-measurements) for screening, confirmation, guardrails, and stack comparisons. Check completeness before computing a ratio or applying a timing verdict.

1. **Enforce exclusive GPU lock and clean idle gate:** guard every GPU runner (`cli.py`, `gate0.py`, `attribution.py`) with an exclusive `fcntl.flock` lockfile (`runs/<study>/.gpu.lock`) and atomic output writes (`os.replace`). Gate pre- and post-block via `pynvml`: require `compute_procs == 0`, `dec_util_pct == 0%`, and `thermal_events == 0` (disclose calibrated WSL2 P8 compositor idle in `REPORT.md`). Honor any user GPU cutoff via `--stop-at HH:MM`.
2. **Control dominant JAX/WSL2 variance** per [`references/classification-and-harness.md`](references/classification-and-harness.md) §4: autotune level/cache discipline, thermal cooldown gate (`--max-temp-c 56..58` for sustained neural tracks; `72` lighter), `1.5s` pre-pass compute spin, spin-free Peak VRAM + `memory_analysis()`, and isolated `smoke` vs cold-compile caches.
3. **Apply the Stage 1 cut to the declared primary phase and check guardrails for regressions.**
   - Clean-telemetry regression (`CI upper < 1.000`, `clock_cv <= 1.0%`, `dec == 0%`) → **Immediate CLOSE** (permit a single 1-track recheck only if `clock_cv > 1.0%` or `|Δ%| < 1.5%` on a WDDM-jitter-prone track).
   - Latency-neutral across all target tracks (`CI` spans `1.000`) **without** a Gate 1 Peak VRAM or cold-compile win → **Immediate CLOSE**.
   - Single-track `+0.5–2.5%` borderline survivor with weak/negative Gate 1 delta → run **one immediate 2-arm 4-pass sign-flip check on that track** before expanding to full Phase 4 (sign flip or neutral → **CLOSE**).
4. **Overlap non-GPU work while Stage 1 runs:** finalize Korean CLOSE PR bodies for all Gate E0/0/1 eliminations and prepare `apply_github_actions.py`.

**Done when:** Only genuine latency winners (or verified Gate 1 VRAM/compile winners with zero regression) advance to Phase 4, and early-CLOSE PR bodies are complete.

## 5. Verify Finalists: Winner Stack, Verdict-Gated `CB_OFF` CUPTI, and Reachability-Pruned Guardrails

1. **Confirm finalists first & short-circuit `CB_OFF` CUPTI:** run counterbalanced 4-pass `ABBA` confirmation on surviving finalists, and **gate `CB_OFF` CUPTI programmatically on Part A's verdict** — automatically skip CUPTI for any finalist that sign-flips or turns neutral in 4-pass `ABBA` (capture `CB_OFF` CUPTI only on confirmed KEEP candidates and genuinely disputed anomalies, never on PRs eliminated at Gate E0–Part A). For weak borderline add-ons (`|Δ%| < 1%` or negligible CUPTI delta), run their **standalone affected guardrails before building an `addon_*` overlay** so standalone regressions close immediately at zero stack cost.
2. **Build winner stack & verify marginal utility:** build `stack_win` (and `loo_<w>` / `addon_<a>` overlays only when `>= 2` winners or a guardrail-clean borderline add-on exists) via the isolated 3-way overlay recipe and re-pass **reachability-scoped Gate 0** (`union(member_oracles + affected_solvers)` + 1 untouched sanity solver instead of re-running rejected PRs' private oracles). Run **leave-one-out (`stack - X`)** when `>= 2` winners coexist (when `len(winners) == 1`, skip redundant multi-track LOO re-runs of already-confirmed 4-pass tracks; run at most 1 independent repro check if not yet reproduced), and **add-on (`stack + Y`)** only for guardrail-clean borderline/resource finalists.
3. **Run reachability-pruned guardrails** using [`scripts/solver_reachability.py`](scripts/solver_reachability.py) on `stack_win`'s modified files:
   - **Untouched solver families** (`unaffected_solvers`): verify Gate 0 + static reachability proof (skip redundant 4-pass wall-clock runs).
   - **Touched-file / untouched-branch controls** (e.g., `is_fixed=False`): use `CB_ON` HLO/thunk/memory equality only within the [Gate 1 scope](references/classification-and-harness.md#gate-1-by-measured-phase). Measure affected host work separately.
   - **Touched active paths & boundary modes** (`affected_solvers`, refill stress, fallback boundaries, `terminate_on_first=0`): run full 4-pass `ABBA` guardrails.
4. **Overlap non-GPU work while Phase 4 runs:** finalize Stage 1 CLOSE PR bodies, draft `REPORT.md`, and run `tools/seam_leak_guard.py`.

**Done when:** Final stack passes reachability-scoped Gate 0, confirmation/LOO, verdict-gated `CB_OFF` CUPTI attribution, and reachability-pruned guardrails.

## 6. Classify and Execute SHA-Pinned GitHub Disposition (PR Body Rewrite)

1. Apply the KEEP/HOLD/CLOSE matrix in [`references/classification-and-harness.md`](references/classification-and-harness.md) §1 and ownership checks in `CODING_STANDARDS.md` (`python .github/scripts/check_seam_leaks.py`). Close neutral simplifying diffs on the performance bar and note they may reopen separately as non-perf cleanup.
2. **SHA-pinned pre-mutation check (bounded parallel Phase A):** re-fetch every target PR and out-of-scope snapshot across `JAxtar`, `PuXle`, and `Xtructure` (`ThreadPoolExecutor(max_workers=4)`), assert `state == "open"` AND `head.sha == benchmarked_sha`, and abort on any placeholder/path leak. On any SHA drift, **HOLD as Draft**.
3. **Rewrite PR bodies completely in Korean (`pr` skill format):** replace every target PR body (`gh pr edit --body-file` or `urllib.request` fallback, preserving titles, zero separate triage comments, zero `runs/` or `/home/` paths), mark KEEP drafts Ready for Review (for KEEP chained upstream-seam + downstream-`JAxtar` pairs, mark both Ready and specify the chained merge + `@main` `uv.lock` refresh order in `## Merge Danger`), and close CLOSE PRs per [`references/classification-and-harness.md`](references/classification-and-harness.md) §6.
4. Re-query final GitHub states, verify all out-of-scope PRs stayed untouched, confirm tracked repos are clean (`git status --short`), and save `runs/<study>/REPORT.md` + `summary.json`.

**Done when:** Every in-scope PR has a SHA-pinned rewritten `pr`-format body and disposition (or HOLD on SHA drift), PR titles remain intact, unrelated PRs remain untouched, tracked repos are clean, and local `REPORT.md` is saved.
