---
name: jaxtar-gpu-pr-triage
description: Benchmark and classify JAxtar, PuXle, or Xtructure optimization PRs on physical GPU or TPU hardware.
disable-model-invocation: true
---

# Triage and Classify Accelerator Optimization PRs

Adjudicate candidate optimization PRs across the shared **`PuXle → Xtructure → JAxtar` JAX kernel chain** on physical GPU or TPU hardware using a **Phase 1 generality gate**, **isolated 3-repo overlays**, a **bit-identical gate**, **clean telemetry**, and **marginal utility** on top of co-selected winners. Follow each repository's `AGENTS.md` (keep harnesses/overlays/reports in `runs/<study>/`, write GitHub PR bodies and local reports in Korean, preserve protected tests) and `CODING_STANDARDS.md` (package boundaries and cross-repository ownership).

- **Reference:** Read [`references/classification-and-harness.md`](references/classification-and-harness.md) for the KEEP/HOLD/CLOSE matrix, 3-repo isolated overlay & import-hygiene recipe, autotuner/clock/thermal/VRAM/WDDM/compile-cache controls, subsystem-to-track routing guide, and SHA-pinned PR-body rewrite checklist, and [`../jaxtar-gpu-performance/references/evidence-and-mechanisms.md`](../jaxtar-gpu-performance/references/evidence-and-mechanisms.md) §1 for the authoritative **Target Scope & Kernel-Chain Ownership Map**.
- **PR Body Format:** Invoke the active `pr` skill when rewriting triaged PR bodies so post-triage PRs match the local triaging agent's readable format (`## Summary`, `## Evidence`, `## Merge Danger`) instead of retaining raw remote handoff specs.
- **Follow-up:** Load `jaxtar-gpu-performance` to investigate newly exposed bottlenecks across `PuXle`, `Xtructure`, and `JAxtar` or rebaseline open drafts after triage merges.

## 1. Scope Cohort, Generality Gate, Recon History, and Build Overlays

1. **Scope cohort and enforce the Phase 1 Generality Gate (before building overlays or running GPU benchmarks):**
   - Select target optimization PRs across `JAxtar`, `PuXle`, and `Xtructure`; leave unrelated open PRs (docs, CI, non-perf refactors/features) untouched. For a post-merge before/after check, build only `before_main` and `after_main` overlays and stop after Phase 4 (skip GitHub mutations).
   - Inspect every candidate PR's changed file paths (`gh pr view <num> --repo <owner/repo> --json files` or `git diff --name-only`) against the **Target Scope & Kernel-Chain Ownership Map** in [`../jaxtar-gpu-performance/references/evidence-and-mechanisms.md`](../jaxtar-gpu-performance/references/evidence-and-mechanisms.md) §1.
   - If a perf PR is confined to **Opt-in only (Leaf)** paths (`heuristic/*`, `puxle/puzzles/*`, single-puzzle preprocessing, or a single-size/metric branch) and the user did **not** explicitly opt into that puzzle, **fail fast in Phase 1** — classify **CLOSE (unrequested niche specialization)** without spending overlay or GPU budget (or confirm with the user if scope intent is ambiguous).
2. **Pin revisions, check mergeability, and recon touched history:** record `base` SHAs (`JAxtar`, `PuXle`, `Xtructure`), the active runtime JAX version, and each surviving PR's `repo`, `head.sha`, `base.ref`, `mergeable`, and parent branch (compare stacked PRs against their parent branch, never `main`). For `CONFLICTING` PRs, evaluate an exact semantic port on `origin/main` during triage (note rebase required in `## Merge Danger` if KEEP, or cite the conflict alongside disqualifiers if CLOSE). Inspect recent merged/closed PRs and commits touching the candidate paths across all three repositories:
   ```bash
   git log -n 20 --oneline -- <touched_paths>
   ```
   From the JAxtar root, run the shared [PR history tool](../jaxtar-gpu-performance/scripts/pr_history.py) with the cohort's subsystem and exact PR numbers.
   ```bash
   python .agents/skills/jaxtar-gpu-performance/scripts/pr_history.py \
     --topic "$subsystem" --pr "$repo#$number"
   ```
   Review `decision_sources` for prior hardware or scope disqualifiers and `shared_files` for subsuming changes or potential merge-order conflicts. Use relevant prior comparison arms when planning the overlays. Follow the [history report guide](../jaxtar-gpu-performance/references/evidence-and-mechanisms.md#using-pr-history) to interpret coverage and to preserve the source for each decision.
3. **Build isolated 3-repo overlays and reuse harness scaffolding:** keep tracked workspace repositories (`JAxtar/`, `PuXle/`, `Xtructure/`) clean and untouched. Build per-arm overlays under `runs/<study>/overlays/<arm>` extracting all three package trees via `git archive` + temporary local `git init`/`add`/`git apply --3way --index` and `sys.meta_path` import isolation per [`references/classification-and-harness.md`](references/classification-and-harness.md). Reuse verified harness modules (`overlay_utils.py`, `worker.py`, `attribution.py`, `apply_github_actions.py`) from the most recent `runs/pr-perf-review-*/` study when present (updating only manifest/tracks), aggregate `results/gate0/summary.json` across all `<arm>.json` files instead of overwriting earlier arms, and read exact internal symbol signatures before writing new edge oracles.
4. **Route each PR to its live downstream call graph:** inspect `config/algorithm_registry.py::SEARCH_ALGORITHM_CATALOG` and assign each `PuXle`, `Xtructure`, or `JAxtar` PR to its affected tracks, non-neural unmaskers (`int8` or analytic evaluators), negative controls, and boundary/fallback tracks. If a pre-existing baseline bug breaks a full solver builder, isolate and time the exact changed GPU-resident path (or use a static-param wrapper that executes the identical compiled builder) and state the coverage limit explicitly.

**Done when:** Unrelated PRs are excluded, unrequested single-puzzle/size niche PRs are filtered in Phase 1 before benchmarking, 3-repo history is reviewed, overlays pass SHA-256 parity and `check_seam_leaks.py` with clean tracked repos, and every surviving PR has caller-verified tracks.

## 2. Pass Gate 0 (Bit-Identical Equivalence)

1. Run baseline vs candidate (and the combined cross-repo stack) under `--xla_gpu_autotune_level=0` across affected solver modes.
2. Assert **100% bit-identical** `actions`, `steps`, `generated_nodes`, `hashtable_size`, `ht_inserted`, `pq_delete_calls`, `pq_requeued_items`, `solved_cost`, and trace digests against `base`, plus independent CPU solution replay asserting legal transitions and goal reach (`bad_verify == 0`; in weighted search, parent reopening can yield replayed cumulative cost `<=` reported `solved_cost`, so compare `solved_cost` bit-identically against `base`).
3. Use `--xla_gpu_autotune_level=0` (and `jax_default_matmul_precision="highest"`) to separate benign GEMM tie-breaking drift (disappears at level 0) from semantic defects (persists at level 0 → immediate **CLOSE** unless an approved search-policy change).
4. Run a local edge oracle in `runs/<study>/` for states unreachable in normal search (e.g., `PuXle` illegal-action or inverse-transition edges, `Xtructure` bitpack/unpack round-trip, saturated-heap eviction, or collision edges, or `JAxtar` fallback threshold crossings).

**Done when:** Every arm entering speed runs passes Gate 0 with zero mismatches and `bad_verify == 0` (semantic failures immediately classified CLOSE).

## 3. Enforce Clean Telemetry and Run Stage 1 Screening

1. **Enforce exclusive GPU lock and clean idle gate:** guard every GPU runner (`cli.py`, `gate0.py`, `attribution.py`) with an exclusive `fcntl.flock` lockfile (`runs/<study>/.gpu.lock`) and atomic output writes (`os.replace`) so concurrent runs or restart overlaps cannot contaminate timings or truncate JSONL. Gate pre- and post-block via `pynvml`: require `compute_procs == 0`, `dec_util_pct == 0%`, and `thermal_events == 0` (on WSL2 with an active Windows compositor, allow a calibrated steady P8 desktop idle level and disclose it in `REPORT.md`). Abort and discard any contaminated pass and its autotune cache.
2. **Control dominant JAX/WSL2 variance and measurement traps** per [`references/classification-and-harness.md`](references/classification-and-harness.md):
   - **XLA GEMM autotuner drift:** share one `xla_gpu_per_fusion_autotune_cache_dir` across arms (asserting identical `kCublasLtMatmul` thunk counts) OR confirm under `--xla_gpu_autotune_level=0` across `default` and `highest` matmul precision.
   - **WSL2 idle boost-clock ramp, thermal headroom & GPU schedule:** enforce a pre-worker thermal cooldown gate (`--max-temp-c 64` for sustained `B=4096` neural tracks, `72` for lighter tracks) and bound neural sample sizes (`n=5..8`), run a `1.5s` GPU compute warmup immediately before timed blocks (skip mid-pass cooldown pauses), log 10 Hz NVML telemetry (`thermal_events == 0`, `max_dec_pct == 0`, `clock_cv <= 1.0%` or locked `clock_mae < 2.5%`), and honor any user GPU cutoff via `--stop-at HH:MM` (completing non-GPU prep under `CUDA_VISIBLE_DEVICES=""`).
   - **Peak VRAM, WDDM pacing, & cold-compile isolation:** measure Peak VRAM in a spin-free (or `<1 MiB` spin) pass paired with `compiled.memory_analysis()` (adjudicating AQT INT8 VRAM via `memory_analysis()` plus analytic spin-free Peak to avoid `±1 MiB` BFC jitter), check `CB_ON` HLO/thunk identity on unexpected untouched-guardrail deltas (`±2–5%` WSL2 WDDM process jitter), and keep `smoke` compilation caches separate from timed cold-compile (`p0`) caches.
3. **Run counterbalanced passes** (`AB/BA` 2-pass screen, `ABBA` 4-pass confirm; compile and warmup outside timing; `jax.block_until_ready` inside timing) on affected tracks + guardrail subsets. Compute per-ID medians, paired **95% bootstrap CI** of `Base/Arm`, Peak VRAM, and cold JIT compile time.
4. **Filter candidates cleanly:** drop standalone latency regressions (`CI upper < 1.000`) and latency-neutral candidates lacking a verified Peak VRAM or JIT compile-time improvement. Retain both reproducible latency winners (`CI lower > 1.000`) and latency-neutral candidates with a verified significant Peak VRAM or compile-time reduction (`CI` spans `1.000` with zero regression) for Phase 4.

**Done when:** Surviving candidates have clean-telemetry, counterbalanced, caller-verified standalone CIs, spin-free Peak VRAM readings, and unbiased cold compile-time readings.

## 4. Verify Marginal Utility, Guardrails, and Attribution

1. Build the provisional winner stack (including cross-repo `PuXle`/`Xtructure`/`JAxtar` combinations) via the isolated 3-way overlay recipe and re-pass Gate 0.
2. **Measure marginal utility:** run **leave-one-out (`stack - X`)** on core winners (keep a PR whose removal regresses an affected mode or resource metric) and **add-on (`stack + Y`)** on borderline or resource-only candidates (close subsumed or interfering patches). Re-run marginal (`~±1–2%`) latency candidates under identical settings to detect **sign-flip noise** (sign flip → CLOSE unless backed by a verified independent Peak VRAM or compile-time win).
3. **Run full guardrails** across large batches, heavy puzzles, refill-stress modes (`expansion_margin`), deferred/bidirectional/iterative-deepening/beam variants, and fallback boundaries on the final stack.
4. **Capture causal attribution:** `CB_ON` `*.thunk_sequence.txt`, `*after_optimizations.txt`, and `compiled.memory_analysis()` (`kCommandBuffer`, `kConditional`, `kWhile`, `kCopy`, `kCustomKernel`, `kCublasLtMatmul`, `temp_size_in_bytes`, `output_size_in_bytes`), plus `CB_OFF` CUPTI device kernel counts and durations per stage.

**Done when:** Final stack passes Gate 0, LOO/add-on marginal checks, full guardrails, and `CB_ON`/`CB_OFF` causal attribution.

## 5. Classify and Execute SHA-Pinned GitHub Disposition (PR Body Rewrite)

1. Apply the KEEP/HOLD/CLOSE matrix in [`references/classification-and-harness.md`](references/classification-and-harness.md) and ownership checks in `CODING_STANDARDS.md` (`python .github/scripts/check_seam_leaks.py`). Close neutral simplifying diffs on the performance bar and note they may reopen separately as non-perf cleanup.
2. **SHA-pinned pre-mutation check:** immediately before any GitHub write, re-fetch every target PR across `JAxtar`, `PuXle`, and `Xtructure` and assert `state == "open"` AND `head.sha == benchmarked_sha`. On any SHA drift, **HOLD as Draft** until the new HEAD is verified.
3. **Rewrite the PR body completely in the active `pr` skill format** (`gh pr edit <num> -R <repo> --body-file <file>`, replacing the remote-authored draft body instead of appending a triage comment, while preserving the PR title). Write in concise **Korean** following `## Summary` (diff-sketch / call-tree / diagram + verdict), `## Evidence` (Before/After hardware ABBA table, spin-free VRAM, cold compile when relevant, clock CV/th, active JAX version, Gate 0 status, HLO/CUPTI or TPU attribution, stack LOO finding), and `## Merge Danger` (`Door`, `Blast Radius`, and merge-order rebase or chained `@main` `uv.lock` refresh notes for overlapping or cross-repo KEEP PRs). Exclude all local `runs/` and `/home/` paths from PR bodies.
4. Mark KEEP drafts Ready for Review (`gh pr ready`, when requested) and close CLOSE PRs (`gh pr close`). Re-query final GitHub states, confirm tracked repos stay clean (`git status --short`), and save `runs/<study>/REPORT.md` + `summary.json`.

**Done when:** Every in-scope PR has a SHA-pinned rewritten `pr`-format body and disposition (or HOLD on SHA drift), PR titles remain intact, unrelated PRs remain untouched, tracked repos are clean, and local `REPORT.md` is saved.
