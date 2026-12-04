---
name: jaxtar-gpu-pr-triage
description: Benchmark and classify JAxtar or Xtructure optimization PRs on a physical CUDA GPU.
disable-model-invocation: true
---

# Triage and Classify GPU Optimization PRs

Adjudicate candidate optimization PRs on physical CUDA hardware using **isolated overlays**, a **bit-identical gate**, **clean telemetry**, and **marginal utility** on top of co-selected winners. Follow [AGENTS.md](../../../AGENTS.md) (keep harnesses/overlays/reports in `runs/<study>/`, write GitHub comments and local reports in Korean, preserve protected tests) and [CODING_STANDARDS.md](../../../CODING_STANDARDS.md) (package boundaries and cross-repository ownership).

- **Reference:** Read [`references/classification-and-harness.md`](references/classification-and-harness.md) for the KEEP/HOLD/CLOSE matrix, isolated overlay & import-hygiene recipe, autotuner/clock controls, track routing guide, and SHA-pinned GitHub checklist.
- **Follow-up:** Load `jaxtar-gpu-performance` to investigate newly exposed bottlenecks or rebaseline open drafts after triage merges.

## 1. Scope Cohort, Recon History, and Build Isolated Overlays

1. **Scope strictly to target optimization PRs:** leave unrelated open PRs (docs, CI, non-perf refactors) untouched. For a post-merge before/after check, build only `before_main` and `after_main` overlays and stop after Phase 4 (skip GitHub mutations).
2. **Pin revisions and recon touched history:** record `base` SHAs (`JAxtar`, `Xtructure`, `PuXle`) and each candidate PR's `head.sha`, `base.ref`, and parent branch (compare stacked PRs against their parent branch, never `main`). Inspect recent merged/closed PRs and commits touching the candidate paths:
   ```bash
   git log -n 20 --oneline -- <touched_paths>
   gh pr list --repo tinker495/JAxtar --state all --search "<subsystem_or_file>" --limit 20 --json number,state,title,updatedAt
   gh pr list --repo tinker495/Xtructure --state all --search "<subsystem_or_file>" --limit 20 --json number,state,title,updatedAt
   ```
   Use these findings to detect previously falsified mechanisms, recently merged patches that subsume a candidate, and overlapping file edits that need merge-order rebase notes.
3. **Build isolated overlays:** keep tracked workspace repositories clean and untouched. Build per-arm overlays under `runs/<study>/overlays/<arm>` using the `git archive` + temporary local `git init`/`add`/`git apply --3way --index` recipe and `sys.meta_path` import isolation in [`references/classification-and-harness.md`](references/classification-and-harness.md).
4. **Route each PR to its live call graph:** inspect `config/algorithm_registry.py::SEARCH_ALGORITHM_CATALOG` and assign each PR to its affected tracks, non-neural unmaskers (`int8` or analytic evaluators), negative controls, and boundary/fallback tracks. If a pre-existing baseline bug breaks a full solver builder, isolate and time the exact changed GPU-resident path directly and state the coverage limit explicitly.

**Done when:** Unrelated PRs are excluded, touched-subsystem history is reviewed, overlays pass parity/SHA-256 verification with clean tracked repos, and every PR has caller-verified tracks.

## 2. Pass Gate 0 (Bit-Identical Equivalence)

1. Run baseline vs candidate (and the combined stack) under `--xla_gpu_autotune_level=0` across affected solver modes.
2. Assert **100% bit-identical** `actions`, `steps`, `generated_nodes`, `hashtable_size`, `ht_inserted`, `pq_delete_calls`, `pq_requeued_items`, and CPU solution replay (`bad_verify == 0`).
3. Use `--xla_gpu_autotune_level=0` to separate benign GEMM tie-breaking drift (disappears at level 0) from semantic defects (persists at level 0 → immediate **CLOSE** unless an approved search-policy change).
4. Run a local edge oracle in `runs/<study>/` for states unreachable in normal search (e.g., saturated-heap eviction or fallback threshold crossings).

**Done when:** Every arm entering speed runs passes Gate 0 with `bad_verify == 0` (semantic failures immediately classified CLOSE).

## 3. Enforce Clean Telemetry and Run Stage 1 Screening

1. **Verify idle GPU:** require `DEC = 0%`, host `GPU-Util ~ 0%`, and zero unrelated GPU jobs before and after each block. If host contention appears mid-run (`GPU-Util > 5%` or `DEC > 0%`), abort and discard the contaminated pass and its autotune cache.
2. **Control dominant JAX/WSL2 variance sources** per [`references/classification-and-harness.md`](references/classification-and-harness.md):
   - **XLA GEMM autotuner drift:** share one `xla_gpu_per_fusion_autotune_cache_dir` across arms (asserting identical `kCublasLtMatmul` thunk counts) OR confirm under `--xla_gpu_autotune_level=0` across `default` and `highest` matmul precision.
   - **WSL2 idle boost-clock ramp:** run a `1.5s` GPU compute warmup immediately before timed blocks (avoid idle cooldown pauses) and log NVML telemetry (`thermal_events == 0`, `clock_cv <= 1.0%` or locked `clock_mae < 2.5%`).
3. **Run counterbalanced passes** (`AB/BA` 2-pass screen, `ABBA/BAAB` 4-pass confirm; compile and warmup outside timing; `jax.block_until_ready` inside timing) on affected tracks + guardrail subsets. Compute per-ID medians, paired **95% bootstrap CI** of `Base/Arm`, Peak VRAM, and JIT compile time.
4. **Filter candidates cleanly:** drop standalone latency regressions (`CI upper < 1.000`) and latency-neutral candidates lacking a verified Peak VRAM or JIT compile-time improvement. Retain both reproducible latency winners (`CI lower > 1.000`) and latency-neutral candidates with a verified significant VRAM or compile-time reduction (`CI` spans `1.000` with zero regression) for Phase 4.

**Done when:** Surviving candidates have clean-telemetry, counterbalanced, caller-verified standalone CIs, Peak VRAM, and compile-time readings.

## 4. Verify Marginal Utility, Guardrails, and Attribution

1. Build the provisional winner stack via the isolated 3-way overlay recipe and re-pass Gate 0.
2. **Measure marginal utility:** run **leave-one-out (`stack - X`)** on core winners (keep a PR whose removal regresses an affected mode or resource metric) and **add-on (`stack + Y`)** on borderline or resource-only candidates (close subsumed or interfering patches). Re-run marginal (`~±1%`) latency candidates under identical settings to detect **sign-flip noise** (sign flip → CLOSE unless backed by a verified independent VRAM/compile win).
3. **Run full guardrails** across large batches, heavy puzzles, refill-stress modes (`pop_ratio`), deferred/bidirectional/iterative-deepening variants, and fallback boundaries on the final stack.
4. **Capture causal attribution:** `CB_ON` XLA HLO/Thunk counts (`kConditional`, `kWhile`, `kCopy`, `kCustomKernel`, `kCublasLtMatmul`) and `CB_OFF` CUPTI device kernel counts and durations per stage.

**Done when:** Final stack passes Gate 0, LOO/add-on marginal checks, full guardrails, and HLO/CUPTI causal attribution.

## 5. Classify and Execute SHA-Pinned GitHub Disposition

1. Apply the KEEP/HOLD/CLOSE matrix in [`references/classification-and-harness.md`](references/classification-and-harness.md) and ownership checks in [CODING_STANDARDS.md](../../../CODING_STANDARDS.md) (`python .github/scripts/check_seam_leaks.py`). Close neutral simplifying diffs on the performance bar and note they may reopen separately as non-perf cleanup.
2. **SHA-pinned pre-mutation check:** immediately before any GitHub write, re-fetch every target PR and assert `state == "open"` AND `head.sha == benchmarked_sha`. On any SHA drift, **HOLD as Draft** until the new HEAD is verified.
3. Post **Korean** evidence comments with concrete tables (track, base→arm, Δ%, 95% CI, VRAM, compile time when relevant, clock CV/MAE, Gate 0 status, HLO/CUPTI attribution, marginal finding, and merge-order rebase notes for overlapping KEEP files). Exclude all local `runs/` paths from GitHub comments.
4. Mark KEEP drafts Ready for Review (when requested) and close CLOSE PRs. Re-query final GitHub states, confirm tracked repos stay clean (`git status --short`), and save `runs/<study>/REPORT.md` + `summary.json`.

**Done when:** Every in-scope PR has a SHA-pinned disposition (or HOLD on SHA drift), unrelated PRs remain untouched, tracked repos are clean, and local `REPORT.md` is saved.
