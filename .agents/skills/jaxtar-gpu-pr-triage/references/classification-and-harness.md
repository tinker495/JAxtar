# Hardware Classification Criteria and Isolated Benchmark Harness Reference

Disclosed reference for `jaxtar-gpu-pr-triage`. Consult when applying the KEEP/HOLD/CLOSE matrix, building isolated overlays, controlling XLA GEMM autotuner and WSL2 clock noise, routing PRs to tracks, or running SHA-pinned GitHub actions.

## 1. KEEP / HOLD / CLOSE Classification Matrix

| Verdict | Criteria | GitHub Action |
|---|---|---|
| **KEEP** | **ALL required:** (1) Gate 0 100% bit-identical (`autotune_level=0`) + CPU replay `bad_verify == 0` (plus edge oracle when applicable); (2) clean telemetry (`thermal_events == 0`, `clock_cv <= 1.0%` or locked `clock_mae < 2.5%`, idle host); (3) reproducible latency win (`95% CI lower > 1.000` on an affected workload with no sign-flip across identical reruns), **OR** verified significant Peak VRAM / JIT compile-time reduction with zero latency regression; (4) positive marginal utility on the winning stack (survives LOO / add-on); (5) zero statistically significant regressions (`CI upper < 1.000`) or uncompensated VRAM bloat across guardrails/fallbacks; (6) clean package-layer and cross-repo ownership (`CODING_STANDARDS.md`, `check_seam_leaks.py`); (7) `head.sha == benchmarked_sha`. | Post Korean evidence comment; mark Ready for Review (`markPullRequestReadyForReview`) when requested and `isDraft == true`. Note merge-order rebase instructions when two KEEP PRs edit the same file. |
| **HOLD (Draft)** | Any measurement invalidated before disposition: `head.sha` changed after benchmarking, host GPU contention (`GPU-Util > 5%` or `DEC > 0%`), clock instability (`clock_cv > 1.0%`), or an untested actual caller / parent branch. | Keep Draft; leave state unchanged until re-verified cleanly on current HEAD. |
| **CLOSE** | **ANY disqualifier:** (1) Gate 0 semantic mismatch or `bad_verify > 0`; (2) statistically significant regression (`CI upper < 1.000`) on an affected or guardrail/fallback track; (3) latency-neutral (`CI` spans `1.000` on affected tracks) **without** a verified significant Peak VRAM or JIT compile-time reduction, or sign-flip across identical reruns; (4) zero/negative marginal utility on top of co-selected winners (subsumed or cancels a stronger winner); (5) uncompensated Peak VRAM growth or multi-file complexity tax with negligible gain. | Post Korean rejection comment with measured table and exact disqualifier; set `state = "closed"`. For pure simplifying neutral diffs, note they may reopen separately as non-perf cleanup. |
| **OUT OF SCOPE** | Open PRs outside the optimization cohort (docs, CI fixes, unrelated feature/refactor PRs). | Leave untouched (zero comments or state changes). |

## 2. Isolated Overlay & Import-Hygiene Recipe

Keep tracked workspace repositories (`JAxtar/`, `Xtructure/`, `PuXle/`) untouched throughout benchmarking.

1. **Build self-contained overlays in `runs/<study>/overlays/<arm>/`:**
   ```bash
   # 1) Extract base package trees for each repo into a fresh overlay directory
   mkdir -p "<overlay_dir>"
   git -C "<repo>" archive --format=tar "<base_sha>" <pkg_paths...> | tar -xf - -C "<overlay_dir>"

   # 2) Initialize a temporary local git index inside <overlay_dir> so `git apply --3way`
   #    has base blob objects and cannot walk up to an enclosing workspace repository
   git -C "<overlay_dir>" init -q
   git -C "<overlay_dir>" add -A

   # 3) Apply each PR diff (scoped to <pkg_paths...>; assert non-empty diff) via 3-way merge
   git -C "<repo>" diff --binary "<base_sha>" "<pr_head_sha>" -- <pkg_paths...> \
     | git -C "<overlay_dir>" apply --3way --index -

   # 4) Verify zero conflict markers (`<<<<<<<`) across patched files, then remove temporary .git
   rm -rf "<overlay_dir>/.git"
   ```
   Verify exact file parity for single-PR arms against `git -C "<repo>" show "<pr_head_sha>:<relpath>"` (SHA-256 match) and record every overlay's file SHA-256 hashes in `runs/<study>/manifest.json`.
2. **Isolate worker imports from `.venv` editable installs:**
   - Remove loaded target packages (`JAxtar`, `xtructure`, `puxle`, `heuristic`, `qfunction`, `neural_util`, `helpers`, `config`, `cli`) from `sys.modules`.
   - Strip editable-install finders referencing `jaxtar`, `xtructure`, or `puxle` from `sys.meta_path` (editable `.pth` finders otherwise shadow `sys.path[0]`).
   - Insert `str(overlay_dir)` at `sys.path[0]`.
   - Import every modified module and assert `Path(mod.__file__).resolve().is_relative_to(overlay_dir)` plus expected SHA-256 before running any benchmark.

## 3. Noise Control & Statistical Protocol

| Failure Mode | Observed Symptom | Required Control |
|---|---|---|
| **XLA GEMM autotuner drift** | Non-zero `xla_gpu_autotune_gemm_rtol` with separate caches selects different `kCublasLtMatmul` kernels across arms, causing bimodal phantom speedups and tie-breaking node-count drift. | (a) Run Gate 0 with `--xla_gpu_autotune_level=0`. (b) For speed runs, either symlink one shared `xla_gpu_per_fusion_autotune_cache_dir` across all arms (asserting identical `kCublasLtMatmul` thunk counts) OR confirm with `--xla_gpu_autotune_level=0` across both `default` and `highest` matmul precision. |
| **WSL2 idle boost-clock ramp** | Idle GPU drops to a low base-clock floor; the first timed instance spikes and idle cooldown pauses re-trigger the drop. | Run a `1.5s` GPU compute warmup immediately before timed passes (skip cooldown pauses). Sample NVML at 10 Hz (`clock_mhz`, `temperature_c`, `power_mw`). Require `thermal_events == 0` and `clock_cv <= 1.0%` (or locked-clock `clock_mae < 2.5%`). |
| **Host desktop GPU contention** | External compositor, video decode (`DEC > 0%`), or background GPU load slows baseline passes and corrupts autotuner kernel selection. | Check `nvidia-smi` before and after each block (`DEC = 0%`, zero external GPU load). Abort and discard any contaminated pass and its autotune cache. |
| **Run-order & compile bias** | First arm warms caches or drifts thermally; a single pass hides low-percent variance. | Compile and warmup outside timing; call `jax.block_until_ready` inside timing. Alternate pass order (`AB/BA` 2-pass screen, `ABBA/BAAB` 4-pass confirm). Compute within-ID median, then paired `Base/Arm` median ratio and 95% bootstrap CI resampling input IDs jointly across arms. |

## 4. Subsystem-to-Track Routing Guide

Match each PR to the live tracks in `config/algorithm_registry.py::SEARCH_ALGORITHM_CATALOG` that actually execute its modified code:

| Modified Subsystem | Primary Target Tracks | High-Sensitivity / Unmasking & Guardrail Tracks | Negative Control / Edge Oracle |
|---|---|---|---|
| **Stars OPEN (`bgpq`) / Hash (`hashtable`)** | `astar`, `astar_d`, `qstar` across representative puzzles | `int8` / analytic evaluators (unmasks non-neural gains hidden by FP32 neural time), low `pop_ratio` (refill stress), large batch sizes, heavier puzzles | Saturated-heap eviction oracle (`is_full=True`) when normal search never fills heap |
| **Chunked masked evaluation** | Mode-gated callers invoking chunked evaluation (e.g., `astar_d` with look-ahead pruning, `bi_astar_d`, `id_astar`) | Large batch sizes and heavy puzzles | Modes that bypass chunked evaluation (e.g., eager `astar` or look-ahead disabled) |
| **Deferred Stars (`search_base_deferred`, `deferred_hash`)** | `astar_d` (look-ahead on & off), `qstar` | `int8` `astar_d`, low `pop_ratio`, `bi_astar_d`, large batch sizes | Eager `astar` |
| **Bidirectional Stars (`bi_stars`)** | `bi_astar`, `bi_astar_d`, `bi_qstar` | `int8` bidirectional tracks, large batch sizes, Peak VRAM check | Unidirectional `astar` |
| **Iterative Deepening (`id_stars`, `id_frontier`)** | `id_astar`, `id_qstar` across short and deep path bounds | Large batch sizes, wide-payload puzzles, Peak VRAM check | Stars (`astar`) |
| **Solution Trace (`to_solution_trace`)** | Unidirectional Stars, bidirectional Stars, GPU-resident beam trace recovery | Long-path instances crossing fast/fallback path thresholds to verify zero fallback regression | Isolated GPU-resident trace harness when a pre-existing baseline bug blocks a full builder |
| **Evaluators (`heuristic`, `neural_util`)** | Analytic and neural solvers registered for the affected puzzle | JIT compile time + steady-state solve time across batch sizes | Unrelated puzzle family |

## 5. SHA-Pinned GitHub Disposition & Comment Checklist

Run disposition in two strict phases:

1. **Phase A (Pre-mutation verification — abort on any mismatch):**
   - For every target `(repo, pr_number, expected_sha, verdict)`: fetch PR metadata via GitHub API, assert `pr["state"] == "open"` and `pr["head"]["sha"] == expected_sha`, and verify the local Korean comment draft exists and contains zero `runs/` paths.
   - On any `head.sha` mismatch, remove that PR from the mutation list and record **HOLD (Draft)** for re-verification.
2. **Phase B (Apply and verify):**
   - Post the **Korean** comment containing: verdict (`KEEP (Ready for Review)` or `CLOSE`), GPU/precision/autotune/pass settings, markdown results table (`Track`, `Base → Arm`, `Δ%`, `Base/Arm 95% CI`, `VRAM`, `Clock CV/MAE`, plus compile time when applicable), Gate 0 equivalence status, HLO/CUPTI causal attribution, marginal/stack finding, and merge-order rebase notes if two KEEP PRs edit the same file.
   - For **KEEP**: call `markPullRequestReadyForReview` when `isDraft == true` and Ready transition was requested.
   - For **CLOSE**: `PATCH` PR state to `"closed"`.
   - Re-query every modified PR to verify final `state` and `draft` flags, confirm `git status --short` is clean in `JAxtar/`, `Xtructure/`, and `PuXle/`, and write the local verification record to `runs/<study>/REPORT.md`.
