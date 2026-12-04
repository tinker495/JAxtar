# Hardware Classification Criteria and Isolated Benchmark Harness Reference

Disclosed reference for `jaxtar-gpu-pr-triage`. Consult when building isolated overlays, controlling XLA GEMM autotuner and WSL2 clock noise, applying the KEEP/HOLD/CLOSE matrix, routing PRs to tracks, or scripting SHA-pinned GitHub actions.

## 1. KEEP / HOLD / CLOSE Classification Matrix

| Verdict | Criteria (empirical bar from 38 measured PRs across #83, #92, #126–#133) | GitHub Action |
|---|---|---|
| **KEEP** | **ALL required:** (1) Gate 0 100% bit-identical (`autotune_level=0`) + CPU replay `bad_verify == 0` (plus edge oracle if applicable); (2) clean telemetry (`thermal_events == 0`, `clock_cv <= 1.0%` or locked `clock_mae < 2.5%`, idle host); (3) reproducible win (`95% CI lower > 1.000` on an affected workload with no sign-flip across identical reruns, OR verified large VRAM / compile-time win with zero latency regression); (4) positive marginal utility on the winning stack (survives LOO / add-on); (5) zero statistically significant regressions (`CI upper < 1.000`) or uncompensated VRAM bloat across guardrails/fallbacks; (6) clean cross-repo & layer ownership (`CODING_STANDARDS.md`); (7) `head.sha == benchmarked_sha`. | Post Korean evidence comment; mark Ready for Review (`markPullRequestReadyForReview`) when requested and `isDraft == true`. Note rebase order if two KEEP PRs edit the same file. |
| **HOLD (Draft)** | Any measurement invalidated before disposition: `head.sha` changed after benchmarking, host GPU contention (`GPU-Util > 5%`, `DEC > 0%`), clock instability (`clock_cv > 1.0%`), or an untested actual caller / parent branch. | Keep Draft; do not mark Ready or Close. Re-verify clean on current HEAD before deciding. |
| **CLOSE** | **ANY disqualifier:** (1) Gate 0 semantic mismatch or `bad_verify > 0`; (2) statistically significant regression (`CI upper < 1.000`) on an affected or guardrail/fallback track; (3) neutral (`CI` spans `1.000` on affected tracks) or sign-flip across identical reruns (e.g., `+1.00%` vs `-0.98%`); (4) zero/negative marginal utility on top of co-selected winners (subsumed or cancels a stronger winner); (5) uncompensated Peak VRAM growth (`+6–128 MiB`) or multi-file complexity tax with negligible gain. | Post Korean rejection comment with measured table and exact disqualifier; set `state = "closed"`. If a neutral diff is pure simplification, note it may be reopened separately as non-perf cleanup. |
| **OUT OF SCOPE** | Open PRs outside the optimization cohort (docs, CI fixes, unrelated feature/refactor PRs). | Do not comment, approve, mark Ready, or close. |

## 2. Isolated Overlay & Import-Hygiene Recipe

Never run `git checkout` or `git stash` in tracked workspace repositories (`JAxtar/`, `Xtructure/`, `PuXle/`).

1. **Build overlays in `runs/<study>/overlays/<arm>/`:**
   - Export base trees with `git archive <base_sha>` for each repo (`JAxtar`, `Xtructure`, `PuXle`).
   - Apply one PR diff (or multiple diffs for a stack arm) with `git apply --3way` inside the overlay copy.
   - Verify exact patch parity via `diff -rq` against the fetched PR commits and record file SHA-256 hashes in `runs/<study>/manifest.json`.
2. **Isolate worker imports from `.venv` editable installs:**
   - Remove loaded target packages (`JAxtar`, `xtructure`, `puxle`, `heuristic`, `qfunction`, `neural_util`, `helpers`, `config`, `cli`) from `sys.modules`.
   - Strip editable-install finders referencing `jaxtar`, `xtructure`, or `puxle` from `sys.meta_path` (editable `.pth` finders otherwise shadow `sys.path[0]`).
   - Insert `str(overlay_dir)` at `sys.path[0]`.
   - Import every modified module and assert `Path(mod.__file__).resolve().is_relative_to(overlay_dir)` plus expected SHA-256 before running any benchmark.

## 3. Noise Control & Statistical Protocol

| Failure Mode | Observed Symptom | Required Control |
|---|---|---|
| **XLA GEMM autotuner drift** | `xla_gpu_autotune_gemm_rtol = 0.1` with separate caches selects different `kCublasLtMatmul` kernels across arms → `±7%` bimodal phantom speedups and `ht_inserted` node-count drifts on Cube. | (a) Gate 0 always uses `--xla_gpu_autotune_level=0`. (b) Speed tracks either symlink one shared `xla_gpu_per_fusion_autotune_cache_dir` across all arms (asserting identical `kCublasLtMatmul` thunk counts) OR confirm with `--xla_gpu_autotune_level=0` across both `default` and `highest` matmul precision. |
| **WSL2 idle boost-clock ramp** | Idle GPU sits at `210 MHz`; first instance `r0` spikes (`cv = 20–122%`), and cooldown pauses re-trigger the drop. | Run a `1.5s` GPU compute warmup immediately before timed passes (no cooldown pauses). Sample NVML at 10 Hz (`clock_mhz`, `temperature_c`, `power_mw`). Require `thermal_events == 0` and `clock_cv <= 1.0%` (or locked-clock `clock_mae < 2.5%`). |
| **Host desktop GPU contention** | Windows compositor/Discord/Remote Desktop (`GPU-Util 8–24%`, `DEC > 0%`) slows identical `base` by `+6–15%` and corrupts autotune timing. | Check `nvidia-smi` before and after each block (`DEC = 0%`, zero external GPU load). Abort and discard any contaminated pass + its autotune cache. |
| **Run-order & compile bias** | First arm warms caches or drifts thermally; single pass hides `±1%` variance. | Compile and warmup outside timing; call `jax.block_until_ready` inside timing. Alternate pass order (`AB/BA` 2-pass screen, `ABBA/BAAB` 4-pass confirm). Compute within-ID median, then paired `Base/Arm` median ratio and 95% bootstrap CI resampling input IDs jointly across arms. |

## 4. Caller-Routing & Track Selection Matrix

Match each PR to the tracks that actually execute its modified code instead of running a blind uniform grid:

| Modified Subsystem | Primary Target Tracks | High-Sensitivity / Unmasking & Guardrail Tracks | Negative Control / Edge Oracle |
|---|---|---|---|
| **Stars OPEN (`bgpq`) / Hash (`hashtable`)** | `astar` 15-Puzzle (`B=1,000`), `astar_d`, `qstar` Cube | `int8` 15P & Cube (unmasks non-neural gains hidden by FP32 neural time), `pop_ratio=0.1` (refill stress), `B=10,000`, `Cube` FP32 | Saturated-heap `bgpq_eviction_oracle` (`is_full=True`) when normal search never fills heap |
| **`chunked_masked_eval`** | `astar_d(look_ahead_pruning=True)`, `bi_astar_d`, `id_astar` | `B=10,000`, Cube `astar_d` | `astar` / `astar_d(no_lookahead)` (never invokes `chunked_masked_eval`) |
| **Deferred Stars (`search_base_deferred`, `deferred_hash`)** | `astar_d` (`la=True` & `--no-lookahead`), `qstar` | `int8` `astar_d`, `pop_ratio=0.1`, `bi_astar_d`, `B=10,000` | Eager `astar` |
| **Bidirectional Stars (`bi_stars`)** | `bi_astar` / `bi_astar_d` 15P & Cube | `int8` `bi_astar`, `B=10,000`, Peak VRAM check | Unidirectional `astar` |
| **Iterative Deepening (`id_stars`, `id_frontier`)** | `id_astar` & `id_qstar` (`max_path_len=64, 256, 512`) | `B=10,000`, wide-payload `nbs=3`, Peak VRAM | Stars (`astar`) |
| **Solution Trace (`to_solution_trace`)** | Stars (`< 64` steps), `bi_stars`, GPU-resident `BeamSearchResult` (`w=1k, 4k`) | Long-path fallback (`>= 64`, e.g., `Slide24 L=105..136`) to confirm zero fallback penalty | Isolated GPU-resident trace harness if a pre-existing `main` bug breaks `beam_builder` |
| **Evaluators (`heuristic`, `neural_util`)** | Analytic & neural `astar`, `astar_d`, `qstar`, `id_astar` for affected puzzle | JIT compile time + steady-state solve time across batch sizes | Unrelated puzzle family |

## 5. SHA-Pinned GitHub Disposition & Comment Checklist

Run disposition in two strict phases:

1. **Phase A (Pre-mutation verification — abort on any mismatch):**
   - For every target `(repo, pr_number, expected_sha, verdict)`: fetch PR metadata via GitHub API, assert `pr["state"] == "open"` and `pr["head"]["sha"] == expected_sha`, and verify the local Korean comment draft exists and contains zero `runs/` paths.
   - If `pr["head"]["sha"] != expected_sha`, remove that PR from the mutation list and record **HOLD (Draft)** for re-verification.
2. **Phase B (Apply and verify):**
   - Post the **Korean** comment containing: verdict (`KEEP (Ready for Review)` or `CLOSE`), GPU/precision/autotune/pass settings, markdown results table (`Track`, `Base → Arm`, `Δ%`, `Base/Arm 95% CI`, `VRAM`, `Clock CV/MAE`), Gate 0 equivalence status, HLO/CUPTI causal attribution, marginal/stack finding, and merge-order rebase note if two KEEP PRs edit the same file.
   - For **KEEP**: call `markPullRequestReadyForReview` when `isDraft == true` and Ready transition was requested.
   - For **CLOSE**: `PATCH` PR state to `"closed"`.
   - Re-query every modified PR to verify final `state` and `draft` flags, confirm `git status --short` is clean in `JAxtar/`, `Xtructure/`, and `PuXle/`, and write the full local record (including the required verification table) to `runs/<study>/REPORT.md`.
