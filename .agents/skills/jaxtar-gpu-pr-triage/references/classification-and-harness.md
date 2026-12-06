# Hardware Classification Criteria and Isolated Benchmark Harness Reference

Disclosed reference for `jaxtar-gpu-pr-triage`. Consult when applying the KEEP/HOLD/CLOSE matrix, building 3-repo isolated overlays (`PuXle` + `Xtructure` + `JAxtar`), controlling XLA/WSL2/VRAM/cache variance, routing PRs to tracks, or running SHA-pinned GitHub actions.

## 1. KEEP / HOLD / CLOSE Classification Matrix

| Verdict | Criteria | GitHub Action |
|---|---|---|
| **KEEP** | **ALL required:** (1) generality scope satisfied (improves shared puzzle-agnostic core/container/runtime infrastructure across puzzles, or targets a puzzle explicitly requested by the user); (2) Gate 0 100% bit-identical (`autotune_level=0` on CUDA; deterministic precision on TPU) + legal/goal-reaching CPU replay `bad_verify == 0` (plus edge oracle when applicable); (3) clean telemetry (`thermal_events == 0`, `max_dec_pct == 0`, `compute_procs == 0`, exclusive device lock, `clock_cv <= 1.0%` on steady GPU tracks or cross-verified via stable-clock counterpart + `CB_OFF` CUPTI / TPU device profile on host-interleaved loops); (4) reproducible latency win (`95% CI lower > 1.000` on an affected workload with no sign-flip across identical reruns), **OR** verified significant spin-free Peak VRAM / HBM or cold JIT compile-time reduction with zero latency regression; (5) positive marginal utility on the winning stack (survives LOO / add-on); (6) zero statistically significant regressions (`CI upper < 1.000`) or uncompensated spin-free VRAM bloat across guardrails/fallbacks; (7) clean package-layer and cross-repo ownership (`CODING_STANDARDS.md`, `check_seam_leaks.py`); (8) `head.sha == benchmarked_sha` (for existing PRs). | Existing PR: rewrite the PR body completely in Korean using the active `pr` skill format (`gh pr edit --body-file`, preserving PR title) and mark Ready for Review (`gh pr ready`) when `isDraft == true` (no redundant separate comment). Pre-PR hardware mode: open a Ready-for-Review PR directly in the `pr` skill format without `[TierN]` tags. Note merge-order rebase instructions for overlapping KEEP files and chained `@main` `uv.lock` refresh order for cross-repo `PuXle`/`Xtructure` → `JAxtar` PRs in `## Merge Danger`. |
| **HOLD (Draft)** | Any measurement invalidated before disposition: `head.sha` changed after benchmarking, concurrent GPU contention (`compute_procs > 0`, `dec_util_pct > 0%`, or unexplained host load spike above steady idle), uncorroborated clock instability (`clock_cv > 1.0%` on steady tracks), or an untested actual caller / parent branch. | Keep Draft; leave PR body and state unchanged until re-verified cleanly on current HEAD. |
| **CLOSE** | **ANY disqualifier:** (1) unrequested single-puzzle or single-size niche specialization (diff confined to puzzle-aware leaf modules such as `heuristic/*`, `puxle/puzzles/*`, or single-size/metric branches without explicit user opt-in — fail fast in Phase 1 before benchmarking); (2) Gate 0 semantic mismatch or `bad_verify > 0`; (3) statistically significant regression (`CI upper < 1.000`) on an affected or guardrail/fallback track; (4) latency-neutral (`CI` spans `1.000` on affected tracks) **without** a verified significant Peak VRAM or JIT compile-time reduction, or sign-flip across identical reruns; (5) zero/negative marginal utility on top of co-selected winners (subsumed or cancels a stronger winner); (6) uncompensated Peak VRAM growth or multi-file complexity tax with negligible gain. | Existing PR: rewrite the PR body completely in Korean using the active `pr` skill format (`gh pr edit --body-file`, preserving PR title) with exact disqualifier and Before/After evidence, then close (`gh pr close`, no separate comment). Pre-PR hardware mode: discard locally without opening a PR and log only in `runs/<study>/REPORT.md`. For pure simplifying neutral diffs, note they may reopen separately as non-perf cleanup. |
| **OUT OF SCOPE** | Open PRs outside the optimization cohort (docs, CI fixes, unrelated feature/refactor PRs). | Leave untouched (zero body edits, comments, or state changes). |

## 2. Isolated 3-Repo Overlay & Import-Hygiene Recipe

Keep tracked workspace repositories (`JAxtar/`, `Xtructure/`, `PuXle/`) untouched throughout benchmarking. Both single-repo PRs (`PuXle`, `Xtructure`, or `JAxtar`) and cross-repo stacks compose identically inside one overlay directory.

1. **Build self-contained overlays in `runs/<study>/overlays/<arm>/`:**
   ```bash
   # 1) Extract base package trees from all three repositories into a fresh overlay directory
   mkdir -p "<overlay_dir>"
   git -C JAxtar archive --format=tar "<jaxtar_base_sha>" \
     JAxtar helpers heuristic neural_util qfunction config cli train_util _lazy_imports.py .github/scripts/check_seam_leaks.py \
     | tar -xf - -C "<overlay_dir>"
   git -C Xtructure archive --format=tar "<xtructure_base_sha>" xtructure | tar -xf - -C "<overlay_dir>"
   git -C PuXle archive --format=tar "<puxle_base_sha>" puxle | tar -xf - -C "<overlay_dir>"

   # 2) Initialize a temporary local git index inside <overlay_dir> so `git apply --3way`
   #    has base blob objects and cannot walk up to an enclosing workspace repository
   git -C "<overlay_dir>" init -q
   git -C "<overlay_dir>" add -A

   # 3) Apply each PR diff from its owning repo (<repo> in JAxtar|Xtructure|PuXle, scoped to its package paths;
   #    assert non-empty diff) via 3-way merge
   git -C "<repo>" diff --binary "<repo_base_sha>" "<pr_head_sha>" -- <pkg_paths...> \
     | git -C "<overlay_dir>" apply --3way --index -

   # 4) Verify zero conflict markers (`<<<<<<<`) across patched files, then remove temporary .git
   rm -rf "<overlay_dir>/.git"
   ```
   Verify exact file parity for single-PR arms against `git -C "<repo>" show "<pr_head_sha>:<relpath>"` (SHA-256 match), run `check_seam_leaks.py` against `<overlay_dir>`, and record every overlay's file SHA-256 hashes in `runs/<study>/manifest.json`.
2. **Isolate worker imports from `.venv` editable installs and workspace-root directories:**
   - Remove loaded target packages (`JAxtar`, `xtructure`, `puxle`, `heuristic`, `qfunction`, `neural_util`, `helpers`, `config`, `cli`, `train_util`, `_lazy_imports`) from `sys.modules`.
   - Strip editable-install finders referencing `jaxtar`, `xtructure`, or `puxle` from `sys.meta_path` (editable `.pth` finders otherwise shadow `sys.path[0]`).
   - Insert `str(overlay_dir)` at `sys.path[0]` (this also prevents workspace-root checkpoint directories `heuristic/` and `qfunction/` from shadowing `JAxtar` packages; for ad-hoc commands outside the overlay worker, pass `PYTHONPATH=JAxtar`).
   - Import every modified module across `puxle`, `xtructure`, and `JAxtar` and assert `Path(mod.__file__).resolve().is_relative_to(overlay_dir)` plus expected SHA-256 before running any benchmark.

## 3. Noise Control & Statistical Protocol

| Failure Mode | Observed Symptom | Required Control |
|---|---|---|
| **XLA GEMM autotuner drift** | Non-zero `xla_gpu_autotune_gemm_rtol` with separate caches selects different `kCublasLtMatmul` kernels across arms, causing bimodal phantom speedups and tie-breaking node-count drift. | (a) Run Gate 0 with `--xla_gpu_autotune_level=0` and `jax_default_matmul_precision="highest"`. (b) For speed runs, either symlink one shared `xla_gpu_per_fusion_autotune_cache_dir` across all arms (asserting identical `kCublasLtMatmul` counts in `*.thunk_sequence.txt`) OR confirm with `--xla_gpu_autotune_level=0` across both `default` and `highest` matmul precision. |
| **Sustained neural thermal throttling** | Back-to-back FP32/INT8 neural tracks (`beam_cube_*`, `astard_cube_int8`) heat the GPU to `84–85°C` (`thermal_events > 0`), causing false `-0.5%` regressions that flip positive once cooled. | Enforce a pre-worker thermal headroom gate (`--max-temp-c 72`) before spawning each neural worker subprocess, bound neural track sizes (`n=5..8`), and immediately run the `1.5s` GPU spin after cooldown so P0 boost clock locks without starting at `82°C+`. |
| **WSL2 idle boost-clock ramp & host-interleaved loops** | Idle GPU drops to P8 base clock, spiking the first timed instance; host-interleaved short-kernel loops (`id_astar`, `trace_*`, `path_replay`) also oscillate P8↔P0 (`clock_cv` 10–25%) between Python calls. | Run a `1.5s` GPU compute warmup immediately before timed passes (skip mid-pass cooldown pauses) and sample NVML at 10 Hz (`thermal_events == 0`, `max_dec_pct == 0`). Require `clock_cv <= 1.0%` on steady GPU tracks; on high-CV host-interleaved tracks, never adjudicate on that track alone — cross-verify with stable-clock counterparts (`longpath`, `id_qstar`) and `CB_OFF` CUPTI. |
| **WSL2 WDDM process-level pacing jitter** | Separate worker subprocesses running 100% identical compiled HLO/thunks (e.g., untouched guardrails `astar_24p_b1k` or `id_qstar_cube_k3`) can still drift `±2–5%` under WSL2 WDDM scheduling despite `clock_cv <= 0.3%`. | On unexpected `2–5%` guardrail deltas, verify `CB_ON` HLO op counts, thunk counts, and `memory_analysis()` identity first before diagnosing a code regression; confirm borderline `±1–3%` standalone candidates in tight 2-arm (`base` vs `arm`) runs rather than 4–5 arm multi-process batches. |
| **Warmup Peak VRAM masking & AQT INT8 BFC jitter** | A large FP32 spin matrix (`48 MiB`) masks smaller Peak VRAM reductions; even in **spin-free** passes on byte-identical HLO, AQT `int8` checkpoints exhibit `±1 MiB` BFC allocator `peak_bytes_in_use` jitter while `temp_size_in_bytes` stays identical. | Adjudicate Peak VRAM from a dedicated spin-free pass (`peak_bytes_in_use`) paired with `compiled.memory_analysis()` (`temp_size_in_bytes`, `output_size_in_bytes`, and their sum); on AQT `int8` checkpoints, rely on `memory_analysis()` plus analytic-track spin-free Peak rather than `<1 MiB` BFC fluctuations. |
| **TPU attribution & timing parity** | TPU backends lack NVML/CUPTI and CUDA command buffers (`CB_ON`/`CB_OFF`). | Use counterbalanced `ABBA` passes with `jax.block_until_ready`, deterministic matmul precision for Gate 0, `compiled.memory_analysis()` + `*after_optimizations.txt` HLO for memory/structural deltas, and JAX/XProf device trace durations for causal attribution. |
| **Host desktop contention & overlapping runs** | External video decode/compute or a second overlapping harness process during CPU compile corrupts timings and truncates `.jsonl` mid-write (`JSONDecodeError`); on WSL2 `nvidia-smi` sits at `/usr/lib/wsl/lib/nvidia-smi`. | Acquire an exclusive `fcntl.flock` lockfile (`runs/<study>/.gpu.lock`) across `cli.py`/`gate0.py`/`attribution.py` and write outputs atomically via temp file + `os.replace`. Gate pre/post blocks via `pynvml` (`compute_procs == 0`, `dec_util_pct == 0%`, `thermal_events == 0`; on WSL2 with an active desktop compositor, allow a steady P8 idle floor and disclose it in `REPORT.md`). |
| **Compile-cache skew & XLA dump names** | Running `smoke` into the same `JAX_COMPILATION_CACHE_DIR` as `p0` turns `base` into a cached load while candidates pay cold compile; wrong dump globs miss thunk counts. | Isolate `smoke` cache from timed-track caches (or measure cold compile with `JAX_ENABLE_COMPILATION_CACHE=false`). Parse `*.thunk_sequence.txt` and `*after_optimizations.txt` from `--xla_dump_to`. |
| **Run-order & compile bias** | First arm warms caches or drifts thermally; a single pass hides low-percent variance. | Compile and warmup outside timing; call `jax.block_until_ready` inside timing. Alternate pass order (`AB/BA` 2-pass screen, `ABBA` 4-pass confirm). Compute within-ID median, then paired `Base/Arm` median ratio and 95% bootstrap CI resampling input IDs jointly across arms. |

## 4. Subsystem-to-Track Routing Guide

Use the authoritative **Target Scope & Kernel-Chain Ownership Map** in [`../../jaxtar-gpu-performance/references/evidence-and-mechanisms.md`](../../jaxtar-gpu-performance/references/evidence-and-mechanisms.md) §1 to verify scope first, then match each surviving PR to the live downstream tracks in `config/algorithm_registry.py::SEARCH_ALGORITHM_CATALOG` that actually execute its modified code:

| Owning Repo & Subsystem | Primary Target Tracks | High-Sensitivity / Unmasking & Guardrail Tracks | Negative Control / Edge Oracle |
|---|---|---|---|
| **`PuXle` shared core (`puxle/core/*`)** | Representative puzzles across `astar`, `astar_d`, `qstar`, `bi_*`, `id_*`, `beam` (plus `WorldModelPuzzle` / `trajectory` when touched) | Analytic / `int8` evaluators (unmasks transition and goal-check time), small and large batch sizes, deep/hard instances | Unrelated puzzle family; exhaustive `_apply` vs `_get_neighbours` parity, illegal-action mask, and inverse-transition round-trip oracle |
| **`Xtructure` OPEN (`bgpq`) & Hash (`hashtable`)** | `astar`, `astar_d`, `qstar` across representative puzzles | `int8` / analytic evaluators, low `expansion_margin` (refill stress), large batch sizes, heavier puzzles | Saturated-heap eviction oracle (`is_full=True`) and hash-collision/full-bucket oracle |
| **`Xtructure` core, bitpacking & array ops (`xnp`, `Stack`/`Queue`, `core/*`)** | Representative callers hitting the changed op across bitpacked puzzles, `beam`/`stars`, `bi_stars`, `id_stars`, and hash-backed solvers | Analytic / `int8` evaluators, wide-payload puzzles (large `non_backtracking_steps`), large batch sizes, spin-free Peak VRAM | Edge oracle for bitpack/unpack round-trip (tail padding bits zeroed), tie/first-writer priority, empty/full masks, padding isolation, and packed row round-trip |
| **`JAxtar` Chunked masked evaluation** | Mode-gated callers invoking chunked evaluation (`astar_d` look-ahead on, `bi_astar_d`, `id_astar`) | Default (`B=1000`) and large batch sizes, heavy puzzles, analytic + `int8` + FP32 | Modes bypassing chunked eval (eager `astar`, look-ahead off); exhaustive boolean-mask oracle |
| **`JAxtar` Deferred / Bidirectional / ID / Beam core** | Matching family builders (`astar_d`/`qstar`, `bi_*`, `id_*`, `beam`/`qbeam`) | Analytic + `int8` unmaskers, finite `expansion_margin`, wide payload, `terminate_on_first_solution=False`, spin-free Peak VRAM | Other solver families; size Gate 0 `bi_astar` with non-saturating `max_nodes` (`base` `bad_verify == 0`) and use a static-param closure wrapper when a baseline static-field bug blocks default `beam_builder` |
| **`JAxtar` Solution Trace (`to_solution_trace`)** | Unidirectional Stars, bidirectional Stars, GPU-resident beam trace recovery | Short-path vs long-path fallback threshold crossings, exact `max_depth`, spin-free Peak VRAM across beam widths; for dynamic path-length indexing, include both fresh-process `n=1` cold single-solve checks and repeated-length (`n>=50` or `longpath`) batches | Malformed/cyclic fallback oracle; isolated GPU-resident trace harness when a baseline builder bug blocks full search |
| **`JAxtar` shared neural/eval runtime** *(or opt-in single-puzzle `heuristic/*` / `puxle/puzzles/*` when explicitly requested)* | Registered solvers exercising the modified shared runtime (or the user-specified puzzle) | Analytic / `int8` unmasker, cold JIT compile time, steady-state solve time across batch sizes, spin-free Peak VRAM | Unrelated puzzle family or bypassed branch |

## 5. SHA-Pinned GitHub Disposition & PR Body Rewrite Checklist

Run disposition in two strict phases (preserve every PR title as-is; rewrite the PR body completely in the active `pr` skill format instead of appending a triage comment):

1. **Phase A (Pre-mutation verification — abort on any mismatch):**
   - For every target `(repo, pr_number, expected_sha, verdict)` across `tinker495/JAxtar`, `tinker495/PuXle`, and `tinker495/Xtructure`: fetch PR metadata via GitHub API, assert `pr["state"] == "open"` and `pr["head"]["sha"] == expected_sha`, and verify the local Korean PR body draft exists, follows the `pr` skill template (`## Summary`, `## Evidence`, `## Merge Danger`), and contains zero `runs/` or `/home/` paths.
   - Snapshot every out-of-scope open PR (`state`, `isDraft`, `headRefOid`, `body` hash, `comment_count`) so post-run verification proves they stayed untouched.
   - On any `head.sha` mismatch, remove that PR from the mutation list and record **HOLD (Draft)** for re-verification.
2. **Phase B (Rewrite PR body, transition state, and verify):**
   - Replace each target PR's body completely via `gh pr edit <num> -R <repo> --body-file <file>` (leaving `--title` untouched) using the active `pr` skill format in concise **Korean**:
     - **`## Summary`**: compact diff-sketch, call-tree, pseudocode, or diagram of the change + verdict (`KEEP (Ready for Review)` or `CLOSE — <exact disqualifier>`) and verified `head.sha` / scope. Skip preambles.
     - **`## Evidence`**: concise `Before` / `After` hardware ABBA table (`Track`, `Base → Arm`, `Δ%`, `Base/Arm 95% CI`, spin-free `VRAM`, `Clock CV/th`, plus cold compile time when relevant), runtime header (accelerator, JAX version, precision, autotune, pass order), Gate 0 & edge-oracle status, `CB_ON` HLO/thunk + `CB_OFF` CUPTI (or TPU profile) causal attribution, and stack LOO marginal finding.
     - **`## Merge Danger`**: `**Door:**` (`two-way` or `one-way`), `**Blast Radius:**` (one-word scope + concrete impact), and for KEEP PRs merge-order rebase or chained `@main` `uv.lock` refresh notes (for CLOSE PRs, summarize the regression/conflict/maintenance risk and note non-perf cleanup reopening if applicable).
   - For **KEEP**: call `gh pr ready <num> -R <repo>` when `isDraft == true` and Ready transition was requested.
   - For **CLOSE**: call `gh pr close <num> -R <repo>`.
   - Re-query every modified PR to verify final `state`, `isDraft`, `headRefOid`, and updated `body` (plus unchanged `title`), verify all out-of-scope open PRs stayed 100% untouched, confirm `git status --short` is clean in `JAxtar/`, `Xtructure/`, and `PuXle/`, and write the local verification record to `runs/<study>/REPORT.md`.
