---
name: jaxtar-train-performance
description: Profile, triage, and publish small, reviewable JAxtar distance-training optimization PRs across accelerators. Use when optimizing heuristic or Q-function training throughput, memory footprint, optimizers, target dataset generation, or sampling loops.
---

# Profile, Triage, and Publish Distance-Training Optimizations

Deliver small, reviewable, evidence-backed distance-training optimization PRs
across `JAxtar` (and upstream `PuXle`/`Xtructure` push-down seams when owned
below). Check attached accelerators upfront (`jax.devices()`): when a GPU or
TPU is attached, verify deterministic equivalence and steady-state throughput
and memory locally before publishing Ready-for-Review PRs; when running
CPU-only, verify CPU equivalence and offline HLO/memory deltas before opening
Draft PRs. Follow `JAxtar/AGENTS.md` (protected tests, Korean PR bodies, local
`runs/` artifacts) and `CODING_STANDARDS.md` (package boundaries and
cross-repository ownership).

## 1. Pin Baseline and Run Phase 0 Production-Shape Profiling

1. Pin `JAxtar`, `PuXle`, and `Xtructure` SHAs plus JAX version and attached
   devices (`jax.devices()`). Inspect recent open and closed training PRs
   (`gh pr list --repo tinker495/JAxtar --state all --search "train" --limit 30`)
   so rejected defaults or prior ablations are never repeated.
2. Profile **production shapes** (not toy batch sizes) for 3–5 steady steps
   after 1 warmup step across representative presets (`rubikscube` +
   `resmlp-4m`: `diffusion_distance`, `davi`, `qlearning`):
   - Break down `get_datasets` (scramble, `unique_mask`, diffusion propagation,
     target network inference), `train_fn` (shuffle/gather, `value_and_grad`,
     optimizer/Newton-Schulz, diagnostics), and host scalars/logging, plus peak
     device memory.
   - Discard hypotheses immediately if micro-profiling shows no win on the
     target accelerator (for example, low-precision quantize/dequantize overhead
     exceeding matmul savings at the target model width).
   - Keep `from __future__ import annotations` out of standalone profiling
     scripts that declare inline `Xtructurable` classes (`Xtructure` evaluates
     field annotations eagerly).

**Done when:** Top measured bottlenecks are ranked in step time and memory, and
each surviving candidate maps cleanly to one isolated PR and owning repository.

## 2. Split into Track A (Lossless) vs Track B (Opt-in) Isolated Worktrees

Classify every candidate before writing code:

- **Upstream-library-first rule:** Before re-implementing or forking internals
  of `jax`, `flax`, `optax`, or other dependencies, inspect the installed
  official implementation and public API (native batch/axis specs, built-in
  transforms, or a thin adapter). Benchmark the minimal official-API wrapper
  against any custom re-implementation and keep custom code only when its
  measured marginal gain clearly outweighs duplication and maintenance cost.
- **Track A (Execution Equivalence — always-on Ready PR):** Strictly preserves
  the training algorithm, mathematical updates, and default quality. Scope each
  PR to one isolated hypothesis with disjoint files whenever possible.
- **Track B (Theoretically Grounded Opt-in — default untouched):** Changes
  numerical precision, sampling weights, or update dynamics (for example,
  lower-precision Newton-Schulz iterations or unique-state weighting). Must
  remain **opt-in behind a CLI/config flag** whose default reproduces `main`
  bit-for-bit, with explicit theoretical rationale.

Implement candidates in isolated worktrees under `runs/<study>/wt-*` (leaving
tracked repos clean and `tests/` untouched). Run all CPU-only gates
(`JAX_PLATFORMS=cpu`) per worktree before accelerator runs:
- `python .github/scripts/check_seam_leaks.py`
- `ruff check . && ruff format --check .`
- `python .github/scripts/check_types.py --base <parent_sha>`
- `timeout --foreground 180 env JAX_PLATFORMS=cpu PYTHONPATH=. <root>/.venv/bin/pytest tests`
- 1-step CPU CLI smoke via `PYTHONPATH=<worktree>:... python -c "from cli.train_commands import distance_train; distance_train()" ...`

**Done when:** Every worktree has a clean local commit passing all CPU gates
and zero edits under `tests/`.

## 3. Run Accelerator Verification (Gate 0, Reachability-Pruned `ABBA`, Stack Check)

Execute accelerator measurements **sequentially** under an exclusive
`fcntl.flock` lock (`runs/<study>/.gpu.lock`), launching **one fresh subprocess
per arm** (with `PYTHONPATH=<worktree>:<PuXle>:<Xtructure>` verified via
`module.__file__`) so allocator fragmentation, donated buffers, and JIT caches
never contaminate arms.

1. **Gate 0 (Deterministic Equivalence):** Run `base` vs `candidate` under
   `--xla_gpu_autotune_level=0` (on CUDA) and
   `JAX_DEFAULT_MATMUL_PRECISION=highest` across affected presets plus a
   non-fixed-target guardrail (`n-puzzle-random-3` with `-her` when touching
   target builders):
   - Track A: assert `max_loss_diff == 0.0` and `max_param_diff == 0.0` (or a
     documented floating-point reordering bound verified at higher precision
     `< 1e-5`).
   - Track B: assert default-off mode matches its parent `0.00e+00`, and opt-in
     mode passes short-horizon (e.g., 10-step) loss descent with `0` NaN/Inf.
2. **Reachability-Pruned `ABBA` Throughput & Peak Memory:**
   - Match benchmark scope to diff reachability: for `get_datasets`-only diffs,
     run steady-state `ds_only` `ABBA` on large-batch `diffusion_distance`
     (avoiding untouched `train_fn` passes) plus full `davi`/`qlearning` `ABBA`.
   - For `train_fn`/optimizer diffs, run full steady-state `ABBA` across `davi`,
     `qlearning`, and `diffusion_distance`.
   - Discard neutral or regressive candidates locally in `runs/<study>/REPORT.md`;
     never open PRs for losers.
3. **Combined Stack Check:** Merge all Track A KEEP winners into a temporary
   `wt-stack-a` worktree and verify 0-conflict merge, Gate 0 `0.00e+00`,
   additive `ABBA` speedup, and a short normal CLI verification run.

**Done when:** Every surviving PR has Gate 0 + `ABBA` evidence, losers are
discarded locally, and combined Track A stacking is verified.

## 4. Publish PRs and Hand Off Full-Convergence Ablations

1. Push only surviving KEEP branches and open one Korean `pr`-format PR per
   branch (`--body-file` under `$HOME` for snap `gh`, zero `/home/` or `runs/`
   paths). Stack dependent Track B PRs cleanly onto their Track A parent.
   - **Mandatory opt-in PR experiment CLI block:** Every Track B (opt-in) PR
     body must itself include a self-contained, copy-pasteable experiment shell
     list (`uv run distance_train ...` fenced `bash` block with `--logger wandb
     --logger-project <project> --run-name <arm>`, baseline + surviving
     pre-screened opt-in arms, and an arm-purpose table, omitting falsified
     modes) following
     [`../jaxtar-train-pr-bundle/references/matrix-and-template.md`](../jaxtar-train-pr-bundle/references/matrix-and-template.md)
     §3 (defaulting TD-only sweeps to the Stage-1 `diffusion_warmup` / Stage-2
     `td_from_warmup_*` split with global logger/LR step sync, and falling back
     to warmup-equivalence splits or integrated `diffusion_distance_warmup_*`
     when warmup itself changes), verified by 1-step CPU CLI smoke before
     publishing — regardless of whether a multi-PR bundle Draft PR is created.
2. For multiple surviving Track B opt-in PRs whose convergence quality should
   be compared jointly on one checkout, optionally build a compact W&B
   ablation bundle via
   [`../jaxtar-train-pr-bundle/SKILL.md`](../jaxtar-train-pr-bundle/SKILL.md),
   omitting modes already falsified or shown to be high-variance during
   short-horizon screening.
3. Remove all temporary worktrees and `$HOME` body files, confirm clean
   `git status --short` across `JAxtar`, `PuXle`, and `Xtructure`, and write the
   local verification report to `runs/<study>/REPORT.md`.

**Done when:** Verified PRs are live on GitHub, tracked repos are clean, and
`runs/<study>/REPORT.md` records measurement evidence and any follow-up W&B
ablation matrix.
