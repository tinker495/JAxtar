---
name: jaxtar-gpu-performance
description: Use when profiling shared JAxtar/PuXle/Xtructure GPU/TPU search kernel chains, pre-triaging and publishing verified optimization PRs on hardware (or offline drafts without hardware), or rebaselining drafts after merges or measurements.
---

# Investigate and Publish Accelerator Search Optimizations

Produce **general**, **caller-verified**, **owner-placed**, **honest-evidence** optimizations across the shared **`PuXle → Xtructure → JAxtar` JAX kernel chain** executed inside compiled search solvers. Target optimizations that generalize across puzzles or across a solver/runtime family; enter puzzle-aware leaf modules (`heuristic/*`, `puxle/puzzles/*`, single-puzzle preprocessing, or single-size branches) only when the user explicitly requests optimizing that specific puzzle. Follow each repository's `AGENTS.md` (locked `uv`, protected tests, Korean PR bodies, local `runs/` artifacts) and `CODING_STANDARDS.md` (package layer boundaries and cross-repository ownership), plus workspace `CONTEXT.md` for shared seams.

- **References:** Read [`references/evidence-and-mechanisms.md`](references/evidence-and-mechanisms.md) for the authoritative **Target Scope & Kernel-Chain Ownership Map**, Tier 1–4 evidence rubric, denominator discipline, offline XLA/PTX inspection artifacts, and hardware/scope failure mechanisms. Read [`../jaxtar-gpu-pr-triage/references/classification-and-harness.md`](../jaxtar-gpu-pr-triage/references/classification-and-harness.md) when physical GPU or TPU hardware is attached to run pre-PR triage and filtering.
- **Branching by hardware availability:** Check `jax.devices()` upfront. When a physical **GPU or TPU** is attached, run full hardware triage locally and open **Ready-for-Review PRs only for verified KEEP winners** formatted with the active `pr` skill. When running **CPU-only / offline**, open `[TierN]` **Draft PRs** with a **Triage Handoff Spec** for later physical-hardware adjudication via `/jaxtar-gpu-pr-triage`.

## 1. Pin Baseline, Recon 3-Repo History, and Trace the Kernel Chain

1. **Pin baseline:** Record `JAxtar`, `PuXle`, and `Xtructure` SHAs (both `uv.lock` pins and active sibling `main` checkouts, flagging any lock-vs-`main` or JAX-version drift), plus active JAX version, backend, precision, checkpoint, and dataset hashes. Isolate one algorithmic change on a fixed lock; separate dependency bumps into their own PR.
2. **Recon live repository history** across all three repositories scoped to the target subsystem/files so every run reflects recent merges, reverts, and rejected experiments:
   - **Local git (always run):** inspect recent commits, reverts, and `perf` changes touching the target paths in the owning repository (`JAxtar`, `PuXle`, or `Xtructure`):
     ```bash
     git log -n 20 --oneline -- <target_paths>
     git log -n 20 --oneline --grep='perf\|revert'
     ```
   - **GitHub PR & issue history:** Run the shared [PR history tool](scripts/pr_history.py) from the JAxtar root. Search by the mechanism or subsystem and include known PRs from the path log with repeated `--pr 'owner/repo#number'` arguments. The default search covers JAxtar, PuXle, and Xtructure.
     ```bash
     python .agents/skills/jaxtar-gpu-performance/scripts/pr_history.py --topic 'chunked evaluation'
     gh issue list --repo tinker495/JAxtar --state all --search "perf" --limit 10 --json number,state,title
     ```
     Use the [history report guide](references/evidence-and-mechanisms.md#using-pr-history) to decide which mechanisms to pursue, revisit, or drop. Cite the decision source and the exact denominator for any historical figure.
   - **Offline / shallow fallback:** when GitHub history is unreachable, record `GitHub closed-PR history: unavailable (offline)` in the handoff spec so hardware triage checks for prior rejections before benchmarking.
3. **Trace the shared JAX kernel chain and verify generality scope:** Read `config/algorithm_registry.py::SEARCH_ALGORITHM_CATALOG` directly. Inspect compiled solver HLO/PTX or CUPTI hotspots end-to-end and map each candidate bottleneck back to its **owning Python module** using the Target Scope & Kernel-Chain Ownership Map in [`references/evidence-and-mechanisms.md`](references/evidence-and-mechanisms.md). Confirm the hotspot lives in a **shared, puzzle-agnostic layer** (`puxle/core/*`, `xtructure/*`, `JAxtar/*`, `qfunction/*`, or shared neural runtime) unless the user explicitly requested a specific puzzle. Label every registered solver **affected**, **mode-gated** (`look_ahead_pruning`, `expansion_margin < inf`, reverse search, analytic vs neural), or **unaffected** (negative control).
4. **Run the locked CPU smoke and wire editable upstream sources when needed:**
   ```bash
   uv sync --locked --group dev
   JAX_PLATFORMS=cpu uv run --no-sync astar -p n-puzzle-3 -b 16 -m 8192 -w 0.6 -s 1
   uv run --no-sync benchmark --help
   ```
   When tracing or patching an upstream bottleneck in `PuXle` or `Xtructure`, use the workspace editable sibling checkout (`../PuXle`, `../Xtructure`) — or shallow-clone the owning repo's `main` locally and wire it editable into the validation environment — so downstream `JAxtar` callers compile and run the candidate directly.

**Done when:** All three repo SHAs, scoped 3-repo history findings (or explicit offline note), denominator-tagged prior figures, kernel-chain hotspot provenance (`PuXle`/`Xtructure`/`JAxtar`), generality scope confirmation, and a complete `SEARCH_ALGORITHM_CATALOG` reach matrix are recorded.

## 2. Falsify One General Hypothesis in the Owning Repository

1. Scope one PR to **one independently stackable, general optimization in its owning repository** (`tinker495/PuXle`, `tinker495/Xtructure`, or `tinker495/JAxtar`). Prefer root fixes in shared `PuXle` core, `Xtructure`, or `JAxtar` search core over downstream workarounds or single-puzzle/single-size specializations.
2. Verify package layer boundaries (`JAxtar/AGENTS.md`) and cross-repository invariant ownership (`CODING_STANDARDS.md#cross-repository-ownership`, `CONTEXT.md`), then run `python .github/scripts/check_seam_leaks.py` in the affected repository (plus workspace `.venv/bin/python tools/seam_leak_guard.py` when sibling checkouts are present).
3. Quantify removed work versus compensating cost at named shapes. Evaluate CUDA-Graph hazards under `helpers/jax_compile.py::SEARCH_COMPILER_OPTIONS` (`kCommandBuffer=1` with `CONDITIONAL,WHILE`) using the failure mechanisms in [`references/evidence-and-mechanisms.md`](references/evidence-and-mechanisms.md).
4. Verify edge invariants across the chain: transition legality, illegal-action preservation, and inverse-transition parity (`PuXle`), bitpack/unpack round-trip, padding-isolated hashing/dedup/slot allocation, and saturated-heap eviction (`Xtructure`), and active masks, first-winner/tie order, overflow/refill, empty/full batches, and trace fallback boundaries (`JAxtar`). Keep internal upstream optimizations contract-preserving so they land without downstream edits; if a public seam change is required, split into chained PRs (upstream PR first, followed by downstream `@main` lock refresh + caller PR). Request separate approval for any search-policy or solution-quality tradeoff.

**Done when:** Owning repository, `check_seam_leaks.py` pass, removed-vs-added work, CUDA-Graph risks, and applicable cross-chain edge invariants are verified.

## 3. Collect Honest Local Evidence (Hardware Triage vs Offline Compilation)

Check attached accelerators first (`python -c "import jax; print(jax.devices())"`):

- **Branch A — Physical GPU or TPU attached (Pre-PR Triage Mode):**
  1. Run the full hardware triage pipeline from [`../jaxtar-gpu-pr-triage/references/classification-and-harness.md`](../jaxtar-gpu-pr-triage/references/classification-and-harness.md) **locally before pushing branches or opening any PR**: isolated 3-repo overlays (`runs/<study>/`), Gate 0 bit-identical equivalence + owning-repo edge oracles (`--xla_gpu_autotune_level=0` on CUDA; deterministic precision on TPU), clean-telemetry counterbalanced `ABBA` passes across affected + guardrail + negative-control tracks, spin-free Peak VRAM / HBM `compiled.memory_analysis()`, causal attribution (`CB_ON` HLO/thunk + `CB_OFF` CUPTI on CUDA GPU; XLA HLO + `memory_analysis()` + JAX/XProf device time on TPU), and leave-one-out / add-on stack marginal utility across co-candidates.
  2. Apply the KEEP/HOLD/CLOSE matrix in [`../jaxtar-gpu-pr-triage/references/classification-and-harness.md`](../jaxtar-gpu-pr-triage/references/classification-and-harness.md) §1 locally. **Discard every CLOSE candidate locally** (regressions, sign-flips, uncompensated VRAM growth, neutral diffs without verified VRAM/compile wins, or subsumed co-candidates) — never push or open PRs for rejected hypotheses. Record rejected attempts only in the local `runs/<study>/REPORT.md`.
- **Branch B — CPU-only / offline (No target GPU or TPU attached):**
  1. **CPU equivalence:** Run baseline vs candidate through owning-repository edge oracles AND every affected downstream public `JAxtar` solver on identical inputs. Verify solved set, legal replayed actions, goal reach, exact bit-identical `solved_cost`/traces/workload counters against baseline, and report exact oracle coverage when a baseline bug blocks a builder.
  2. **Offline GPU compilation:** Compile the **actual downstream public `JAxtar` solver step** (including for `PuXle` and `Xtructure` patches) at **production search shapes** (`B=1000` and `B=4096`, `max_nodes=200k–1M`, plus `max_path_len=256/512` for ID-Stars — not toy `B=16` smoke shapes) for the target SM with production `SEARCH_COMPILER_OPTIONS`. Record optimized HLO (`*after_optimizations.txt`), combined `compiled.memory_analysis()` (`temp_size_in_bytes`, `output_size_in_bytes`, and their sum `temp + output`), final thunk counts from `*.thunk_sequence.txt` (`kCommandBuffer`, `kConditional`, `kWhile`, `kCopy`, `kCustomKernel`, `kCublasLtMatmul`), and PTX predication/atomics. For codec or container changes (`bitpack`, `unique`, `bgpq`), compare across all active bit-widths (`3/4/5`-bit) and batch sizes.
- **Explicit evidence tags (both branches):** Label every observation **CPU execution**, **Offline GPU compilation**, **Physical GPU**, or **Physical TPU**. Mark elapsed accelerator latency **unmeasured** until run on physical hardware.

**Done when:** On hardware, all candidates have passed Gate 0, clean-telemetry ABBA, spin-free memory, attribution, and stack LOO with losers filtered out locally; offline, owning-repo oracles and affected downstream callers pass equivalence with production-shape HLO/thunk/memory/PTX deltas logged and unmeasured latency marked explicitly.

## 4. Publish Verified PRs (or Offline Drafts)

- **Branch A — Physical GPU or TPU verified KEEP winners:**
  1. Open one **Ready-for-Review** PR per surviving KEEP winner in its **owning repository** (`tinker495/PuXle`, `tinker495/Xtructure`, or `tinker495/JAxtar`, naming its parent branch if stacked). Omit speculative `[TierN]` title prefixes and pre-hardware Triage Handoff Specs.
  2. Write the **Korean PR body** using the active `pr` skill template (`## Summary` with concise diff-sketch/call-tree/diagram, `## Evidence` with Before/After hardware ABBA table + Gate 0 + HLO/CUPTI or TPU attribution + stack LOO, `## Merge Danger` with `Door`, `Blast Radius`, and cross-repo `@main` `uv.lock` refresh or rebase order). Exclude all local `runs/` and `/home/` paths.
- **Branch B — CPU-only / offline candidates:**
  1. Assign `[TierN]` per [`references/evidence-and-mechanisms.md`](references/evidence-and-mechanisms.md): use `[Tier2]`–`[Tier4]` for pre-hardware latency hypotheses; reserve `Tier 1` for **material**, guaranteed structural resource reductions at production search shapes (multi-MiB or `>=5%` cut in combined `temp + output`, or per-step/per-path D2H sync, `kConditional`, or `kCopy` elimination on a hot path) while stating accelerator latency separately as `unmeasured` (keep sub-KiB scalar temp deltas and one-shot initialization kernel cuts in `Tier 3`–`Tier 4`).
  2. Open one **Draft** PR per patch in its **owning repository** (`tinker495/PuXle`, `tinker495/Xtructure`, or `tinker495/JAxtar`, naming its parent branch if stacked). Write the Korean PR body containing a **Triage Handoff Spec**:
     - Tier metric, evidence class, generality scope (shared layer vs user-requested target puzzle), owning repository, base/parent SHAs across `JAxtar`/`PuXle`/`Xtructure`, `uv.lock` SHA, and ownership verdict
     - Live 3-repo history recon findings (related merged/closed PRs reviewed, or `GitHub closed-PR history: unavailable (offline)`)
     - Kernel-chain hotspot provenance (`puxle.*` / `xtructure.*` / `JAxtar.*`), affected downstream callers, negative-control callers, and boundary/fallback tracks
     - Expected HLO/thunk/CUPTI signature, compensating cost, and CUDA-Graph risks
     - Comparison arms (standalone, parent, cross-repo stack/LOO, plus any chained downstream PR / `@main` lock refresh note) and explicit CLOSE criteria
- **Rebaselining (both branches):** After hardware feedback or merges land, repeat the Step 1 query with the known PRs pinned by number. Compare the new decision sources and SHAs against the previous study record. Re-rank, update, or close existing drafts against the new locks before opening new candidates. Re-read every published PR to confirm URL, draft/ready state, SHAs, and body formatting.

**Done when:** Only hardware-verified KEEP PRs (Branch A, Ready for Review in `pr` skill format) or offline triage-ready Draft PRs (Branch B) live in their owning repositories, pass static/seam/CPU gates, and match GitHub metadata.
