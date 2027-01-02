# Repository Guidelines

## Language and Review

Write repository documentation in English, including nested AGENTS.md files.
Use Korean for conversation, review comments, PR bodies, and local reports;
keep code, comments, identifiers, and commit messages in English.

Read [CODING_STANDARDS.md](CODING_STANDARDS.md) for documentation and code review.
Review findings are subject to the test ownership rules below.

Before changing a call across repositories, including a helper built from existing
public calls, identify the owner of the invariant and inspect its public API.
Before brainstorming, planning, or changing training defaults, search policies, or
CLI recipes, inspect recent open and closed PRs (`gh pr list --state all --search "<topic>"`)
alongside `git branch --list` and `git log` so rejected experiment defaults or local
work-in-progress are not overlooked.
Run `python .github/scripts/check_seam_leaks.py` in the affected checkout before
benchmarking or submitting the change. Before sign-off, apply both the
[intra-repository package boundary rules](CODING_STANDARDS.md#intra-repository-package-boundaries)
and the [ownership review](CODING_STANDARDS.md#cross-repository-ownership) to the final diff.

## Design and PR Workflow

- **Prototype on an experimental branch, then distill into clean `main` PRs:**
  For exploratory, speculative, or multi-feature work (such as architectural
  redesigns, cross-repository capabilities, or research benchmarks), implement
  and validate the full working prototype on an experimental branch (for
  example, `exp/<topic>`) off `origin/main` first, keeping local verification
  scripts and logs in Git-excluded storage. Once the prototype's utility is
  confirmed, push the `exp/<topic>` branch to `origin` as a reference snapshot
  and open a GitHub triage issue cataloging each candidate capability, its
  touched files, validation evidence, and caveats. Keep `main` free of bundled
  or speculative changes: distill each validated capability iteratively onto its
  own single-purpose branch off `origin/main` with focused verification,
  documentation, and user-authorized tests (under
  [Test Ownership and Change Permissions](#test-ownership-and-change-permissions)),
  and land it through an independent PR. If the prototype does not demonstrate
  durable value, record the negative result and do not open speculative `main`
  PRs.
- **Track multi-PR plans in GitHub issues, not repository Markdown:** Capture
  multi-PR roadmaps, triage checklists, and architectural plans as a canonical
  GitHub epic or triage issue linked to per-PR child issues rather than
  committing standalone design or plan `.md` files to the repository.

## Task Completion

At the end of every task, include a concrete tooling improvement PR proposal in
the final response. Give the PR a title, describe a manual step or risk observed
during the task, and explain the smallest change to the relevant tool or skill
and how to verify it. Link any matching PR, including one opened during the
task. Publish a tooling PR only when the user has authorized it.

## Package Architecture and Boundaries

JAxtar separates its puzzle-agnostic **Search core** from **Puzzle-agnostic layer**
infrastructure and the **Puzzle-aware layer** across eight top-level packages
(enforced by `.github/scripts/check_seam_leaks.py`):

| Package | Layer | Concrete `puxle` puzzles | Intra-repo dependency contract |
| --- | --- | --- | --- |
| `JAxtar` | Search core | Forbidden (`Puzzle` only) | Outbound intra-repo imports limited to `heuristic.heuristic_base` and `qfunction.q_base` (no bare dotted `import` binding parent packages) |
| `qfunction` | Puzzle-agnostic layer | Forbidden (abstract `puxle` contracts only) | Must not import `JAxtar` |
| `train_util` | Puzzle-agnostic layer | Forbidden (abstract `puxle` contracts only) | Must not import `JAxtar` or `neural_util` |
| `helpers` | Puzzle-agnostic layer | Forbidden (abstract `puxle` contracts only; `helpers/util.py` may read `puxle.__file__`) | May import `JAxtar` search traces/annotations (`helpers/path_steps.py`) and search compiler wrappers (`helpers/search_utils.py`) |
| `cli` | Puzzle-agnostic layer | Forbidden (abstract `puxle` contracts only) | May import `JAxtar` search specs/results |
| `heuristic` | Puzzle-aware layer | Allowed (via sanctioned top-level `puxle`) | Must not import `JAxtar` |
| `neural_util` | Puzzle-aware layer | Allowed (via sanctioned top-level `puxle`) | May import `train_util`; must not import `JAxtar` |
| `config` | Puzzle-aware layer | Allowed (via sanctioned `puxle` / `puxle.benchmark`) | Only `config/algorithm_registry.py` may import `JAxtar` |

Abstract `puxle` contracts allowed in the Puzzle-agnostic layer (`qfunction`, `train_util`,
`helpers`, `cli`) are `puxle.Puzzle`, `puxle.PuzzleMetadata`, `puxle.benchmark.Benchmark`,
`puxle.benchmark.BenchmarkSample`, and `puxle.core.trajectory`.

Never place puzzle-specific helpers under `JAxtar/` to share code between
`heuristic` and `neural_util`. Prefer small local helpers in the owning
puzzle-aware modules over violating layer direction or introducing cross-layer
cycles.

## Test Ownership and Change Permissions

- **Ownership & authorization:** Tests are user-owned executable product specifications. Agents may read and run them, but creating, modifying, deleting, moving, or regenerating any test or acceptance asset requires explicit user authorization for the affected scope and expected behavior; a feature, bug fix, refactor, or "make tests pass" request does not grant it.
- **Authorship & rationale:** Every test must name the user (never an agent) as its author and include comments explaining in detail why it was added.
- **Protected assets:** All test code, assertions, cases, parameters, expected values, fixtures, snapshots, golden data, reference results, independent validators/oracles, evaluation data, acceptance thresholds/tolerances, test collection/execution/exclusion settings, and CI validation steps — including internal unit tests, regression tests, and test enhancements.
- **Permitted:** Modify product implementations; propose test inputs, behavior, counterexamples, specification ambiguities, and the basis for expected results; keep temporary reproduction scripts and observation logs outside formal test directories, commits, and CI (passing them is not user approval or acceptance).
- **Prohibited:** Derive expected values or snapshots from current implementation output; weaken assertions, widen tolerances, drop cases, add `skip`/`xfail`, edit fixtures, or bypass validation to pass; detect test environments/inputs to hard-code answers or hide failures/violations/omissions; relax these protections for convenience.
- **Conflicts & reporting:** Investigate implementation defects first — failure alone does not prove a test wrong, and a test's existence alone does not prove user approval. On conflicting requirements or uncertain behavior, preserve tests, do not preserve incorrect product behavior, report reproduction input, actual result, conflict, and decision needed, and pause only dependent changes. Implement new tests only for user-authorized scope and behavior, and report tests actually run, unverified scope, remaining failures, and decisions needed.

## Public CLI changes

Prefer existing commands for feature verification. Add a top-level command, command
group, or standalone CLI entry point only when the user explicitly requests or
approves that interface.

When running CLI commands inside an isolated `git worktree` or overlay under a
shared editable `.venv`, avoid `.venv/bin/<cmd>`: `JAxtar/entrypoints.py` prepends
the editable package checkout root to `sys.path[0]` and shadows the worktree. Invoke
`PYTHONPATH=. <root>/.venv/bin/python -c "from cli.<module> import <fn>; <fn>()"`
from the worktree directory instead.

## Repository Independence and Validation

This repository owns its dependency updates and CI configuration. Git dependencies
on related repositories always track `@main`; `uv.lock` records the resolved
commits and `.github/scripts/check_runtime_contracts.py` verifies CUDA/TPU
accelerator lock separation, checkout-only packaging, registry contracts, export
resolution, CLI entrypoints, and lockfile contracts in CI. Local `uv sync`
installs `dev` and Linux `jax[cuda]` by default via
`[tool.uv].default-groups = ["dev", "cuda"]`; CPU CI and CPU-only development use
`uv sync --no-default-groups --group dev` (and `uv run --no-sync ...`), while TPU
environments use `uv sync --no-group cuda --extra tpu` (and `uv run --no-sync ...`
or `uv run --no-group cuda --extra tpu ...`).
A sibling editable checkout is not required.

Run the existing lint/format hooks, ty new-diagnostics comparison, and CPU
tests on each PR's latest commit as merge-required checks. Compare types against
the actual PR target revision, including a stacked PR's parent. Existing errors
remain visible: a passing new-diagnostics gate is distinct from a full type-check
pass. Product code is the initial typing scope; tests and documentation examples
are deferred. Run `uv run ty check` for the full report and
`uv run python .github/scripts/check_types.py --base origin/main` for the PR comparison.

Performance benchmarks and GPU/kernel/compiler validation run manually when the
user chooses, outside merge-required CI. For a performance experiment, agree on
inputs, settings, and quality/time/memory limits before measurement. Distinguish
main and PR-target baselines by commit SHA. Present search-policy changes and
their solution-quality tradeoffs for separate approval.

Keep reproduction scripts, independent validation tools, traces, diffs, and
reports in Git-excluded local storage; do not commit or upload them. Report tests
actually run, unverified scope, remaining failures, and decisions needed from
the user. Include a short normal CLI verification command and a local record.
For every opt-in PR (training, optimizer, loss, sampling, or search behavior
gated behind a non-default flag), include a copy-pasteable experiment CLI
command-list block (baseline vs. opt-in arms plus an arm-purpose table,
omitting pre-screened losers) directly in the PR body and verify representative
commands with a CLI smoke before publishing. Training PR sweeps follow
`.agents/skills/jaxtar-train-pr-bundle/references/matrix-and-template.md` §3
(pure `diffusion_distance` for model-capacity/architecture/head sweeps,
2-stage shared `diffusion_warmup` → `td_from_warmup_*` checkpoint reuse for TD
sweeps, and minimum-compute causal-stage sweeps for all other training
research).
