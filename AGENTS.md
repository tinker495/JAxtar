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
alongside `git log` so rejected experiment defaults are not reintroduced.
Run `python .github/scripts/check_seam_leaks.py` in the affected checkout before
benchmarking or submitting the change. Before sign-off, apply both the
[intra-repository package boundary rules](CODING_STANDARDS.md#intra-repository-package-boundaries)
and the [ownership review](CODING_STANDARDS.md#cross-repository-ownership) to the final diff.

## Package Architecture and Boundaries

JAxtar separates its puzzle-agnostic **Search core** from **Puzzle-agnostic layer**
infrastructure and the **Puzzle-aware layer** across eight top-level packages
(enforced by `.github/scripts/check_seam_leaks.py`):

| Package | Layer | Concrete `puxle` puzzles | Intra-repo dependency contract |
| --- | --- | --- | --- |
| `JAxtar` | Search core | Forbidden (`Puzzle` only) | Outbound intra-repo imports limited to `heuristic.heuristic_base`, `qfunction.q_base`, and `helpers.jax_compile` (no bare dotted `import` binding parent packages) |
| `qfunction` | Puzzle-agnostic layer | Forbidden (abstract `puxle` contracts only) | Must not import `JAxtar` |
| `train_util` | Puzzle-agnostic layer | Forbidden (abstract `puxle` contracts only) | Must not import `JAxtar` |
| `helpers` | Puzzle-agnostic layer | Forbidden (abstract `puxle` contracts only; `helpers/util.py` may read `puxle.__file__`) | May import `JAxtar` search traces/annotations (`helpers/path_steps.py`) |
| `cli` | Puzzle-agnostic layer | Forbidden (abstract `puxle` contracts only) | May import `JAxtar` search specs/results |
| `heuristic` | Puzzle-aware layer | Allowed (via sanctioned top-level `puxle`) | Must not import `JAxtar` |
| `neural_util` | Puzzle-aware layer | Allowed (via sanctioned top-level `puxle`) | Must not import `JAxtar` |
| `config` | Puzzle-aware layer | Allowed (via sanctioned `puxle` / `puxle.benchmark`) | Only `config/algorithm_registry.py` may import `JAxtar` |

Abstract `puxle` contracts allowed in the Puzzle-agnostic layer (`qfunction`, `train_util`,
`helpers`, `cli`) are `puxle.Puzzle`, `puxle.PuzzleMetadata`, `puxle.benchmark.Benchmark`,
`puxle.benchmark.BenchmarkSample`, and `puxle.core.trajectory`.

Never place puzzle-specific helpers under `JAxtar/` to share code between
`heuristic` and `neural_util`. Prefer small local helpers in the owning
puzzle-aware modules over violating layer direction or introducing cross-layer
cycles.

## Test Ownership and Change Permissions

Tests are executable product specifications owned by the user. Agents may read
and run them. Creating, modifying, deleting, moving, or regenerating tests or
acceptance assets requires explicit user authorization for the affected scope
and expected behavior. A feature, bug fix, refactor, or request to make tests pass
does not by itself grant that authorization.

Every test must name its author, who must be the user rather than an agent, and
include comments explaining in detail why the test was added.

Protected assets include assertions, cases, parameters, expected values,
fixtures, snapshots, golden data, reference results, independent validators and
oracles, evaluation data, acceptance thresholds and tolerances, test collection,
execution and exclusion settings, and CI validation steps. Internal unit tests,
regression tests, and test enhancements receive the same protection.

Agents may modify product implementations, propose test inputs and behavior
with a basis for expected results, and create temporary reproduction code or
observation logs outside formal test directories. Keep temporary validation
code out of commits, CI, and formal tests. Passing temporary checks does not
constitute user approval or satisfaction of acceptance criteria.

Do not derive expected values from current implementation output, weaken
assertions, widen tolerances, remove cases, add skip/xfail, change fixtures, or
bypass validation to make tests pass. Do not detect test environments or specific
inputs to hard-code answers or hide failures, violations, or omissions. Do not
relax these protections for convenience.

Investigate implementation defects first when tests fail. A failure alone does
not prove a test is wrong; a test's existence alone does not prove the user
approved it. If requirements conflict or expected behavior is uncertain, report
the reproduction input, actual result, conflicting requirements, and the user's
decision needed. Preserve the tests and pause only dependent changes. Do not
preserve incorrect product behavior to satisfy a conflicting test. Implement
new tests only after the user authorizes their scope and expected behavior.

## Public CLI changes

Prefer existing commands for feature verification. Add a top-level command, command
group, or standalone CLI entry point only when the user explicitly requests or
approves that interface.

## Repository Independence and Validation

This repository owns its dependency updates and CI configuration. Git dependencies
on related repositories always track `@main`; `uv.lock` records the resolved
commits and `.github/scripts/check_runtime_contracts.py` verifies default Linux
CUDA packaging, export resolution, CLI entrypoints, and lockfile contracts in CI.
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
