# Coding Standards & Code Review Rules

Authoring and review criteria for `JAxtar`. Keep repository documentation in English; write review comments and findings in Korean while keeping code identifiers and architecture terms in English.

## Documentation and Commenting

- Record *why* non-obvious invariants, algorithmic choices, or edge cases exist; let names, types, and CLI `--help` express *what* the code does.
- Keep chronological refactor notes and benchmark logs in Git-excluded local storage (`runs/`), out of repository `.md` files and comments.
- Preserve valid rationale comments and `# type: ignore` / `# noqa` / `# pragma` directives; delete obsolete comments and dead code.

## Structural Review Criteria

CI owns formatting and linting (`ruff`, `ruff format`, `check_seam_leaks.py`, `check_types.py`); omit mechanical findings from code review. Review suggestions do not authorize changes to protected tests (`AGENTS.md`).

- **Deep modules over shallow wrappers:** Flag duplicated concept ownership, shotgun surgery, delegation-only wrappers, and eroded stage boundaries. Prefer deleting code and narrowing interfaces over adding indirection.
- **Eliminate speculative generality and library forks:** Flag single-implementation interfaces, unused configuration options, and hand-written replacements or forked internals of standard-library or upstream dependencies (`jax`, `flax`, `optax`, etc.) for deletion. Check installed upstream public APIs (native batch/axis specs, built-in transforms, thin adapters) first; keep a custom reimplementation only when an explicit ablation proves a material gain that outweighs duplication and upstream maintenance cost.
- **Test invariants over config defaults:** Verify observable behavior and boundary validation (for example, rejecting invalid values) rather than echoing tunable configuration defaults (`Config().field == default`). Flag default-mirror assertions as redundant coupling that breaks when tuning defaults.
- **Test invariants at their owner:** When a provider rejects invalid input at its boundary, test that rejection once, in the repository and module that own it. Flag consumer guards and tests that repeat the same branch for deletion. Consumer tests cover the consumer's own behavior on valid input.
- **Keep monkeypatched test stubs extensible:** When a test replaces an internal builder or helper, accept optional keyword arguments (`**_kwargs`) or exercise the public seam so unrelated opt-in parameters do not break parallel PRs.
- **Evidence-first ordering:** Present findings in severity order with concrete evidence, and re-review commits added after a reviewed SHA before merging.

Use sanctioned public imports across packages and repositories. Run `.github/scripts/check_seam_leaks.py` for mechanical import violations.

## Intra-repository package boundaries

Keep `JAxtar/` strictly puzzle-agnostic as the **Search core**. Concrete puzzle
knowledge belongs only in `heuristic/`, `neural_util/`, and `config/` (see the
package contract table in [AGENTS.md](AGENTS.md#package-architecture-and-boundaries)).

- Do not move puzzle-specific helpers or coordinate/feature math into `JAxtar/`
  to share code between `heuristic/` and `neural_util/`, including during
  performance or research refactors.
- Evaluator and training packages (`heuristic`, `qfunction`, `neural_util`,
  `train_util`) must not import `JAxtar`; within `config/`, only
  `config/algorithm_registry.py` may wire `JAxtar` search builders.
- In every review and completion summary — including performance PRs — verify
  that newly added files and shared helpers sit in the owning package layer and
  do not leak concrete puzzle types into puzzle-agnostic packages.

## Cross-repository ownership

Trace each changed boundary operation from its caller to the documented public API, including helpers assembled entirely from public calls. Ask which repository must change if the provider changes its representation while preserving the public contract. A caller that must change with the representation has taken ownership of a provider invariant.

JAxtar selects search candidates, costs and priorities. PuXle owns puzzle transitions and state encodings. Xtructure owns hash probing, padding and duplicate-write resolution. Passing candidate slots, values and a mask to `xnp.update_on_condition` keeps these responsibilities separate. Constructing the table sentinel and electing a first writer in search code makes the caller depend on Xtructure's representation. Implement that operation in Xtructure, using its existing public API when it already expresses the intent.

In the review or completion summary, name the caller, the public API and the repository responsible for the invariant. For a violation, cite the offending call and the operation the owner should provide. Require that correction before approval, even when the import guard passes or a benchmark improves. For a diff with no affected boundary, state that once. Recheck changed calls on subsequent revisions.
