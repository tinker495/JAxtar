---
name: jaxtar-train-pr-bundle
description: Bundle JAxtar training PRs or branches into one experimental Draft PR with a preset-first W&B training command matrix.
disable-model-invocation: true
---

# Bundle Training PRs into an Experimental Draft PR

Combine multiple JAxtar training PRs or branches onto a single non-mergeable `[DO NOT MERGE]` Draft PR branch so a GPU/TPU run can check out one revision and execute a unified W&B training matrix. Follow `JAxtar/AGENTS.md` (keep tracked repos clean, preserve protected tests, write GitHub PR bodies in Korean) and `JAxtar/CODING_STANDARDS.md` (package boundaries and cross-repository ownership).

- **Reference:** Read [`references/matrix-and-template.md`](references/matrix-and-template.md) for cohort inclusion criteria (§1), conflict classification (§2), preset-first compact-blueprint matrix and naming rules (§3), and the Korean Draft PR body template (§4).

## 1. Scope Cohort and Confirm Plan

1. **Sync remotes and list candidates:** run `git fetch origin` inside `JAxtar/`, record the exact `origin/main` SHA (`<base_main_sha>`), and list open PRs compactly with `--jq` (avoiding 25+ KB file-diff dumps), plus any user-supplied local or remote branches:
   ```bash
   gh pr list --repo tinker495/JAxtar --state open --limit 30 \
     --json number,title,isDraft,headRefName,baseRefName,headRefOid,mergeable,files \
     --jq '.[] | "#\(.number) [\(.mergeable)] draft=\(.isDraft) \(.headRefName) (\(.headRefOid[0:8])) files=\([.files[].path] | join(",")) — \(.title)"'
   ```
2. **Filter cohort and pick mode (`create` vs `refresh`):** apply the inclusion/exclusion rules in [`references/matrix-and-template.md`](references/matrix-and-template.md) §1 (use the exact user-specified set when provided; detect refresh mode when an open bundle Draft PR already exists for the target branch/topic).
3. **Inspect diffs and PR descriptions** (`gh pr view <num>` / `git diff origin/main...<ref>`) to extract added CLI flags, opt-in vs always-on behavior, boundary-validator incompatibilities, and affected tracks (`heuristic`, `qfunction`, or both).
4. **Confirm before mutating branches or GitHub:** unless the user already supplied a fixed list of PRs/branches, present the proposed cohort (refs, pinned HEAD SHAs, mode, merge order, exclusions) and wait for approval.

**Done when:** `origin/main` SHA, every target PR/branch ref and pinned HEAD SHA, mode (`create` or `refresh`), and merge order are confirmed.

## 2. Synthesize or Refresh Integration Branch in an Isolated Worktree

1. **Create an isolated worktree from the confirmed `<base_main_sha>`** using an absolute path under Git-excluded local storage (e.g., `<root>/runs/train-pr-bundle-wt-<slug>`) so `git -C JAxtar` and subsequent workspace commands resolve the exact same path and tracked `JAxtar/` stays untouched:
   - Create mode (verify local branch `exp/train-pr-bundle-<slug>` does not already exist; never silently reset an existing local branch):
     ```bash
     git -C JAxtar worktree add -b "exp/train-pr-bundle-<slug>" "<abs_worktree_dir>" "<base_main_sha>"
     ```
   - Refresh mode (only after confirming the existing `exp/train-pr-bundle-<slug>` Draft PR branch in Step 1, reset cleanly from `<base_main_sha>` so dropped PRs leave zero residue):
     ```bash
     git -C JAxtar worktree add -B "exp/train-pr-bundle-<slug>" "<abs_worktree_dir>" "<base_main_sha>"
     ```
2. **Merge each pinned SHA sequentially** with `git merge --no-ff --no-edit <head_sha>` so `git log --first-parent` records each bundled PR cleanly.
3. **Handle conflicts per [`references/matrix-and-template.md`](references/matrix-and-template.md) §2:** resolve and log trivial additive conflicts while keeping every PR's logic intact; pause and ask the user on any semantic conflict.
4. Keep the bundle branch strictly code-only; store temporary worktrees, logs, and PR body files outside the commit history.

**Done when:** Every confirmed PR/branch SHA is merged onto `origin/main` with zero conflict markers and all conflict resolutions are recorded.

## 3. Build the Preset-First, Compact-Blueprint Shell Matrix

Inspect `config/train_presets.py` and `neural_util/blueprints/` **inside `<abs_worktree_dir>`** (capturing any presets or blueprints added by bundled PRs), then draft the copy-pasteable `uv run distance_train ...` command list and arm summary table strictly following [`references/matrix-and-template.md`](references/matrix-and-template.md) §3 (pure `diffusion_distance` for model-capacity/architecture/head research, 2-stage shared `diffusion_warmup` → `td_from_warmup_*` checkpoint reuse for TD research, minimum-compute causal-stage sweeps for all other training research, smallest representative blueprint `-bp`, unified `--logger wandb --logger-project <project> --run-name <arm>`, balanced arm density, and explicit notes for always-on PRs and skipped incompatible pairs).
Exclude arms already falsified or shown to be high-variance/regressive during pre-screening (`jaxtar-train-performance`), and separate facts already established by deterministic equivalence or short-horizon throughput checks from the full-convergence questions that require a full training run.

**Done when:** Every bundled PR is accounted for (by an explicit arm or global-invariant note), every arm has a unique path-safe `--run-name` under one shared `--logger-project`, and the full command list is drafted for Step 4 validation.

## 4. Run Fast CPU Pre-Publish Gates

Execute all gates with `cwd=<abs_worktree_dir>` using workspace `<root>/.venv` and `PYTHONPATH=.` so editable `.venv` entrypoints (`distance_train` resolves via `JAxtar/entrypoints.py` back to tracked `JAxtar/`) cannot shadow the worktree:

1. **Seam, lint, format, and type gates:**
   ```bash
   (cd "<abs_worktree_dir>" && "<root>/.venv/bin/python" .github/scripts/check_seam_leaks.py)
   (cd "<abs_worktree_dir>" && "<root>/.venv/bin/ruff" check . && "<root>/.venv/bin/ruff" format --check .)
   (cd "<abs_worktree_dir>" && "<root>/.venv/bin/python" .github/scripts/check_types.py --base "<base_main_sha>")
   ```
2. **Bundled test suite:** run `(cd "<abs_worktree_dir>" && timeout --foreground 180 env JAX_PLATFORMS=cpu PYTHONPATH=. "<root>/.venv/bin/pytest" tests)` while leaving protected tests untouched.
3. **Matrix CLI & 1-step CPU smoke:** validate representative single-PR and combined commands drafted in Step 3 from a temporary `cwd` outside `<abs_worktree_dir>` (so `runs/` never dirties the worktree) with `PYTHONPATH="<abs_worktree_dir>"` and explicit subcommand, matrix flags, and CPU smoke overrides after `-c`:
   ```bash
   (mkdir -p "<root>/runs/_bundle_smoke_cwd" && cd "<root>/runs/_bundle_smoke_cwd" && \
     timeout --foreground 180 env JAX_PLATFORMS=cpu PYTHONPATH="<abs_worktree_dir>" \
     "<root>/.venv/bin/python" -c "from cli.train_commands import distance_train; distance_train()" \
     heuristic -p rubikscube -pre diffusion_distance_warmup_davi -bp rubikscube/resmlp-4m \
     -s 1 -db 64 -dmb 64 -tmb 32 -ec 0 --accuracy-eval-count 0 \
     --logger none --logger-project "<project>" --run-name "<arm>" <delta-flags>)
   ```
   Remove `<root>/runs/_bundle_smoke_cwd` afterward; keep validation runs on `--logger none` (avoid initializing Aim inside self-deleting temporary directories).
4. **Commit integration fixes and handle cross-PR test mock drift:** if a merge-integration error requires edits inside `<abs_worktree_dir>`, commit the fix onto the bundle branch and re-run the affected gates on that exact commit before pushing. When two individually valid PRs fail only because one PR's test monkeypatch lacks a new optional keyword argument added by another PR, confirm production behavior via CPU smoke, leave protected tests untouched unless the user explicitly authorizes adapting the mock on the bundle branch, and document the merge-order note in the Draft PR body. If a failure comes from a genuine defect inside an upstream PR, report it to the user and decide whether to exclude that PR before publishing.

**Done when:** Worktree has a clean `git status` on the exact commit to be pushed, and seam guard, lint/format, type-diff, pytest, and matrix CLI validation all pass on that commit.

## 5. Push and Publish (or Refresh) the Korean Draft PR

1. **Push the integration branch:**
   - Create mode: `git -C "<abs_worktree_dir>" push -u origin "exp/train-pr-bundle-<slug>"`
   - Refresh mode: confirm the target branch is strictly an `exp/train-pr-bundle-*` branch owned by the open Draft PR, then pin the lease to the approved `headRefOid` recorded in Step 1:
     `git -C "<abs_worktree_dir>" push --force-with-lease="exp/train-pr-bundle-<slug>:<approved_head_sha>" origin "exp/train-pr-bundle-<slug>"`
2. **Render the Korean Draft PR body** using [`references/matrix-and-template.md`](references/matrix-and-template.md) §4 into a temporary file under `$HOME` (compatible with snap `gh`), omitting all local `runs/` and `/home/` paths.
3. **Create or update the Draft PR** (keep Draft; never mark Ready for Review):
   - Create mode: `gh pr create --repo tinker495/JAxtar --draft --base main --head "exp/train-pr-bundle-<slug>" --title "[DO NOT MERGE] exp(train): <short Korean summary>" --body-file "<body_file>"`
   - Refresh mode: `gh pr edit <pr_num> --repo tinker495/JAxtar --body-file "<body_file>"` (confirm `isDraft == true`).
4. **Clean up local temporaries:** remove `<abs_worktree_dir>` (`git -C JAxtar worktree remove --force "<abs_worktree_dir>"`), delete `<body_file>`, and verify `git -C JAxtar status --short` is empty.

**Done when:** The `[DO NOT MERGE]` Draft PR is published or refreshed with pinned SHAs, conflict notes, CPU gate results, and the verified W&B shell matrix, the Draft PR URL is reported to the user, and tracked repos are clean.
