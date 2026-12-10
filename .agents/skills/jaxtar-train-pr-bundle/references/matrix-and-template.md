# Training PR Bundle Matrix Rules and Draft PR Template

Disclosed reference for `jaxtar-train-pr-bundle`. Consult when selecting training PRs, resolving merge conflicts, designing the preset-first shell matrix, or formatting the Korean Draft PR body.

## 1. Cohort Inclusion & Refresh Rules

| Category | Handling | Notes |
| --- | --- | --- |
| **Training algorithm / loss / target / sampling / optimizer PR** (`train_util/`, `cli/train_commands/`, `heuristic/neuralheuristic/`, `qfunction/neuralq/`, `config/train_presets.py`, `config/pydantic_models.py`) | **Include** | Primary candidates for the bundle. |
| **Neural architecture / blueprint PR** (`neural_util/basemodel/`, `neural_util/blueprints/`, `neural_util/encoders.py`) | **Include if active (non-archive)** | Exclude explicitly archived experiments (e.g., `(archive)` in title) unless requested. |
| **Search-only, benchmark-only, CI/lint, docs-only PR** | **Exclude** | Leave untouched; note briefly in the confirmation summary if ambiguous. |
| **Existing `[DO NOT MERGE]` bundle Draft PR** (`headRefName` matching `exp/train-pr-bundle-*`) | **Never merge into another bundle** | Reuse as the target for **refresh mode** when updating the same experiment bundle. |
| **User-specified local or remote branch** | **Include** | Pin its exact commit SHA (`git rev-parse <ref>`) and record the branch name in the PR table. |

When an open PR targets another feature branch rather than `main` (stacked PR), merge its parent first or confirm with the user before including it.

## 2. Merge Conflict Classification

- **Trivial additive conflict (resolve and document):**
  - Adjacent new fields in `config/pydantic_models.py` (`DistTrainOptions`) or `cli/options.py` (`TrainArgs`).
  - Adjacent imports or keyword-argument forwarding in `cli/train_commands/dist_train_command.py`, `train_util/distance_train_builder.py`, or `train_util/sampling.py`.
  - Keep every PR's fields, validators, and wiring intact, and record `<file>: <what was combined>` in the PR body's conflict section.
- **Semantic conflict (stop and ask user):**
  - Two PRs rewrite the same Bellman target formula, loss computation, or sampling order in mutually incompatible ways.
  - Two PRs change the same default hyperparameter to conflicting values.
  - Pause before pushing, summarize the exact conflict and affected PRs in Korean, and ask the user whether to drop one PR or choose a precedence rule.

## 3. Experiment Shell Matrix Rules

Always inspect the merged worktree's `config/train_presets.py` and `neural_util/blueprints/` rather than relying on memory.

### Preset (`-pre`) Selection
1. Use the shared warmup diffusion preset as the default base whenever available:
   - `heuristic`: `-pre diffusion_distance_warmup_davi`
   - `qfunction`: `-pre diffusion_distance_warmup_qlearning`
2. Override `-pre` only when a bundled PR specifically tests another preset (e.g., pure `davi`, `qlearning`, `diffusion_distance`) or introduces a new preset in `config/train_presets.py`.
3. Omit options whose values already match the chosen preset (`-s`, `-db`, `-dmb`, `-ui`, `--label`, `--warmup-ratio`); pass only flags that introduce or override a different value (for example, an explicit `--warmup-ratio 0.2` arm when ablating warmup ratio).

### Puzzle (`-p`) and Compact Blueprint (`-bp`) Selection
1. Default puzzle is `rubikscube`. Add an extra puzzle track only when a bundled PR targets a puzzle property absent in `rubikscube` (for example, directed/dead-end transitions such as `sokoban`, or random-goal `-her` variants `*-random`).
2. Within `neural_util/blueprints/<puzzle>/`, pick the **smallest representative parameter-size variant** (e.g., `rubikscube/resmlp-4m` instead of `rubikscube/resmlp`; for a new backbone PR that provides both a compact and full YAML, pick the compact `*-4m` YAML).

### Arm Density & Component Routing
- **Pre-screened arm selection:** Keep lossless execution-only PRs already verified bit-identical (`Gate 0`) globally active on the shared baseline rather than duplicating redundant full-training runs; omit unscreened grid sweeps and focus each opt-in PR on its 1–2 highest-signal arms backed by short-horizon throughput and stability checks.
- **Tracks:** always include `heuristic` when any bundled PR affects heuristic or shared training. Add a `qfunction` track only when at least one bundled PR introduces Q-specific behavior (e.g., Double Expected SARSA with `-ddn`, Q-action masking, or Q-only dataset logic).
- **Per-track arms:**
  1. **Baseline (1 arm):** shared `-p`, `-pre`, `-bp`, `--logger wandb --logger-project <project> --run-name <baseline_name>` with zero experimental flags.
  2. **Per-PR opt-in arms (1–2 per PR):** select representative knob values from the PR's own description/ablations (not arbitrary sweeps). For an architecture PR, swap `-bp` to the new compact blueprint.
  3. **Always-on runtime/infrastructure PRs:** do not add redundant identical commands; mark them as globally active across all arms in the PR table (and note hardware requirements such as multi-GPU when relevant).
  4. **Compatible combined arm (1 arm):** combine all mutually compatible opt-in feature flags on the same track to check synergy or interference. Omit any pair rejected by `DistTrainOptions` / `resolve_train` validators and state the exclusion in the PR body.

### Logger Project & Run Naming
- `--logger-project`: `jaxtar-train-bundle-<YYYYMMDD>` by default, or `jaxtar-train-<topic>-<YYYYMMDD>` when the user specifies a topic.
- `--run-name` (`-rn`): short, unique, path-safe identifier (letters, digits, `-`, `_`, `.`; no spaces, `/`, `\`, or `..`).
  - Single track: `baseline`, `pr<num>-<short-knob>`, `combo-<num1>-<num2>`.
  - Multiple tracks (`heuristic` + `qfunction` or multiple puzzles): prefix with `h-` / `q-` (or `<puzzle>-`), e.g., `h-baseline`, `q-baseline`, `q-pr<num>-<short-knob>`.

### Command Format
- One self-contained `uv run distance_train ...` command per line inside a fenced `bash` block (no shell variable interpolation required to copy a single line, and safe to execute top-to-bottom as a batch).
- Consistent argument order:
  ```text
  uv run distance_train <heuristic|qfunction> -p <puzzle> -pre <preset> -bp <compact-blueprint> --logger wandb --logger-project <project> --run-name <arm> [<delta-flags>...]
  ```

## 4. Korean Draft PR Body Template

Write the Draft PR body in Korean (keeping CLI flags, identifiers, presets, and blueprint names in English). Omit all local `/home/` and `runs/` paths.

````markdown
> [!WARNING]
> **[DO NOT MERGE] 통합 학습 실험 전용 Draft PR**
> 여러 학습 관련 PR/브랜치를 한 브랜치에서 일괄 검증하기 위한 실험 세팅입니다. 개별 PR의 유지/수정/머지는 W&B 결과 확인 후 각 원본 PR에서 별도로 진행합니다.

- **기준 `origin/main` SHA:** `<main_sha>`
- **통합 브랜치:** `exp/train-pr-bundle-<slug>`
- **공통 W&B 프로젝트 (`--logger-project`):** `<logger_project>`

## 포함된 PR / 브랜치

| PR / 브랜치 | 고정 HEAD SHA | 핵심 변경 및 주요 CLI 플래그 | 적용 범위 |
| --- | --- | --- | --- |
| `#<num>` (`<branch>`) | `<short_sha>` | `<summary & flags>` | `heuristic` / `qfunction` / 전체 공통 |

## 머지 충돌 및 호환성 메모

- **머지 충돌:** 충돌 없음 _(또는 파일별 가산 충돌 해결 내역 1줄 요약)_
- **비호환 조합 제외:** 해당 없음 _(또는 검증기상 제외된 조합과 사유)_

## 사전 검증 (CPU)

- `check_seam_leaks.py`: PASS
- `ruff check .`: PASS
- `check_types.py --base origin/main`: PASS (신규 진단 0건)
- `pytest` (번들 테스트): `<N> passed`
- 대표 커맨드 CLI 파싱 및 1-step CPU 스모크: PASS

## 실험 쉘 리스트

### Heuristic (`-pre diffusion_distance_warmup_davi`, `-bp rubikscube/resmlp-4m`)

```bash
uv run distance_train heuristic -p rubikscube -pre diffusion_distance_warmup_davi -bp rubikscube/resmlp-4m --logger wandb --logger-project <logger_project> --run-name baseline
uv run distance_train heuristic -p rubikscube -pre diffusion_distance_warmup_davi -bp rubikscube/resmlp-4m --logger wandb --logger-project <logger_project> --run-name pr<num>-<knob> <delta-flags>
uv run distance_train heuristic -p rubikscube -pre diffusion_distance_warmup_davi -bp rubikscube/resmlp-4m --logger wandb --logger-project <logger_project> --run-name combo-<a-b> <combined-delta-flags>
```

| `--run-name` | 대상 PR | 확인 목적 |
| --- | --- | --- |
| `baseline` | 공통 기준선 | 프리셋 기본 성능 (상시 적용 PR 포함) |
| `pr<num>-<knob>` | `#<num>` | `<단독 효과 확인 요약>` |
| `combo-<a-b>` | `#<a>` + `#<b>` | `<병합 시너지/간섭 확인 요약>` |
````

Include a `### Q-Function (...)` subsection in the same format only when the cohort has Q-specific changes.
