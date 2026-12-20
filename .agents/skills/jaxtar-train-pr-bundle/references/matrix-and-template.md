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

### Preset (`-pre`) Selection and Experiment-Efficiency Policy

Design every training sweep for **maximum experimental efficiency per compute hour**: match `-pre` strictly to the causal stage under test, amortize shared stages via checkpoints, and never pay for unaffected stages or redundant warmup runs.

| Research Category | Canonical Preset & Sharing Rule | Rationale |
| --- | --- | --- |
| **Model capacity / architecture / representation / head / supervised fitting** (new backbones, encoders, heads such as `HLGHead`, width/depth scaling, supervised fitting capacity) | **Pure `-pre diffusion_distance` only** (`label="diffusion"`, `steps=1250`) | Isolates representation capacity, optimization fit, and head synergy without TD bootstrap non-stationarity, target-network variance, or wasted TD stages. |
| **TD learning research** (backup operators, Bellman targets, double-Q / target update schedules, TD loss/consistency terms, TD-phase sampling) | **2-stage shared warmup:** Stage-1 `-pre diffusion_warmup --output-checkpoint <path>` once per track (or per warmup equivalence class with `>= 2` TD arms) → Stage-2 `-pre td_from_warmup_davi` / `-pre td_from_warmup_qlearning --checkpoint <stage1_path>` | Runs the 500-step Diffusion warmup once and branches all TD arms from identical Stage-1 weights (`stage1_checkpoint_sha256`), cutting total GPU time while preserving `log_step_offset=500`, `lr_step_offset=1024000`, synced `target_*`, and non-overlapping PRNG folding (`opt_state` starts fresh). |
| **All other training research** (diffusion/dataset sampling, optimizer/LR/regularization, cold-start TD, mixed cohorts) | **Minimum-compute causal-stage preset:** `-pre diffusion_distance` for diffusion/supervised hypotheses; Stage-1/Stage-2 equivalence classes for mixed TD cohorts; `-pre davi` / `-pre qlearning` only when explicitly studying no-warmup cold-start TD; integrated `-pre diffusion_distance_warmup_*` **only** for `--warmup-ratio` ablations or single-arm warmup-modifying TD runs | Eliminates wasted compute on unaffected stages, prevents repeated identical warmup work, and concentrates full-run compute on high-signal arms. |

Operational rules:
1. **Stage-1 checkpoint protection:** pass a deterministic `--output-checkpoint <path>` on Stage-1 and omit `--overwrite-checkpoint` in routine re-runs so shared Stage-1 weights cannot be clobbered. Omit `-bp` on Stage-2 because the architecture restores from `--checkpoint`.
2. **Warmup equivalence classes:** whenever a TD sweep also varies warmup inputs (for example, testing multiple TD arms across two architectures or heads), emit one shared Stage-1 `--output-checkpoint` per distinct warmup class that feeds `>= 2` downstream TD arms. Reserve integrated `-pre diffusion_distance_warmup_*` strictly for `--warmup-ratio` ablations or single-arm warmup variants with nothing to amortize.
3. **Omit preset-default flags:** omit options whose values already match the chosen preset (`-s`, `-db`, `-dmb`, `-ui`, `--label`, `--warmup-ratio`, `-ec`, `--accuracy-eval-count`, `--log-step-offset`, `--lr-step-offset`, or unchanged `HLGHead` defaults); pass only flags that introduce or override a different value.
4. **Compact-first, high-signal pruning:** start on the smallest representative blueprint (`*-4m`) and canonical puzzle (`rubikscube`), keep lossless (`Gate 0`) PRs globally active on baseline instead of duplicating arms, drop pre-screened losers/high-variance modes locally, and defer full-scale (`14.5M`) or secondary-puzzle tracks until compact runs justify them.

### Puzzle (`-p`) and Compact Blueprint (`-bp`) Selection
1. Default puzzle is `rubikscube`. Add an extra puzzle track only when a bundled PR targets a puzzle property absent in `rubikscube` (for example, directed/dead-end transitions such as `sokoban`, or random-goal `-her` variants `*-random`).
2. Within `neural_util/blueprints/<puzzle>/`, pick the **smallest representative parameter-size variant** (e.g., `rubikscube/resmlp-4m` instead of `rubikscube/resmlp`; for a new backbone PR that provides both a compact and full YAML, pick the compact `*-4m` YAML).

### Arm Density & Component Routing
- **Pre-screened arm selection:** Keep lossless execution-only PRs already verified bit-identical (`Gate 0`) globally active on the shared baseline rather than duplicating redundant full-training runs; omit unscreened grid sweeps and focus each opt-in PR on its 1–2 highest-signal arms backed by short-horizon throughput and stability checks.
- **Tracks:** always include `heuristic` when any bundled PR affects heuristic or shared training. Add a `qfunction` track only when at least one bundled PR introduces Q-specific behavior (e.g., Double Expected SARSA with `-ddn`, Q-action masking, or Q-only dataset logic).
- **Per-track arms:**
  1. **Baseline (1 arm):** shared `-p`, `-pre`, `--checkpoint <stage1_path>` (or `-bp <compact-blueprint>` for Stage-1 / integrated fallback; never combine `--checkpoint` with `-bp`), `--logger wandb --logger-project <project> --run-name <baseline_name>` with zero experimental flags.
  2. **Per-PR opt-in arms (1–2 per PR):** select representative knob values from the PR's own description/ablations (not arbitrary sweeps). For an architecture PR, swap `-bp` to the new compact blueprint.
  3. **Always-on runtime/infrastructure PRs:** do not add redundant identical commands; mark them as globally active across all arms in the PR table (and note hardware requirements such as multi-GPU when relevant).
  4. **Compatible combined arm (1 arm):** combine all mutually compatible opt-in feature flags on the same track to check synergy or interference. Omit any pair rejected by `DistTrainOptions` / `resolve_train` validators and state the exclusion in the PR body.

### Logger Project & Run Naming
- `--logger-project`: `jaxtar-train-bundle-<YYYYMMDD>` by default, or `jaxtar-train-<topic>-<YYYYMMDD>` when the user specifies a topic.
- `--run-name` (`-rn`): short, unique, path-safe identifier (letters, digits, `-`, `_`, `.`; no spaces, `/`, `\`, or `..`).
  - Single track: `baseline`, `pr<num>-<short-knob>`, `combo-<num1>-<num2>`.
  - Multiple tracks (`heuristic` + `qfunction` or multiple puzzles): prefix with `h-` / `q-` (or `<puzzle>-`), e.g., `h-baseline`, `q-baseline`, `q-pr<num>-<short-knob>`.

### Command Format
- Present **Stage-1 (run once)** and **Stage-2 (per-arm branch)** in separate fenced `bash` blocks so re-running a single Stage-2 arm never overwrites Stage-1 and every arm shares the exact same `stage1_checkpoint_sha256`.
- One self-contained `uv run distance_train ...` command per line (no shell variable interpolation required to copy a single line, and safe to execute top-to-bottom as a batch).
- Consistent argument order:
  - Model capacity / architecture / head / pure diffusion sweeps (`-pre diffusion_distance`):
    ```text
    uv run distance_train <heuristic|qfunction> -p <puzzle> -pre diffusion_distance -bp <compact-blueprint> --logger wandb --logger-project <project> --run-name <arm> [<delta-flags>...]
    ```
  - Stage-1 (shared warmup for TD sweeps, run once per track or warmup equivalence class):
    ```text
    uv run distance_train <heuristic|qfunction> -p <puzzle> -pre diffusion_warmup -bp <compact-blueprint> --output-checkpoint <stage1-ckpt-path> --logger wandb --logger-project <project> --run-name <stage1-name>
    ```
  - Stage-2 (per-arm TD branch, global logger & LR step sync):
    ```text
    uv run distance_train <heuristic|qfunction> -p <puzzle> -pre <td_from_warmup_davi|td_from_warmup_qlearning> --checkpoint <stage1-ckpt-path> --logger wandb --logger-project <project> --run-name <arm> [<delta-flags>...]
    ```
  - Integrated fallback (only for `--warmup-ratio` ablations or single-arm warmup-modifying TD runs):
    ```text
    uv run distance_train <heuristic|qfunction> -p <puzzle> -pre <diffusion_distance_warmup_davi|diffusion_distance_warmup_qlearning> -bp <compact-blueprint> --logger wandb --logger-project <project> --run-name <arm> [<delta-flags>...]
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

### Heuristic (`-bp rubikscube/resmlp-4m`, Stage-1 `diffusion_warmup` → Stage-2 `td_from_warmup_davi`)

#### Stage-1: 공통 Diffusion Warmup (1회 실행, 덮어쓰기 보호)

```bash
uv run distance_train heuristic -p rubikscube -pre diffusion_warmup -bp rubikscube/resmlp-4m --output-checkpoint checkpoints/<logger_project>_h_stage1.pkl --logger wandb --logger-project <logger_project> --run-name stage1-warmup
```

#### Stage-2: TD Arm별 분기 (`--checkpoint` 공유, 전체 로거 스텝 500..1250 · LR 연속 싱크)

```bash
uv run distance_train heuristic -p rubikscube -pre td_from_warmup_davi --checkpoint checkpoints/<logger_project>_h_stage1.pkl --logger wandb --logger-project <logger_project> --run-name baseline
uv run distance_train heuristic -p rubikscube -pre td_from_warmup_davi --checkpoint checkpoints/<logger_project>_h_stage1.pkl --logger wandb --logger-project <logger_project> --run-name pr<num>-<knob> <delta-flags>
uv run distance_train heuristic -p rubikscube -pre td_from_warmup_davi --checkpoint checkpoints/<logger_project>_h_stage1.pkl --logger wandb --logger-project <logger_project> --run-name combo-<a-b> <combined-delta-flags>
```

> 모델 커패시티·아키텍처·헤드·표현력 비교는 TD 부트스트랩 없이 `-pre diffusion_distance` 단일 구성으로 수행합니다. TD 리서치는 Stage-1 워밍업 체크포인트(`diffusion_warmup`)를 트랙·워밍업 동치 클래스별로 1회 생성해 Stage-2(`td_from_warmup_*`)에서 최대한 공유하며, 통합 `-pre diffusion_distance_warmup_*`는 `--warmup-ratio` 어블레이션이나 단일 Arm 예외에만 사용합니다. Stage-2는 Stage-1 웨이트(`params`+`batch_stats`, 동기화된 `target_*`)만 재사용하고 `opt_state`는 새로 초기화합니다.

| `--run-name` | 대상 PR | 확인 목적 |
| --- | --- | --- |
| `stage1-warmup` | 공통 Stage-1 | 500-step 순수 Diffusion 워밍업 체크포인트 1회 생성 (`stage1_checkpoint_sha256` 공유) |
| `baseline` | 공통 기준선 | Stage-2 TD 기본 성능 (상시 적용 PR 포함) |
| `pr<num>-<knob>` | `#<num>` | `<단독 효과 확인 요약>` |
| `combo-<a-b>` | `#<a>` + `#<b>` | `<병합 시너지/간섭 확인 요약>` |
````

Include a `### Q-Function (...)` subsection in the same format only when the cohort has Q-specific changes.
