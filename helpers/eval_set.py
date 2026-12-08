"""In-memory two-tier distance evaluation set builders with lightweight path edges."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated, Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import xtructure.numpy as xnp
from puxle import Puzzle
from puxle.benchmark import Benchmark
from puxle.core.trajectory import (
    create_hindsight_target_shuffled_path,
    create_target_shuffled_path,
)
from xtructure import FieldDescriptor, Xtructurable

from helpers.metrics import EDGE_DST_GOAL, EDGE_DST_NONE

SourceTier = Literal["benchmark_optimal", "trajectory_upper_bound"]

DEFAULT_MAX_BENCHMARK_STATES: int = 50_000
DEFAULT_MAX_TRAJECTORY_STATES: int = 20_000
DEFAULT_TRAJECTORY_EVAL_K_MAX: int = 50
TRAJECTORY_EVAL_SEED_SALT: int = 0x4556414C
MAX_TRAJECTORY_RAW_STATES_PER_CHUNK: int = 65_536
_MIN_COST_TOLERANCE: float = 1e-6


@dataclass(frozen=True)
class DistanceEvalSet:
    """Frozen model-agnostic evaluation snapshot of positive-distance unique states."""

    solve_configs: Any
    states: Any
    distances: np.ndarray
    edge_dst_idx: np.ndarray
    edge_step_cost: np.ndarray
    edge_action: np.ndarray
    source_tier: SourceTier
    num_paths: int
    puzzle_key: str

    def summary_metadata(self) -> dict[str, Any]:
        """Return compact provenance metadata for configs and summaries."""
        return {
            "puzzle_key": self.puzzle_key,
            "source_tier": self.source_tier,
            "num_states": int(self.distances.shape[0]),
            "num_paths": int(self.num_paths),
        }


def compute_puzzle_eval_key(
    puzzle: Puzzle,
    *,
    source_tier: SourceTier,
    benchmark_name: str | None = None,
    benchmark_args: Mapping[str, Any] | None = None,
    trajectory_params: Mapping[str, Any] | None = None,
) -> str:
    """Build a deterministic evaluation-distribution key across puzzle and builder parameters."""
    metadata_dict = puzzle.export_metadata().to_dict()
    payload: dict[str, Any] = {
        "puzzle": metadata_dict,
        "fixed_target": bool(puzzle.fixed_target),
        "source_tier": source_tier,
        "benchmark_name": benchmark_name,
        "benchmark_args": dict(benchmark_args) if benchmark_args else None,
        "trajectory_params": dict(trajectory_params) if trajectory_params else None,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    raw_name = str(metadata_dict.get("name") or type(puzzle).__name__)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_name).strip("_") or "puzzle"
    return f"{safe_name}_{digest}"


@lru_cache(maxsize=64)
def _pair_xtructure_cls(
    solve_config_cls: type[Xtructurable],
    state_cls: type[Xtructurable],
) -> type[Xtructurable]:
    # Build with evaluated annotations because PEP 563 leaves FieldDescriptor metadata as
    # strings; cache per (SolveConfig, State) so Xtructure TypeLayout and xnp caches hit.
    return type(
        "SolveConfigsAndStates",
        (Xtructurable,),
        {
            "__annotations__": {
                "solveconfigs": Annotated[
                    Xtructurable, FieldDescriptor.scalar(dtype=solve_config_cls)
                ],
                "states": Annotated[Xtructurable, FieldDescriptor.scalar(dtype=state_cls)],
            }
        },
    )


def _canonical_row_keys(row_u32: np.ndarray) -> np.ndarray:
    num_rows, lanes = row_u32.shape
    if lanes == 0:
        return np.arange(num_rows, dtype=np.int64)
    row_bytes = np.ascontiguousarray(row_u32, dtype=np.uint32).view(np.uint8).reshape(num_rows, -1)
    return row_bytes.view(np.dtype((np.void, row_bytes.shape[1]))).reshape(num_rows)


def _cap_whole_paths(
    row_keys: np.ndarray,
    path_ids: np.ndarray,
    steps_from_goal: np.ndarray,
    num_paths: int,
    max_states: int,
) -> tuple[np.ndarray, int]:
    """Select a deterministic prefix of complete goal-anchored paths within ``max_states``."""
    # Sort by (row_key, path_id) so each unique state's first appearance path is exact.
    order = np.lexsort((path_ids, row_keys))
    sorted_keys = row_keys[order]
    sorted_pids = path_ids[order]
    is_first = np.empty(sorted_keys.shape[0], dtype=bool)
    is_first[0] = True
    if sorted_keys.shape[0] > 1:
        is_first[1:] = sorted_keys[1:] != sorted_keys[:-1]
    total_unique = int(np.sum(is_first))
    if total_unique <= max_states:
        return np.ones(row_keys.shape[0], dtype=bool), num_paths

    first_pids = sorted_pids[is_first]
    new_per_path = np.bincount(first_pids, minlength=num_paths)
    cum_unique = np.cumsum(new_per_path)
    keep_paths = int(np.searchsorted(cum_unique, max_states, side="right"))
    if keep_paths > 0:
        return path_ids < keep_paths, keep_paths

    # Single-path fallback: retain path 0's goal-anchored suffix up to max_states.
    p0_idx = np.flatnonzero(path_ids == 0)
    p0_order = p0_idx[np.argsort(steps_from_goal[p0_idx], kind="mergesort")]
    keep_mask = np.zeros(row_keys.shape[0], dtype=bool)
    seen: set[bytes] = set()
    for idx in p0_order:
        key_bytes = bytes(row_keys[idx])
        if key_bytes not in seen:
            if len(seen) >= max_states:
                break
            seen.add(key_bytes)
        keep_mask[idx] = True
    return keep_mask, 1


def _deduplicate_with_edges(
    puzzle: Puzzle,
    *,
    solve_configs: Any,
    states: Any,
    distances: np.ndarray,
    next_states: Any,
    is_goal_next: np.ndarray,
    step_costs: np.ndarray,
    actions: np.ndarray,
    path_ids: np.ndarray,
    steps_from_goal: np.ndarray,
    num_paths: int,
    max_states: int,
) -> tuple[Any, Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int] | None:
    """Cap by complete paths, deduplicate by min remaining cost, and remap canonical edges."""
    if max_states <= 0:
        raise ValueError(f"max_states must be positive, got {max_states}.")

    dist_arr = np.asarray(distances, dtype=np.float32).reshape(-1)
    valid_mask = np.isfinite(dist_arr) & (dist_arr > _MIN_COST_TOLERANCE)
    if not np.any(valid_mask):
        return None

    valid_idx = np.flatnonzero(valid_mask)
    valid_jnp = jnp.asarray(valid_idx, dtype=jnp.int32)
    solve_configs = solve_configs[valid_jnp]
    states = states[valid_jnp]
    next_states = next_states[valid_jnp]
    dist_arr = dist_arr[valid_idx]
    is_goal_next = np.asarray(is_goal_next, dtype=bool)[valid_idx]
    step_costs = np.asarray(step_costs, dtype=np.float32)[valid_idx]
    actions = np.asarray(actions, dtype=np.int32)[valid_idx]
    path_ids = np.asarray(path_ids, dtype=np.int32)[valid_idx]
    steps_from_goal = np.asarray(steps_from_goal, dtype=np.int32)[valid_idx]

    pair_cls = _pair_xtructure_cls(puzzle.SolveConfig, puzzle.State)
    all_pairs = pair_cls(solveconfigs=solve_configs, states=states)
    all_u32 = np.ascontiguousarray(all_pairs.uint32ed, dtype=np.uint32).reshape(dist_arr.size, -1)
    all_keys = _canonical_row_keys(all_u32)

    cap_mask, kept_paths = _cap_whole_paths(
        all_keys, path_ids, steps_from_goal, num_paths, max_states
    )
    cap_idx = None
    if not np.all(cap_mask):
        cap_idx = np.flatnonzero(cap_mask)
        if cap_idx.size == 0:
            return None
        cap_jnp = jnp.asarray(cap_idx, dtype=jnp.int32)
        solve_configs = solve_configs[cap_jnp]
        states = states[cap_jnp]
        next_states = next_states[cap_jnp]
        dist_arr = dist_arr[cap_idx]
        is_goal_next = is_goal_next[cap_idx]
        step_costs = step_costs[cap_idx]
        actions = actions[cap_idx]
        all_pairs = pair_cls(solveconfigs=solve_configs, states=states)

    unique_mask = np.asarray(
        xnp.unique_mask(val=all_pairs, key=jnp.asarray(dist_arr, dtype=jnp.float32)),
        dtype=bool,
    )
    keep_idx = np.flatnonzero(unique_mask)
    if keep_idx.size == 0:
        return None

    keep_jnp = jnp.asarray(keep_idx, dtype=jnp.int32)
    win_sc = solve_configs[keep_jnp]
    win_st = states[keep_jnp]
    win_next_st = next_states[keep_jnp]
    win_dist = dist_arr[keep_idx]
    win_is_goal = is_goal_next[keep_idx]
    win_step_cost = step_costs[keep_idx]
    win_action = actions[keep_idx]
    num_unique = int(win_dist.shape[0])

    # The host already has each pair's encoded row from path capping.
    source_rows = keep_idx if cap_idx is None else cap_idx[keep_idx]
    win_keys = _canonical_row_keys(all_u32[source_rows])

    canonical_order = np.argsort(win_keys, kind="mergesort")
    canonical_jnp = jnp.asarray(canonical_order, dtype=jnp.int32)
    win_sc = win_sc[canonical_jnp]
    win_st = win_st[canonical_jnp]
    win_next_st = win_next_st[canonical_jnp]
    win_dist = np.ascontiguousarray(win_dist[canonical_order], dtype=np.float32)
    win_is_goal = win_is_goal[canonical_order]
    win_step_cost = np.ascontiguousarray(win_step_cost[canonical_order], dtype=np.float32)
    win_action = np.ascontiguousarray(win_action[canonical_order], dtype=np.int32)
    sorted_keys = win_keys[canonical_order]

    # Map winning (solve_config, next_state) onto canonical 0..N-1 indices via binary search.
    next_pairs = pair_cls(solveconfigs=win_sc, states=win_next_st)
    next_u32 = np.ascontiguousarray(next_pairs.uint32ed, dtype=np.uint32).reshape(num_unique, -1)
    next_keys = _canonical_row_keys(next_u32)

    pos = np.searchsorted(sorted_keys, next_keys)
    clamped = np.minimum(pos, num_unique - 1)
    matched = (pos < num_unique) & (sorted_keys[clamped] == next_keys)
    self_indices = np.arange(num_unique, dtype=np.int64)
    not_self_loop = clamped != self_indices
    finite_cost = np.isfinite(win_step_cost) & (win_step_cost > _MIN_COST_TOLERANCE)

    edge_dst_idx = np.full(num_unique, EDGE_DST_NONE, dtype=np.int32)
    edge_step_cost = np.full(num_unique, np.nan, dtype=np.float32)

    goal_edges = win_is_goal & finite_cost
    edge_dst_idx[goal_edges] = EDGE_DST_GOAL
    edge_step_cost[goal_edges] = win_step_cost[goal_edges]

    internal_edges = (~win_is_goal) & matched & not_self_loop & finite_cost
    edge_dst_idx[internal_edges] = clamped[internal_edges].astype(np.int32)
    edge_step_cost[internal_edges] = win_step_cost[internal_edges]

    return (
        win_sc,
        win_st,
        win_dist,
        edge_dst_idx,
        edge_step_cost,
        win_action,
        kept_paths,
    )


def _resolve_action_sequence(
    raw_sequence: Sequence[int | str],
    action_lookup: dict[str, int],
) -> list[int] | None:
    resolved: list[int] = []
    for raw_action in raw_sequence:
        if isinstance(raw_action, str):
            if raw_action in action_lookup:
                resolved.append(action_lookup[raw_action])
            elif raw_action.isdigit():
                resolved.append(int(raw_action))
            else:
                return None
        else:
            resolved.append(int(raw_action))
    return resolved


def build_benchmark_optimal_eval_set(
    puzzle: Puzzle,
    benchmark: Benchmark,
    *,
    benchmark_name: str,
    benchmark_args: Mapping[str, Any] | None = None,
    max_states: int = DEFAULT_MAX_BENCHMARK_STATES,
) -> DistanceEvalSet | None:
    """Replay benchmark optimal action sequences in memory into a deduplicated DistanceEvalSet."""
    sample_ids = list(benchmark.sample_ids())
    if not sample_ids:
        return None

    action_lookup = {str(puzzle.action_to_string(a)): a for a in range(puzzle.action_size)}
    action_samples: list[tuple[Any, Any, list[int]]] = []
    for sample_id in sample_ids:
        sample = benchmark.get_sample(sample_id, include_path=False)
        if sample.optimal_action_sequence is None:
            continue
        resolved = _resolve_action_sequence(sample.optimal_action_sequence, action_lookup)
        if resolved:
            action_samples.append((sample.solve_config, sample.state, resolved))

    if not action_samples:
        return None

    lengths = np.asarray([len(actions) for _, _, actions in action_samples], dtype=np.int32)
    max_len = int(lengths.max())
    if max_len == 0:
        return None

    num_samples = len(action_samples)
    padded_actions = np.zeros((num_samples, max_len), dtype=np.int32)
    valid_steps = np.zeros((num_samples, max_len), dtype=bool)
    for idx, (_, _, actions) in enumerate(action_samples):
        padded_actions[idx, : len(actions)] = actions
        valid_steps[idx, : len(actions)] = True

    solve_configs_b = xnp.stack([sc for sc, _, _ in action_samples])
    init_states_b = xnp.stack([st for _, st, _ in action_samples])

    def _replay_one(sc, init_state, actions, valid_mask):
        def _step(carry, step_in):
            state, cum_cost, ok = carry
            action, is_valid = step_in
            next_state, step_cost = puzzle.get_actions(sc, state, action)
            step_cost_f = jnp.asarray(step_cost, dtype=jnp.float32)
            step_ok = jnp.isfinite(step_cost_f) & (step_cost_f >= -_MIN_COST_TOLERANCE)
            eff_cost = jnp.where(is_valid & step_ok, jnp.maximum(step_cost_f, 0.0), 0.0)
            next_ok = ok & jnp.where(is_valid, step_ok, True)
            updated_state = xnp.where(is_valid, next_state, state)
            new_cum = cum_cost + eff_cost
            return (updated_state, new_cum, next_ok), (state, updated_state, eff_cost, cum_cost)

        (final_state, total_cost, all_ok), (pre_st, next_st, step_c, pre_cum) = jax.lax.scan(
            _step,
            (init_state, jnp.float32(0.0), jnp.bool_(True)),
            (actions, valid_mask),
        )
        solved_ok = jnp.asarray(puzzle.is_solved(sc, final_state), dtype=jnp.bool_)
        return pre_st, next_st, step_c, pre_cum, total_cost, all_ok & solved_ok

    pre_states, next_states, step_costs, pre_cum_costs, total_costs, path_valid = jax.jit(
        jax.vmap(_replay_one)
    )(
        solve_configs_b,
        init_states_b,
        jnp.asarray(padded_actions, dtype=jnp.int32),
        jnp.asarray(valid_steps, dtype=jnp.bool_),
    )

    path_valid_np = np.asarray(path_valid, dtype=bool)
    valid_path_indices = np.flatnonzero(path_valid_np & (lengths > 0))
    if valid_path_indices.size == 0:
        return None

    total_costs_np = np.asarray(total_costs, dtype=np.float32)
    pre_cum_np = np.asarray(pre_cum_costs, dtype=np.float32)
    step_costs_np = np.asarray(step_costs, dtype=np.float32)

    remaining_2d = total_costs_np[:, None] - pre_cum_np
    step_pos_2d = np.arange(max_len, dtype=np.int32)[None, :]
    is_goal_2d = step_pos_2d == (lengths[:, None] - 1)
    steps_from_goal_2d = np.maximum(0, (lengths[:, None] - 1) - step_pos_2d)

    # Compact path IDs over valid paths so _cap_whole_paths counts valid paths cleanly.
    compact_pid_map = np.full(num_samples, -1, dtype=np.int32)
    compact_pid_map[valid_path_indices] = np.arange(valid_path_indices.size, dtype=np.int32)

    keep_2d = path_valid_np[:, None] & valid_steps & (remaining_2d > _MIN_COST_TOLERANCE)
    keep_flat = np.flatnonzero(keep_2d.reshape(-1))
    if keep_flat.size == 0:
        return None

    keep_jnp = jnp.asarray(keep_flat, dtype=jnp.int32)
    # Flattened steps are sample-major, and each path shares its solve config.
    sample_indices = keep_flat // max_len
    flat_sc = solve_configs_b[jnp.asarray(sample_indices, dtype=jnp.int32)]
    flat_st = pre_states.reshape((-1,))[keep_jnp]
    flat_next_st = next_states.reshape((-1,))[keep_jnp]
    flat_dists = remaining_2d.reshape(-1)[keep_flat]
    flat_is_goal = is_goal_2d.reshape(-1)[keep_flat]
    flat_step_costs = step_costs_np.reshape(-1)[keep_flat]
    flat_actions = padded_actions.reshape(-1)[keep_flat]
    flat_pids = compact_pid_map[sample_indices]
    flat_sfg = steps_from_goal_2d.reshape(-1)[keep_flat]

    # Guard against already-solved intermediate states if a dataset contains redundant steps.
    solved_mask = np.asarray(
        puzzle.batched_is_solved(flat_sc, flat_st, multi_solve_config=True), dtype=bool
    )
    if np.any(solved_mask):
        flat_dists = np.where(solved_mask, 0.0, flat_dists)

    deduped = _deduplicate_with_edges(
        puzzle,
        solve_configs=flat_sc,
        states=flat_st,
        distances=flat_dists,
        next_states=flat_next_st,
        is_goal_next=flat_is_goal,
        step_costs=flat_step_costs,
        actions=flat_actions,
        path_ids=flat_pids,
        steps_from_goal=flat_sfg,
        num_paths=int(valid_path_indices.size),
        max_states=max_states,
    )
    if deduped is None:
        return None

    sc_out, st_out, dist_out, edge_dst, edge_cost, edge_act, kept_paths = deduped
    puzzle_key = compute_puzzle_eval_key(
        puzzle,
        source_tier="benchmark_optimal",
        benchmark_name=benchmark_name,
        benchmark_args=benchmark_args,
    )
    return DistanceEvalSet(
        solve_configs=sc_out,
        states=st_out,
        distances=dist_out,
        edge_dst_idx=edge_dst,
        edge_step_cost=edge_cost,
        edge_action=edge_act,
        source_tier="benchmark_optimal",
        num_paths=kept_paths,
        puzzle_key=puzzle_key,
    )


def build_trajectory_eval_set(
    puzzle: Puzzle,
    k_max: int,
    *,
    using_hindsight_target: bool = False,
    max_states: int = DEFAULT_MAX_TRAJECTORY_STATES,
    k_eval_cap: int = DEFAULT_TRAJECTORY_EVAL_K_MAX,
) -> DistanceEvalSet | None:
    """Build a deterministic fixed-seed upper-bound DistanceEvalSet via PuXle trajectories."""
    k_eval = min(int(k_max), int(k_eval_cap))
    if k_eval <= 0 or max_states <= 0:
        return None
    if not puzzle.has_target:
        print(
            f"Warning: Trajectory evaluation set unavailable for '{type(puzzle).__name__}': "
            "puzzle has no target state."
        )
        return None

    using_hindsight = bool(using_hindsight_target and not puzzle.fixed_target)
    num_trajectories = max(1, math.ceil(max_states / k_eval))
    traj_per_chunk = max(1, MAX_TRAJECTORY_RAW_STATES_PER_CHUNK // k_eval)
    base_key = jax.random.fold_in(jax.random.PRNGKey(0), TRAJECTORY_EVAL_SEED_SALT)

    sc_parts: list[Any] = []
    st_parts: list[Any] = []
    next_st_parts: list[Any] = []
    dist_parts: list[np.ndarray] = []
    is_goal_parts: list[np.ndarray] = []
    step_cost_parts: list[np.ndarray] = []
    pid_parts: list[np.ndarray] = []
    sfg_parts: list[np.ndarray] = []

    traj_offset = 0
    chunk_idx = 0
    while traj_offset < num_trajectories:
        batch_traj = min(traj_per_chunk, num_trajectories - traj_offset)
        chunk_key = jax.random.fold_in(base_key, chunk_idx)
        try:
            if using_hindsight:
                traj = create_hindsight_target_shuffled_path(
                    puzzle,
                    k_eval,
                    batch_traj,
                    False,
                    chunk_key,
                    non_backtracking_steps=1,
                )
            else:
                traj = create_target_shuffled_path(
                    puzzle,
                    k_eval,
                    batch_traj,
                    False,
                    chunk_key,
                    non_backtracking_steps=1,
                )
        except NotImplementedError as exc:
            print(
                f"Warning: Trajectory evaluation set unavailable for '{type(puzzle).__name__}': {exc}"
            )
            return None

        move_costs = np.asarray(traj.move_costs, dtype=np.float32).reshape(-1)
        action_costs = np.asarray(traj.action_costs, dtype=np.float32).reshape(-1)
        parent_indices = np.asarray(traj.parent_indices, dtype=np.int32).reshape(-1)
        traj_indices = np.asarray(traj.trajectory_indices, dtype=np.int32).reshape(-1)
        step_indices = np.asarray(traj.step_indices, dtype=np.int32).reshape(-1)

        solved_mask = np.asarray(
            puzzle.batched_is_solved(traj.solve_configs, traj.states, multi_solve_config=True),
            dtype=bool,
        )
        safe_parent = np.where(parent_indices >= 0, parent_indices, 0)
        parent_is_solved = np.where(parent_indices >= 0, solved_mask[safe_parent], True)
        is_goal_next = (parent_indices < 0) | parent_is_solved
        next_states_chunk = traj.states[jnp.asarray(safe_parent, dtype=jnp.int32)]

        keep = (~solved_mask) & np.isfinite(move_costs) & (move_costs > _MIN_COST_TOLERANCE)
        if np.any(keep):
            keep_idx = np.flatnonzero(keep)
            keep_jnp = jnp.asarray(keep_idx, dtype=jnp.int32)
            sc_parts.append(traj.solve_configs[keep_jnp])
            st_parts.append(traj.states[keep_jnp])
            next_st_parts.append(next_states_chunk[keep_jnp])
            dist_parts.append(move_costs[keep_idx])
            is_goal_parts.append(is_goal_next[keep_idx])
            step_cost_parts.append(action_costs[keep_idx])
            pid_parts.append(traj_indices[keep_idx] + traj_offset)
            sfg_parts.append(step_indices[keep_idx])

        traj_offset += batch_traj
        chunk_idx += 1

    if not dist_parts:
        return None

    all_sc = sc_parts[0] if len(sc_parts) == 1 else xnp.concatenate(sc_parts)
    all_st = st_parts[0] if len(st_parts) == 1 else xnp.concatenate(st_parts)
    all_next_st = next_st_parts[0] if len(next_st_parts) == 1 else xnp.concatenate(next_st_parts)
    all_dists = np.concatenate(dist_parts)
    all_is_goal = np.concatenate(is_goal_parts)
    all_step_costs = np.concatenate(step_cost_parts)
    all_pids = np.concatenate(pid_parts)
    all_sfg = np.concatenate(sfg_parts)
    # Inverse/random-walk actions are not optimal forward actions; disable q_action_regret.
    all_actions = np.full(all_dists.shape[0], -1, dtype=np.int32)

    deduped = _deduplicate_with_edges(
        puzzle,
        solve_configs=all_sc,
        states=all_st,
        distances=all_dists,
        next_states=all_next_st,
        is_goal_next=all_is_goal,
        step_costs=all_step_costs,
        actions=all_actions,
        path_ids=all_pids,
        steps_from_goal=all_sfg,
        num_paths=num_trajectories,
        max_states=max_states,
    )
    if deduped is None:
        return None

    sc_out, st_out, dist_out, edge_dst, edge_cost, edge_act, kept_paths = deduped
    puzzle_key = compute_puzzle_eval_key(
        puzzle,
        source_tier="trajectory_upper_bound",
        trajectory_params={
            "k_eval": k_eval,
            "using_hindsight_target": using_hindsight,
            "num_trajectories": num_trajectories,
            "max_states": int(max_states),
        },
    )
    return DistanceEvalSet(
        solve_configs=sc_out,
        states=st_out,
        distances=dist_out,
        edge_dst_idx=edge_dst,
        edge_step_cost=edge_cost,
        edge_action=edge_act,
        source_tier="trajectory_upper_bound",
        num_paths=kept_paths,
        puzzle_key=puzzle_key,
    )
