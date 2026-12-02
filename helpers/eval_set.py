"""Two-tier per-puzzle distance evaluation set cache and search-path harvester."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import uuid
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import xtructure.numpy as xnp
from puxle import Puzzle
from puxle.benchmark import Benchmark
from xtructure import FieldDescriptor, Xtructurable

SourceTier = Literal["benchmark_optimal", "search_harvested"]

DEFAULT_MAX_EVAL_STATES: int = 50_000
CACHE_SCHEMA_VERSION: int = 1
_ENV_CACHE_DIR: str = "JAXTAR_EVAL_CACHE_DIR"
_MIN_COST_TOLERANCE: float = 1e-6


@dataclass(frozen=True)
class DistanceEvalSet:
    """Frozen per-puzzle evaluation snapshot of positive-distance states."""

    solve_configs: Any
    states: Any
    distances: np.ndarray
    source_tier: SourceTier
    puzzle_key: str
    fingerprint: str
    num_paths: int
    bucket_edges: tuple[float, float]

    def summary_metadata(self) -> dict[str, Any]:
        """Return compact provenance metadata for run configs and loggers."""
        return {
            "source_tier": self.source_tier,
            "puzzle_key": self.puzzle_key,
            "fingerprint": self.fingerprint,
            "num_states": int(self.distances.shape[0]),
            "num_paths": int(self.num_paths),
            "bucket_edges": [float(self.bucket_edges[0]), float(self.bucket_edges[1])],
        }


def default_eval_cache_dir() -> Path:
    """Return the root directory for per-puzzle distance evaluation caches."""
    override = os.environ.get(_ENV_CACHE_DIR, "").strip()
    if override:
        return Path(override).expanduser()
    return Path("runs") / ".eval_cache"


def compute_puzzle_eval_key(puzzle: Puzzle, *, benchmark_name: str | None = None) -> str:
    """Build a filesystem-safe deterministic cache key from puzzle metadata and goal mode."""
    metadata_dict = puzzle.export_metadata().to_dict()
    payload = {
        "puzzle": metadata_dict,
        "fixed_target": bool(puzzle.fixed_target),
        "benchmark_name": benchmark_name,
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
    # Build with evaluated annotations because PEP 563 (`from __future__ import annotations`)
    # would otherwise leave FieldDescriptor metadata as unevaluated strings, and cache per
    # (SolveConfig, State) pair so Xtructure Type Layout and xnp.unique_mask JIT caches hit.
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


def _compute_fingerprint(row_u32: np.ndarray, distances: np.ndarray) -> str:
    hasher = hashlib.sha256()
    hasher.update(np.ascontiguousarray(row_u32, dtype=np.uint32).tobytes())
    hasher.update(np.ascontiguousarray(distances, dtype=np.float32).tobytes())
    return hasher.hexdigest()[:12]


def _compute_bucket_edges(distances: np.ndarray) -> tuple[float, float]:
    q33, q67 = np.quantile(distances.astype(np.float64, copy=False), [1.0 / 3.0, 2.0 / 3.0])
    return (float(q33), float(q67))


def deduplicate_min_cost(
    puzzle: Puzzle,
    solve_configs: Any,
    states: Any,
    distances: np.ndarray,
    *,
    max_states: int = DEFAULT_MAX_EVAL_STATES,
) -> tuple[Any, Any, np.ndarray, str, tuple[float, float]] | None:
    """Filter to positive finite distances, deduplicate by min cost, and canonicalize order."""
    if max_states <= 0:
        raise ValueError(f"max_states must be positive, got {max_states}.")

    dist_arr = np.asarray(distances, dtype=np.float32).reshape(-1)
    valid_mask = np.isfinite(dist_arr) & (dist_arr > 0.0)
    if not np.any(valid_mask):
        return None

    valid_idx = np.flatnonzero(valid_mask)
    valid_idx_jnp = jnp.asarray(valid_idx, dtype=jnp.int32)
    solve_configs = solve_configs[valid_idx_jnp]
    states = states[valid_idx_jnp]
    dist_arr = dist_arr[valid_idx]

    pair_cls = _pair_xtructure_cls(puzzle.SolveConfig, puzzle.State)
    pairs = pair_cls(solveconfigs=solve_configs, states=states)
    unique_mask = np.asarray(
        xnp.unique_mask(val=pairs, key=jnp.asarray(dist_arr, dtype=jnp.float32)),
        dtype=bool,
    )
    keep_idx = np.flatnonzero(unique_mask)
    if keep_idx.size == 0:
        return None

    keep_idx_jnp = jnp.asarray(keep_idx, dtype=jnp.int32)
    solve_configs = solve_configs[keep_idx_jnp]
    states = states[keep_idx_jnp]
    dist_arr = dist_arr[keep_idx]
    num_unique = int(dist_arr.shape[0])

    # Use Xtructure's row-wise uint32 encoding rather than flat leaf-major `.bytes`
    # so multi-leaf SolveConfig/State types preserve exact per-row boundaries.
    unique_pairs = pair_cls(solveconfigs=solve_configs, states=states)
    row_u32 = np.ascontiguousarray(unique_pairs.uint32ed, dtype=np.uint32).reshape(num_unique, -1)
    row_keys = _canonical_row_keys(row_u32)

    if num_unique > max_states:
        # Sort by (distance, canonical row key) and take evenly spaced indices so
        # downsampling stays deterministic while preserving near/mid/far coverage.
        key_order = np.argsort(row_keys, kind="mergesort")
        dist_order = key_order[np.argsort(dist_arr[key_order], kind="mergesort")]
        stratified = np.linspace(0, num_unique - 1, max_states, dtype=np.int64)
        selected = dist_order[stratified]
        selected_jnp = jnp.asarray(selected, dtype=jnp.int32)
        solve_configs = solve_configs[selected_jnp]
        states = states[selected_jnp]
        dist_arr = dist_arr[selected]
        row_u32 = row_u32[selected]
        row_keys = _canonical_row_keys(row_u32)

    canonical_order = np.argsort(row_keys, kind="mergesort")
    canonical_jnp = jnp.asarray(canonical_order, dtype=jnp.int32)
    solve_configs = solve_configs[canonical_jnp]
    states = states[canonical_jnp]
    dist_arr = np.ascontiguousarray(dist_arr[canonical_order], dtype=np.float32)
    row_u32 = np.ascontiguousarray(row_u32[canonical_order], dtype=np.uint32)

    fingerprint = _compute_fingerprint(row_u32, dist_arr)
    bucket_edges = _compute_bucket_edges(dist_arr)
    return solve_configs, states, dist_arr, fingerprint, bucket_edges


@contextlib.contextmanager
def _cache_lock(cache_root: Path, puzzle_key: str, *, exclusive: bool) -> Iterator[None]:
    cache_root.mkdir(parents=True, exist_ok=True)
    lock_path = cache_root / f".{puzzle_key}.lock"
    with open(lock_path, "a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _read_meta(entry_dir: Path) -> dict[str, Any] | None:
    meta_path = entry_dir / "meta.json"
    if not meta_path.is_file():
        return None
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return raw if isinstance(raw, dict) else None


def _write_eval_set_unlocked(
    eval_set: DistanceEvalSet,
    puzzle: Puzzle,
    cache_root: Path,
) -> Path:
    target_dir = cache_root / eval_set.puzzle_key
    token = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
    tmp_dir = cache_root / f".tmp_{eval_set.puzzle_key}_{token}"
    backup_dir = cache_root / f".bak_{eval_set.puzzle_key}_{token}"
    tmp_dir.mkdir(parents=True, exist_ok=False)

    try:
        eval_set.solve_configs.save(str(tmp_dir / "solve_configs.npz"), packed=True)
        eval_set.states.save(str(tmp_dir / "states.npz"), packed=True)
        np.save(
            tmp_dir / "distances.npy",
            np.ascontiguousarray(eval_set.distances, dtype=np.float32),
            allow_pickle=False,
        )
        meta = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "puzzle_key": eval_set.puzzle_key,
            "puzzle_metadata": puzzle.export_metadata().to_dict(),
            "fixed_target": bool(puzzle.fixed_target),
            "source_tier": eval_set.source_tier,
            "fingerprint": eval_set.fingerprint,
            "num_states": int(eval_set.distances.shape[0]),
            "num_paths": int(eval_set.num_paths),
            "bucket_edges": [float(eval_set.bucket_edges[0]), float(eval_set.bucket_edges[1])],
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        (tmp_dir / "meta.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True),
            encoding="utf-8",
        )

        if target_dir.exists():
            os.rename(target_dir, backup_dir)
            try:
                os.rename(tmp_dir, target_dir)
            except OSError:
                os.rename(backup_dir, target_dir)
                raise
            shutil.rmtree(backup_dir, ignore_errors=True)
        else:
            os.rename(tmp_dir, target_dir)
        return target_dir
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def _load_eval_set_unlocked(
    puzzle: Puzzle,
    puzzle_key: str,
    cache_root: Path,
) -> DistanceEvalSet | None:
    entry_dir = cache_root / puzzle_key
    meta = _read_meta(entry_dir)
    if meta is None:
        return None
    if meta.get("schema_version") != CACHE_SCHEMA_VERSION:
        return None
    if meta.get("puzzle_key") != puzzle_key:
        return None

    source_tier = meta.get("source_tier")
    if source_tier not in ("benchmark_optimal", "search_harvested"):
        return None

    try:
        num_states = int(meta["num_states"])
        num_paths = int(meta["num_paths"])
        fingerprint = str(meta["fingerprint"])
        raw_edges = meta["bucket_edges"]
        if not isinstance(raw_edges, list) or len(raw_edges) != 2:
            return None
        bucket_edges = (float(raw_edges[0]), float(raw_edges[1]))
    except (KeyError, TypeError, ValueError):
        return None

    if num_states <= 0:
        return None

    dist_path = entry_dir / "distances.npy"
    sc_path = entry_dir / "solve_configs.npz"
    st_path = entry_dir / "states.npz"
    if not (dist_path.is_file() and sc_path.is_file() and st_path.is_file()):
        return None

    try:
        distances = np.load(dist_path, allow_pickle=False).astype(np.float32, copy=False)
        if distances.ndim != 1 or distances.shape[0] != num_states:
            return None
        solve_configs = puzzle.SolveConfig.load(str(sc_path))
        states = puzzle.State.load(str(st_path))
        if states.shape != (num_states,):
            return None
        if solve_configs.shape and solve_configs.shape != (num_states,):
            return None
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
        return None

    return DistanceEvalSet(
        solve_configs=solve_configs,
        states=states,
        distances=distances,
        source_tier=source_tier,
        puzzle_key=puzzle_key,
        fingerprint=fingerprint,
        num_paths=num_paths,
        bucket_edges=bucket_edges,
    )


def save_eval_set(
    eval_set: DistanceEvalSet,
    puzzle: Puzzle,
    *,
    cache_dir: Path | None = None,
) -> Path:
    """Atomically write a DistanceEvalSet snapshot to the per-puzzle cache directory."""
    cache_root = cache_dir if cache_dir is not None else default_eval_cache_dir()
    with _cache_lock(cache_root, eval_set.puzzle_key, exclusive=True):
        return _write_eval_set_unlocked(eval_set, puzzle, cache_root)


def load_eval_set(
    puzzle: Puzzle,
    *,
    benchmark_name: str | None = None,
    cache_dir: Path | None = None,
) -> DistanceEvalSet | None:
    """Load a cached DistanceEvalSet snapshot for a puzzle, or return None if absent/invalid."""
    cache_root = cache_dir if cache_dir is not None else default_eval_cache_dir()
    if not cache_root.exists():
        return None
    puzzle_key = compute_puzzle_eval_key(puzzle, benchmark_name=benchmark_name)
    # Acquire the shared lock before checking entry_dir so readers never observe
    # the brief directory-swap window inside _write_eval_set_unlocked.
    with _cache_lock(cache_root, puzzle_key, exclusive=False):
        return _load_eval_set_unlocked(puzzle, puzzle_key, cache_root)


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


def _replay_action_samples(
    puzzle: Puzzle,
    action_samples: list[tuple[Any, Any, list[int]]],
) -> tuple[list[Any], list[Any], list[np.ndarray], int]:
    if not action_samples:
        return [], [], [], 0

    lengths = np.asarray([len(actions) for _, _, actions in action_samples], dtype=np.int32)
    max_len = int(lengths.max())
    if max_len == 0:
        return [], [], [], 0

    num_samples = len(action_samples)
    padded_actions = np.zeros((num_samples, max_len), dtype=np.int32)
    valid_steps = np.zeros((num_samples, max_len), dtype=bool)
    for idx, (_, _, actions) in enumerate(action_samples):
        if actions:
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
            return (updated_state, new_cum, next_ok), (updated_state, new_cum)

        (final_state, total_cost, all_ok), (step_states, step_cum_costs) = jax.lax.scan(
            _step,
            (init_state, jnp.float32(0.0), jnp.bool_(True)),
            (actions, valid_mask),
        )
        solved_ok = jnp.asarray(puzzle.is_solved(sc, final_state), dtype=jnp.bool_)
        return step_states, step_cum_costs, total_cost, all_ok & solved_ok

    step_states, step_cum_costs, total_costs, path_valid = jax.jit(jax.vmap(_replay_one))(
        solve_configs_b,
        init_states_b,
        jnp.asarray(padded_actions, dtype=jnp.int32),
        jnp.asarray(valid_steps, dtype=jnp.bool_),
    )

    path_valid_np = np.asarray(path_valid, dtype=bool)
    total_costs_np = np.asarray(total_costs, dtype=np.float32)
    step_cum_np = np.asarray(step_cum_costs, dtype=np.float32)
    num_valid_paths = int(np.sum(path_valid_np & (lengths > 0)))
    if num_valid_paths == 0:
        return [], [], [], 0

    collected_sc: list[Any] = []
    collected_st: list[Any] = []
    collected_dists: list[np.ndarray] = []

    init_keep = np.flatnonzero(
        path_valid_np & (lengths > 0) & (total_costs_np > _MIN_COST_TOLERANCE)
    )
    if init_keep.size > 0:
        init_keep_jnp = jnp.asarray(init_keep, dtype=jnp.int32)
        collected_sc.append(solve_configs_b[init_keep_jnp])
        collected_st.append(init_states_b[init_keep_jnp])
        collected_dists.append(total_costs_np[init_keep])

    step_remaining = total_costs_np[:, None] - step_cum_np
    step_pos = np.arange(max_len, dtype=np.int32)[None, :]
    is_before_goal = step_pos < (lengths[:, None] - 1)
    step_mask = (
        path_valid_np[:, None]
        & valid_steps
        & is_before_goal
        & (step_remaining > _MIN_COST_TOLERANCE)
    ).reshape(-1)
    step_keep = np.flatnonzero(step_mask)
    if step_keep.size > 0:
        step_keep_jnp = jnp.asarray(step_keep, dtype=jnp.int32)
        flat_step_states = step_states.reshape((-1,))
        flat_step_sc = xnp.repeat(solve_configs_b, max_len, axis=0)
        collected_sc.append(flat_step_sc[step_keep_jnp])
        collected_st.append(flat_step_states[step_keep_jnp])
        collected_dists.append(step_remaining.reshape(-1)[step_keep])

    return collected_sc, collected_st, collected_dists, num_valid_paths


def _replay_state_path_samples(
    puzzle: Puzzle,
    path_samples: list[tuple[Any, Any, list[Any]]],
) -> tuple[list[Any], list[Any], list[np.ndarray], int]:
    collected_sc: list[Any] = []
    collected_st: list[Any] = []
    collected_dists: list[np.ndarray] = []
    num_valid_paths = 0

    for solve_config, initial_state, raw_path in path_samples:
        if not raw_path:
            continue
        seq = raw_path if bool(raw_path[0] == initial_state) else [initial_state, *raw_path]
        if len(seq) < 2:
            continue
        if not bool(puzzle.is_solved(solve_config, seq[-1])):
            continue

        cum_costs = [0.0]
        valid = True
        for idx in range(len(seq) - 1):
            neighbours, costs = puzzle.get_neighbours(solve_config, seq[idx], True)
            costs_np = np.asarray(costs, dtype=np.float32)
            target_state = seq[idx + 1]
            step_cost: float | None = None
            for n_idx in range(costs_np.shape[0]):
                if bool(neighbours[n_idx] == target_state):
                    step_cost = float(costs_np[n_idx])
                    break
            if step_cost is None or not np.isfinite(step_cost) or step_cost < -_MIN_COST_TOLERANCE:
                valid = False
                break
            cum_costs.append(cum_costs[-1] + max(step_cost, 0.0))

        if not valid:
            continue

        total_cost = cum_costs[-1]
        remaining = np.asarray([total_cost - c for c in cum_costs], dtype=np.float32)
        positive_idx = np.flatnonzero(remaining > _MIN_COST_TOLERANCE)
        if positive_idx.size == 0:
            continue

        seq_batch = xnp.stack([seq[int(i)] for i in positive_idx])
        collected_sc.append(
            xnp.repeat(xnp.expand_dims(solve_config, 0), int(positive_idx.size), axis=0)
        )
        collected_st.append(seq_batch)
        collected_dists.append(remaining[positive_idx])
        num_valid_paths += 1

    return collected_sc, collected_st, collected_dists, num_valid_paths


def build_benchmark_optimal_eval_set(
    puzzle: Puzzle,
    benchmark: Benchmark,
    *,
    benchmark_name: str | None = None,
    max_states: int = DEFAULT_MAX_EVAL_STATES,
) -> DistanceEvalSet | None:
    """Expand optimal paths from a PuXle Benchmark into a Tier-1 DistanceEvalSet."""
    sample_ids = list(benchmark.sample_ids())
    if not sample_ids:
        return None

    action_lookup = {str(puzzle.action_to_string(a)): a for a in range(puzzle.action_size)}
    action_samples: list[tuple[Any, Any, list[int]]] = []
    path_samples: list[tuple[Any, Any, list[Any]]] = []

    for sample_id in sample_ids:
        sample = benchmark.get_sample(sample_id)
        if sample.optimal_action_sequence is not None:
            resolved = _resolve_action_sequence(sample.optimal_action_sequence, action_lookup)
            if resolved:
                action_samples.append((sample.solve_config, sample.state, resolved))
        elif sample.optimal_path is not None and len(sample.optimal_path) > 0:
            path_samples.append((sample.solve_config, sample.state, list(sample.optimal_path)))

    if not action_samples and not path_samples:
        return None

    sc_parts: list[Any] = []
    st_parts: list[Any] = []
    dist_parts: list[np.ndarray] = []
    total_paths = 0

    if action_samples:
        a_sc, a_st, a_dist, a_paths = _replay_action_samples(puzzle, action_samples)
        sc_parts.extend(a_sc)
        st_parts.extend(a_st)
        dist_parts.extend(a_dist)
        total_paths += a_paths

    if path_samples:
        p_sc, p_st, p_dist, p_paths = _replay_state_path_samples(puzzle, path_samples)
        sc_parts.extend(p_sc)
        st_parts.extend(p_st)
        dist_parts.extend(p_dist)
        total_paths += p_paths

    if not dist_parts:
        return None

    deduped = deduplicate_min_cost(
        puzzle,
        sc_parts[0] if len(sc_parts) == 1 else xnp.concatenate(sc_parts),
        st_parts[0] if len(st_parts) == 1 else xnp.concatenate(st_parts),
        np.concatenate(dist_parts),
        max_states=max_states,
    )
    if deduped is None:
        return None

    solve_configs, states, distances, fingerprint, bucket_edges = deduped
    puzzle_key = compute_puzzle_eval_key(puzzle, benchmark_name=benchmark_name)
    return DistanceEvalSet(
        solve_configs=solve_configs,
        states=states,
        distances=distances,
        source_tier="benchmark_optimal",
        puzzle_key=puzzle_key,
        fingerprint=fingerprint,
        num_paths=total_paths,
        bucket_edges=bucket_edges,
    )


def load_or_build_eval_set(
    puzzle: Puzzle,
    *,
    benchmark: Benchmark | None = None,
    benchmark_name: str | None = None,
    cache_dir: Path | None = None,
    max_states: int = DEFAULT_MAX_EVAL_STATES,
) -> DistanceEvalSet | None:
    """Load an immutable Tier-1 cache, build it from benchmark optimal paths, or fall back to Tier 2."""
    cache_root = cache_dir if cache_dir is not None else default_eval_cache_dir()
    puzzle_key = compute_puzzle_eval_key(puzzle, benchmark_name=benchmark_name)

    existing = load_eval_set(puzzle, benchmark_name=benchmark_name, cache_dir=cache_root)
    if existing is not None and existing.source_tier == "benchmark_optimal":
        return existing

    if benchmark is not None:
        built = build_benchmark_optimal_eval_set(
            puzzle,
            benchmark,
            benchmark_name=benchmark_name,
            max_states=max_states,
        )
        if built is not None:
            with _cache_lock(cache_root, puzzle_key, exclusive=True):
                current = _load_eval_set_unlocked(puzzle, puzzle_key, cache_root)
                if current is not None and current.source_tier == "benchmark_optimal":
                    return current
                _write_eval_set_unlocked(built, puzzle, cache_root)
            return built

    return existing


def _extract_harvested_paths(
    puzzle: Puzzle,
    results: Sequence[Mapping[str, Any]],
) -> tuple[list[Any], list[Any], list[np.ndarray], int]:
    sc_parts: list[Any] = []
    st_parts: list[Any] = []
    dist_parts: list[np.ndarray] = []
    num_paths = 0

    for item in results:
        if not item.get("solved"):
            continue
        analysis = item.get("path_analysis")
        if not isinstance(analysis, Mapping):
            continue
        states = analysis.get("states")
        actual = analysis.get("path_remaining_costs")
        if actual is None:
            actual = analysis.get("actual")
        solve_config = analysis.get("solve_config")
        if states is None or actual is None or solve_config is None:
            continue

        actual_arr = np.asarray(actual, dtype=np.float32).reshape(-1)
        if actual_arr.size == 0 or not np.all(np.isfinite(actual_arr)):
            continue
        if np.any(actual_arr < -_MIN_COST_TOLERANCE):
            continue
        actual_arr = np.maximum(actual_arr, np.float32(0.0))

        state_count = int(states.shape[0]) if len(states.shape) > 0 else 0
        if state_count != actual_arr.size:
            continue

        final_state = states[state_count - 1]
        if not bool(puzzle.is_solved(solve_config, final_state)):
            continue

        positive_idx = np.flatnonzero(actual_arr > _MIN_COST_TOLERANCE)
        if positive_idx.size == 0:
            continue

        positive_idx_jnp = jnp.asarray(positive_idx, dtype=jnp.int32)
        sc_parts.append(
            xnp.repeat(xnp.expand_dims(solve_config, 0), int(positive_idx.size), axis=0)
        )
        st_parts.append(states[positive_idx_jnp])
        dist_parts.append(actual_arr[positive_idx])
        num_paths += 1

    return sc_parts, st_parts, dist_parts, num_paths


def harvest_search_results_to_cache(
    puzzle: Puzzle,
    results: Sequence[Mapping[str, Any]],
    *,
    benchmark_name: str | None = None,
    cache_dir: Path | None = None,
    max_states: int = DEFAULT_MAX_EVAL_STATES,
) -> DistanceEvalSet | None:
    """Merge solved search paths into the Tier-2 cache by min remaining cost.

    Returns None without modifying disk when an immutable Tier-1 benchmark_optimal
    cache already exists or when no valid solved paths are available.
    """
    cache_root = cache_dir if cache_dir is not None else default_eval_cache_dir()
    puzzle_key = compute_puzzle_eval_key(puzzle, benchmark_name=benchmark_name)

    # Fast-path check before paying path extraction cost on Tier-1 puzzles.
    if any(bool(item.get("used_optimal_path_for_analysis")) for item in results):
        return None
    if cache_root.exists():
        with _cache_lock(cache_root, puzzle_key, exclusive=False):
            existing_meta = _read_meta(cache_root / puzzle_key)
            if (
                existing_meta is not None
                and existing_meta.get("source_tier") == "benchmark_optimal"
            ):
                return None

    sc_parts, st_parts, dist_parts, new_paths = _extract_harvested_paths(puzzle, results)
    if not dist_parts:
        return None

    with _cache_lock(cache_root, puzzle_key, exclusive=True):
        existing = _load_eval_set_unlocked(puzzle, puzzle_key, cache_root)
        if existing is not None and existing.source_tier == "benchmark_optimal":
            return None

        merged_sc_parts = list(sc_parts)
        merged_st_parts = list(st_parts)
        merged_dist_parts = list(dist_parts)
        total_paths = new_paths

        if existing is not None:
            merged_sc_parts.insert(0, existing.solve_configs)
            merged_st_parts.insert(0, existing.states)
            merged_dist_parts.insert(0, existing.distances)
            total_paths += existing.num_paths

        deduped = deduplicate_min_cost(
            puzzle,
            merged_sc_parts[0] if len(merged_sc_parts) == 1 else xnp.concatenate(merged_sc_parts),
            merged_st_parts[0] if len(merged_st_parts) == 1 else xnp.concatenate(merged_st_parts),
            np.concatenate(merged_dist_parts),
            max_states=max_states,
        )
        if deduped is None:
            return None

        solve_configs, states, distances, fingerprint, bucket_edges = deduped
        updated = DistanceEvalSet(
            solve_configs=solve_configs,
            states=states,
            distances=distances,
            source_tier="search_harvested",
            puzzle_key=puzzle_key,
            fingerprint=fingerprint,
            num_paths=total_paths,
            bucket_edges=bucket_edges,
        )
        _write_eval_set_unlocked(updated, puzzle, cache_root)
        return updated
