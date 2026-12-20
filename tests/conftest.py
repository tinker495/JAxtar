"""Shared test fixtures, synthetic MicroGraphPuzzle, independent Dijkstra oracle, and stubs.

Author: tinker495.
Provides deterministic, fast CPU test primitives (synthetic weighted/unit graphs with exact
pure-Python Dijkstra ground truth, tiny 1-block neural models, and unified in-memory logger
backend stubs) so JAxtar contract tests remain independent of implementation outputs.
"""

import heapq
import importlib
import math
import types
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from puxle import Puzzle, PuzzleMetadata, SlidePuzzle
from xtructure import FieldDescriptor, Xtructurable

from heuristic.heuristic_base import Heuristic
from heuristic.neuralheuristic.neuralheuristic_base import NeuralHeuristic
from neural_util.blueprint import Blueprint, resolve_blueprint_for_puzzle
from qfunction.neuralq.neuralq_base import NeuralQFunction


@pytest.fixture(autouse=True)
def _reset_chex_trace_counter():
    """Clear chex trace counters around every test so assert_max_traces guards stay isolated."""
    chex.clear_trace_counter()
    yield
    chex.clear_trace_counter()


def dijkstra_shortest_cost(
    num_nodes: int,
    edges: Sequence[tuple[int, int, float]],
    start: int,
    goal: int,
    *,
    reversible: bool = False,
) -> float:
    """Independent pure-Python Dijkstra shortest-path oracle."""
    adj: list[list[tuple[int, float]]] = [[] for _ in range(num_nodes)]
    for u, v, w in edges:
        adj[int(u)].append((int(v), float(w)))
        if reversible:
            adj[int(v)].append((int(u), float(w)))

    dist = [math.inf] * num_nodes
    dist[int(start)] = 0.0
    heap: list[tuple[float, int]] = [(0.0, int(start))]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        if u == int(goal):
            return d
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return math.inf


def dijkstra_all_pairs(
    num_nodes: int,
    edges: Sequence[tuple[int, int, float]],
    *,
    reversible: bool = False,
) -> np.ndarray:
    """Return `(num_nodes, num_nodes)` matrix of exact shortest costs `dist[src, dst]`."""
    table = np.full((num_nodes, num_nodes), np.inf, dtype=np.float32)
    for src in range(num_nodes):
        for dst in range(num_nodes):
            table[src, dst] = np.float32(
                dijkstra_shortest_cost(num_nodes, edges, src, dst, reversible=reversible)
            )
    return table


class MicroGraphState(Xtructurable, bitpack="off"):
    node: FieldDescriptor.scalar(dtype=jnp.int32)


class MicroGraphPuzzle(Puzzle):
    """Deterministic finite weighted/unit graph puzzle for independent search oracle testing.

    Forward action indices are assigned collision-free per incoming target vertex so
    ``get_inverse_neighbours(v)[a]`` strictly satisfies PuXle's convention: applying forward
    action ``a`` to ``inv_neighbours[a]`` transitions to ``v`` with the exact same edge cost.
    """

    def define_state_class(self):
        return MicroGraphState

    @property
    def has_target(self) -> bool:
        return True

    @property
    def fixed_target(self) -> bool:
        return False

    @property
    def inverse_action_map(self) -> jnp.ndarray | None:
        return self._inverse_map

    def export_metadata(self) -> PuzzleMetadata:
        return PuzzleMetadata(
            name="MicroGraph",
            action_size=self.action_size,
            config={"num_nodes": self.num_nodes, "reversible": self._reversible},
        )

    def __init__(
        self,
        num_nodes: int,
        edges: Sequence[tuple[int, int, float]],
        *,
        start_node: int = 0,
        goal_node: int | None = None,
        reversible: bool = False,
        default_node: int = 0,
        **kwargs: Any,
    ) -> None:
        self.num_nodes = int(num_nodes)
        self.edges = tuple((int(u), int(v), float(w)) for u, v, w in edges)
        self.start_node = int(start_node)
        self.goal_node = self.num_nodes - 1 if goal_node is None else int(goal_node)
        self._reversible = bool(reversible)
        self._default_node = int(default_node)

        labeled: list[tuple[int, int, int, float]] = []
        if self._reversible:
            used_colors: list[set[int]] = [set() for _ in range(self.num_nodes)]
            max_color = -1
            for u, v, w in self.edges:
                color = 0
                while color in used_colors[u] or color in used_colors[v]:
                    color += 1
                used_colors[u].add(color)
                used_colors[v].add(color)
                max_color = max(max_color, color)
                labeled.append((u, 2 * color, v, w))
                labeled.append((v, 2 * color + 1, u, w))
            action_size = max(2, 2 * (max_color + 1))
            inv_map = []
            for c in range(action_size // 2):
                inv_map.extend([2 * c + 1, 2 * c])
            self._inverse_map: jnp.ndarray | None = jnp.asarray(inv_map, dtype=jnp.int32)
        else:
            used_out: list[set[int]] = [set() for _ in range(self.num_nodes)]
            used_in: list[set[int]] = [set() for _ in range(self.num_nodes)]
            max_act = -1
            for u, v, w in self.edges:
                a = 0
                while a in used_out[u] or a in used_in[v]:
                    a += 1
                used_out[u].add(a)
                used_in[v].add(a)
                max_act = max(max_act, a)
                labeled.append((u, a, v, w))
            action_size = max(1, max_act + 1)
            self._inverse_map = None

        self.action_size = action_size
        fwd_next = np.repeat(np.arange(self.num_nodes, dtype=np.int32)[:, None], action_size, 1)
        fwd_cost = np.full((self.num_nodes, action_size), np.inf, dtype=np.float32)
        inv_prev = np.repeat(np.arange(self.num_nodes, dtype=np.int32)[:, None], action_size, 1)
        inv_cost = np.full((self.num_nodes, action_size), np.inf, dtype=np.float32)
        for u, a, v, w in labeled:
            fwd_next[u, a] = v
            fwd_cost[u, a] = w
            inv_prev[v, a] = u
            inv_cost[v, a] = w

        self._fwd_next = jnp.asarray(fwd_next, dtype=jnp.int32)
        self._fwd_cost = jnp.asarray(fwd_cost, dtype=jnp.float32)
        self._inv_prev = jnp.asarray(inv_prev, dtype=jnp.int32)
        self._inv_cost = jnp.asarray(inv_cost, dtype=jnp.float32)
        super().__init__(**kwargs)

    def make_state(self, node: int) -> MicroGraphState:
        return self.State(node=jnp.int32(node))

    def make_solve_config(self, goal_node: int | None = None):
        target = self.goal_node if goal_node is None else int(goal_node)
        return self.SolveConfig(
            InstanceContext=self.InstanceContext(),
            GoalSpec=self.State(node=jnp.int32(target)),
        )

    def get_initial_state(self, solve_config, key=None, data=None):
        del solve_config, key, data
        return self.State(node=jnp.int32(self.start_node))

    def get_solve_config(self, key=None, data=None):
        del key, data
        return self.make_solve_config(self.goal_node)

    def _apply(self, solve_config, state, action):
        del solve_config
        idx = jnp.clip(state.node, 0, self.num_nodes - 1)
        act = jnp.clip(action, 0, self.action_size - 1)
        valid_act = (
            (action >= 0)
            & (action < self.action_size)
            & (state.node >= 0)
            & (state.node < self.num_nodes)
        )
        next_node = jnp.where(valid_act, self._fwd_next[idx, act], state.node)
        cost = jnp.where(valid_act, self._fwd_cost[idx, act], jnp.inf)
        return self.State(node=next_node.astype(jnp.int32)), cost.astype(jnp.float32)

    def get_inverse_neighbours(self, solve_config, state, filled=True):
        del solve_config
        filled_mask = jnp.asarray(filled, dtype=jnp.bool_)
        idx = jnp.clip(state.node, 0, self.num_nodes - 1)
        valid_node = (state.node >= 0) & (state.node < self.num_nodes)
        active = filled_mask & valid_node
        prev_nodes = jnp.where(active, self._inv_prev[idx], state.node)
        costs = jnp.where(active, self._inv_cost[idx], jnp.inf)
        return self.State(node=prev_nodes.astype(jnp.int32)), costs.astype(jnp.float32)

    def get_string_parser(self):
        return lambda s, **kwargs: f"n{int(s.node)}"

    def get_img_parser(self):
        return lambda s, **kwargs: jnp.zeros((2, 2, 3), dtype=jnp.uint8)

    def action_to_string(self, action):
        return f"a{int(action)}"


class ZeroMicroHeuristic(Heuristic):
    """Admissible zero heuristic for MicroGraphPuzzle."""

    def distance(self, solve_config, current):
        del solve_config, current
        return jnp.float32(0.0)


class ExactMicroHeuristic(Heuristic):
    """Exact Dijkstra distance heuristic for MicroGraphPuzzle (supports retargeting)."""

    def __init__(self, puzzle: MicroGraphPuzzle, *, unsolvable_h: float = 0.0) -> None:
        super().__init__(puzzle)
        apsp = dijkstra_all_pairs(puzzle.num_nodes, puzzle.edges, reversible=puzzle._reversible)
        apsp = np.where(np.isfinite(apsp), apsp, np.float32(unsolvable_h))
        self._apsp = jnp.asarray(apsp, dtype=jnp.float32)

    def distance(self, solve_config, current):
        src = jnp.clip(current.node, 0, self._apsp.shape[0] - 1)
        dst = jnp.clip(solve_config.GoalSpec.node, 0, self._apsp.shape[1] - 1)
        return self._apsp[src, dst]


def replay_solution_trace(puzzle: Puzzle, solve_config: Any, start: Any, trace: Any) -> float:
    """Independently replay ``trace.actions`` through ``puzzle.get_actions`` and return total cost."""
    assert trace.solved, "Expected solved SolutionTrace"
    if trace.states is not None:
        assert len(trace.states) == len(trace.actions) + 1
    current = start
    total_cost = 0.0
    for step_idx, action in enumerate(trace.actions):
        assert 0 <= int(action) < puzzle.action_size, f"Illegal action id {action}"
        current, cost = puzzle.get_actions(solve_config, current, int(action))
        step_cost = float(cost)
        assert math.isfinite(step_cost), f"Action {action} at step {step_idx} had non-finite cost"
        total_cost += step_cost
        if trace.states is not None:
            recorded = trace.states[step_idx + 1]
            for leaf_rec, leaf_cur in zip(
                jax.tree_util.tree_leaves(recorded),
                jax.tree_util.tree_leaves(current),
                strict=True,
            ):
                np.testing.assert_array_equal(np.asarray(leaf_rec), np.asarray(leaf_cur))
    assert bool(puzzle.is_solved(solve_config, current)), "Replayed final state is not solved"
    return total_cost


def tiny_blueprint(
    puzzle: SlidePuzzle,
    *,
    preset: str = "slidepuzzle/resmlp",
    hlg: bool = False,
) -> Blueprint:
    """Build a minimal 1-block neural blueprint (hidden_dim=16) for fast CPU tests."""
    overrides = [
        "backbone.initial_dim=16",
        "backbone.hidden_dim=16",
        "backbone.Res_N=1",
    ]
    if hlg:
        overrides.extend(
            [
                "head.kind=hlg",
                "head.categorial_n=16",
                "head.vmin=-1.0",
                "head.vmax=15.0",
                "head.sigma=1.0",
            ]
        )
    return resolve_blueprint_for_puzzle(preset, tuple(overrides), puzzle)


def make_tiny_neural_heuristic(puzzle: SlidePuzzle, *, hlg: bool = False) -> NeuralHeuristic:
    return NeuralHeuristic.from_blueprint(puzzle, tiny_blueprint(puzzle, hlg=hlg))


def make_tiny_neural_qfunction(puzzle: SlidePuzzle, *, hlg: bool = False) -> NeuralQFunction:
    return NeuralQFunction.from_blueprint(puzzle, tiny_blueprint(puzzle, hlg=hlg))


@dataclass
class FakeLoggerBackend:
    """In-memory recorder backing stubbed wandb, aim, and tensorboardX imports."""

    tmp_path: Path
    wandb_inits: list[dict[str, Any]] = field(default_factory=list)
    wandb_logs: list[tuple[int, dict[str, Any]]] = field(default_factory=list)
    aim_runs: list[Any] = field(default_factory=list)
    aim_events: list[tuple[str, int]] = field(default_factory=list)
    tb_dirs: list[str] = field(default_factory=list)
    tb_events: list[tuple[str, str, int]] = field(default_factory=list)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> "FakeLoggerBackend":
        orig_import = importlib.import_module
        recorder = self

        class _DummyWandbRun:
            url = "https://wandb.local/run"

            def log_artifact(self, *_args: Any, **_kwargs: Any) -> None:
                pass

        class _DummyAimRepo:
            path = str(recorder.tmp_path / ".aim")

        class _DummyAimRun:
            def __init__(self, experiment: str) -> None:
                self.experiment = experiment
                self.name: str | None = None
                self.repo = _DummyAimRepo()
                self.hash = "deadbeef"
                self.meta: dict[str, Any] = {}

            def __setitem__(self, key: str, value: Any) -> None:
                self.meta[key] = value

            def track(self, _value: Any, *, name: str, step: int) -> None:
                recorder.aim_events.append((name, step))

            def set(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            def close(self) -> None:
                pass

        class _DummySummaryWriter:
            def __init__(self, log_dir: str) -> None:
                recorder.tb_dirs.append(log_dir)

            def add_text(self, tag: str, _text: str, step: int = 0) -> None:
                if tag not in ("Configuration", "Git Commit") and not tag.startswith("Artifacts/"):
                    recorder.tb_events.append(("text", tag, step))

            def add_scalar(self, tag: str, _value: float, step: int) -> None:
                recorder.tb_events.append(("scalar", tag, step))

            def add_histogram(self, tag: str, _values: Any, step: int) -> None:
                recorder.tb_events.append(("hist", tag, step))

            def add_image(self, tag: str, _image: Any, step: int, **_kw: Any) -> None:
                recorder.tb_events.append(("image", tag, step))

            def add_figure(self, tag: str, _figure: Any, step: int, **_kw: Any) -> None:
                recorder.tb_events.append(("figure", tag, step))

            def close(self) -> None:
                pass

        def _wandb_init(**kw: Any) -> _DummyWandbRun:
            recorder.wandb_inits.append(kw)
            return _DummyWandbRun()

        def _aim_run(experiment: str) -> _DummyAimRun:
            run = _DummyAimRun(experiment)
            recorder.aim_runs.append(run)
            return run

        stub_wandb = types.SimpleNamespace(
            init=_wandb_init,
            config=types.SimpleNamespace(update=lambda *_a, **_kw: None),
            log=lambda payload, *, step: recorder.wandb_logs.append((step, dict(payload))),
            Histogram=lambda values: ("hist", len(values)),
            Image=lambda image: ("img", image),
            Table=lambda columns, data: ("table", columns, data),
            Artifact=lambda **_kw: types.SimpleNamespace(
                add_file=lambda _p: None, add_dir=lambda _p: None
            ),
            finish=lambda: None,
        )
        stub_aim = types.SimpleNamespace(
            Run=_aim_run,
            Distribution=lambda values: ("dist", values),
            Image=lambda img: ("img", img),
            Text=lambda text: ("text", text),
        )
        stub_tb = types.SimpleNamespace(SummaryWriter=_DummySummaryWriter)

        def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "wandb":
                return stub_wandb
            if name == "aim":
                return stub_aim
            if name == "tensorboardX":
                return stub_tb
            return orig_import(name, *args, **kwargs)

        monkeypatch.setattr(importlib, "import_module", _fake_import)
        return self


@pytest.fixture
def fake_logger_backends(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeLoggerBackend:
    """Install in-memory stubs for wandb, aim, and tensorboardX inside tmp_path."""
    monkeypatch.chdir(tmp_path)
    return FakeLoggerBackend(tmp_path=tmp_path).install(monkeypatch)
