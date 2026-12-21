"""TD target builder & masked training loss regression contracts for JAxtar#173.

Author: tinker495.
These tests were requested and approved by tinker495 to lock in the four TD target
builder fixes tracked in tinker495/JAxtar#173:
1. Heuristic goal-neighbor residuals anchor at 0.0 instead of bootstrapping from h(goal).
2. Non-replayable inverse scramble transitions are excluded before diffusion grouping/capping.
3. Wide PyTree keys (e.g., uint32 hash collisions) split colliding groups accurately without collapsing valid duplicates.
4. Directed dead-end Q transitions emit +inf targets with target_mask=False, and build_distance_train_loss masks non-finite targets cleanly without NaN gradients.
"""

from types import SimpleNamespace

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from puxle import LightsOut, Sokoban, SokobanHard
from puxle.core.puzzle_base import Puzzle
from xtructure import FieldDescriptor, Xtructurable

from cli.train_commands.dist_train_command import _distance_scalars
from heuristic.neuralheuristic.target_dataset_builder import (
    _compute_diffusion_distance,
    get_heuristic_dataset_builder,
)
from neural_util.basemodel import DistanceModel
from neural_util.heads import HLGHead, Head, ScalarHead
from qfunction.neuralq.target_dataset_builder import (
    _compute_diffusion_q,
    _evaluate_replay_valid,
    get_qfunction_dataset_builder,
)
from train_util.sampling import deduplicate_key_tree
from train_util.util import build_distance_train_loss


class _DummyState:
    def __init__(self) -> None:
        self.params = {}
        self.target_params = {}
        self.opt_state = None
        self.batch_stats = None
        self.target_batch_stats = None


class _DirectedState(Xtructurable, bitpack="off"):
    val: FieldDescriptor.scalar(dtype=jnp.int32)


class _DirectedThreeStatePuzzle(Puzzle):
    """Minimal directed puzzle: 0 --(a=0, cost=1)--> 1 (goal), 0 --(a=1, cost=1)--> 2 (dead-end)."""

    def define_state_class(self):
        return _DirectedState

    def __init__(self, **kwargs):
        self.action_size = 2
        super().__init__(**kwargs)

    def get_initial_state(self, solve_config, key=None, data=None):
        return _DirectedState(val=jnp.int32(0))

    def get_solve_config(self, key=None, data=None):
        return self.SolveConfig(
            InstanceContext=self.InstanceContext(),
            GoalSpec=_DirectedState(val=jnp.int32(1)),
        )

    def get_actions(self, solve_config, state, action, filled=True):
        del solve_config
        filled_mask = jnp.asarray(filled, dtype=jnp.bool_)
        is_start = state.val == 0
        next_val = jnp.where(is_start, jnp.where(action == 0, 1, 2), state.val)
        cost = jnp.where(filled_mask & is_start, 1.0, jnp.inf)
        return _DirectedState(val=next_val.astype(jnp.int32)), cost.astype(jnp.float32)

    def get_inverse_neighbours(self, solve_config, state, filled=True):
        del solve_config
        filled_mask = jnp.asarray(filled, dtype=jnp.bool_)
        is_goal = state.val == 1
        next_vals = jnp.where(is_goal, jnp.array([0, 1], dtype=jnp.int32), state.val)
        costs = jnp.where(
            filled_mask & is_goal,
            jnp.array([1.0, jnp.inf], dtype=jnp.float32),
            jnp.array([jnp.inf, jnp.inf], dtype=jnp.float32),
        )
        return _DirectedState(val=next_vals), costs

    def get_string_parser(self):
        return lambda s, **kwargs: str(s.val)

    def get_img_parser(self):
        return lambda s, **kwargs: jnp.zeros((2, 2, 3))

    def action_to_string(self, action):
        return f"a{int(action)}"


class _ConstQModel(DistanceModel):
    q_values: tuple[float, ...] = (0.0,)
    row_independent: bool = False

    @property
    def supports_row_independent_inference(self) -> bool:
        return self.row_independent

    def get_logits(self, x, training=False) -> jax.Array:
        del training
        vals = jnp.asarray(self.q_values, dtype=jnp.float32)
        return jnp.broadcast_to(vals[None, :], (x.shape[0], vals.shape[0]))


class _HeadLossModule(nn.Module):
    head: Head
    action_size: int = 2

    @nn.compact
    def __call__(self, x, training: bool = False):
        del training
        w = self.param(
            "w",
            nn.initializers.zeros,
            (x.shape[1], self.head.out_features(self.action_size)),
        )
        raw = x @ w
        logit_scale = (
            self.param("logit_scale", nn.initializers.ones, ())
            if self.head.uses_logit_scale
            else None
        )
        return self.head.shape_logits(raw, self.action_size, logit_scale)

    def train_loss(
        self,
        x,
        target,
        actions=None,
        training: bool = False,
        loss_type: str = "mse",
        loss_args=None,
        n_devices: int = 1,
    ):
        del n_devices
        logits = self(x, training=training)
        return self.head.train_loss(logits, target, actions, loss_type, loss_args)


# Author: tinker495.
# A 1-step neighbor of the goal must bootstrap with 0.0 residual for the goal state
# regardless of what the heuristic network outputs on solved states, across both scan
# and row-independent TD builders.
def test_heuristic_goal_neighbor_anchors_residual_at_zero() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        puzzle = LightsOut(size=2)
        state = SimpleNamespace(
            params={},
            target_params={},
            opt_state=None,
            batch_stats=None,
            target_batch_stats=None,
        )

        for row_independent in (False, True):

            class _GoalValueHeuristic:
                supports_row_independent_inference = row_independent

                def __init__(self, goal_value: float) -> None:
                    self.goal_value = goal_value

                def apply(self, variables, boards, **kwargs):
                    del variables, kwargs
                    return jnp.where(jnp.any(boards, axis=1, keepdims=True), 2.0, self.goal_value)

            outputs = []
            for goal_value in (2.0, 0.0):
                build = get_heuristic_dataset_builder(
                    puzzle,
                    lambda cfg, s: s.board_unpacked,
                    _GoalValueHeuristic(goal_value),
                    dataset_size=4,
                    k_max=4,
                    dataset_minibatch_size=4,
                    using_hindsight_target=False,
                    non_backtracking_steps=1,
                    label="td",
                )
                data = build(state, jax.random.key(2), 0)
                boards = np.asarray(data["state"].board_unpacked, dtype=int)
                dists = np.asarray(data["distance"], dtype=np.float32)
                outputs.append(dists)
                # Every 1-step neighbor of the all-zero 2x2 LightsOut goal has three lit cells
                # (flipping any single corner toggles itself plus its two orthogonal neighbors).
                one_step_neighbors = {
                    (1, 1, 1, 0),
                    (1, 1, 0, 1),
                    (1, 0, 1, 1),
                    (0, 1, 1, 1),
                }
                neighbor_indices = [
                    idx
                    for idx, board in enumerate(boards.tolist())
                    if tuple(board) in one_step_neighbors
                ]
                assert neighbor_indices, f"Expected a 1-step goal neighbor, got {boards.tolist()}"
                for idx in neighbor_indices:
                    assert float(dists[idx]) == np.float32(1.0)

            np.testing.assert_allclose(outputs[0], outputs[1], atol=1e-6)


class _CollidingWideState(Xtructurable, bitpack="off"):
    words: FieldDescriptor.tensor(dtype=jnp.uint32, shape=(5,))


class _CollidingWidePuzzle(Puzzle):
    """Minimal puzzle whose states are 5x uint32 vectors (capable of 128-bit hash collisions)."""

    def define_state_class(self):
        return _CollidingWideState

    def __init__(self, **kwargs):
        self.action_size = 2
        super().__init__(**kwargs)

    def get_initial_state(self, solve_config, key=None, data=None):
        return _CollidingWideState(words=jnp.zeros((5,), dtype=jnp.uint32))

    def get_solve_config(self, key=None, data=None):
        return self.SolveConfig(
            InstanceContext=self.InstanceContext(),
            GoalSpec=_CollidingWideState(words=jnp.zeros((5,), dtype=jnp.uint32)),
        )

    def _apply(self, solve_config, state, action):
        del solve_config, action
        return state, jnp.float32(1.0)

    def get_string_parser(self):
        return lambda s, **kwargs: str(s.words)

    def get_img_parser(self):
        return lambda s, **kwargs: jnp.zeros((2, 2, 3))


# Author: tinker495.
# Blocked Sokoban inverse-scramble self-loops record forward action numbers that do not
# actually transition to the saved parent state forward. Non-replayable rows must be
# excluded before diffusion grouping so they neither self-cap nor poison valid groups.
def test_qfunction_excludes_non_replayable_scramble_rows_from_diffusion() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        sh = SokobanHard()
        state = _DummyState()
        build = get_qfunction_dataset_builder(
            sh,
            lambda _cfg, s: s.board_unpacked.astype(jnp.float32),
            _ConstQModel(q_values=(50.0, 50.0, 50.0, 50.0), action_size=4),
            dataset_size=1024,
            k_max=16,
            dataset_minibatch_size=1024,
            using_hindsight_target=False,
            non_backtracking_steps=1,
            label="td",
            diffusion_cap_slack=0.0,
        )
        data = build(state, jax.random.key(0), 0)
        # Repro row 190 in seed 0 previously dropped to 2.0 via a blocked inverse self-loop;
        # excluding non-replayable transitions leaves true non-goal backup 1 + 2 = 3.0.
        assert float(data["distance"][190, 0]) == 3.0

        # Additional universal invariant check on the same batch: every valid finite target
        # matches 0.0 on solved rows and stays >= 1.0 on unsolved rows.
        targets = np.asarray(data["distance"], dtype=np.float32).reshape(-1)
        mask = np.asarray(data["target_mask"], dtype=bool).reshape(-1)
        solved_rows = np.asarray(
            sh.batched_is_solved(data["solve_config"], data["state"], multi_solve_config=True),
            dtype=bool,
        ).reshape(-1)
        assert np.any(mask)
        assert np.all(np.isfinite(targets[mask]))
        if np.any(mask & solved_rows):
            np.testing.assert_allclose(targets[mask & solved_rows], 0.0, atol=1e-6)
        unsolved_valid = mask & ~solved_rows
        assert np.any(unsolved_valid)
        assert np.all(targets[unsolved_valid] >= 1.0)

        # Direct unit check: duplicate (solve_config, state, action) where row 0 is valid
        # and row 1 is a non-replayable blocked self-loop with fake cost=1.
        sc = sh.get_solve_config(key=jax.random.key(1))
        st0 = sh.get_initial_state(sc, key=jax.random.key(1))
        sc_batch = jax.tree.map(lambda x: jnp.stack([x, x]), sc)
        st_batch = jax.tree.map(lambda x: jnp.stack([x, x]), st0)
        neighbors, costs = sh.batched_get_neighbours(
            sc_batch, st_batch, filleds=jnp.ones(2), multi_solve_config=True
        )
        valid_action = int(jnp.argmin(costs[:, 0]))
        fwd_next_valid = jax.tree.map(lambda x: x[valid_action, 0], neighbors)
        states_3 = jax.tree.map(lambda a, b: jnp.stack([a, a, b]), st0, fwd_next_valid)
        sc_3 = jax.tree.map(lambda x: jnp.stack([x, x, x]), sc)
        fwd_next_3 = jax.tree.map(lambda a, b: jnp.stack([a, b, a]), fwd_next_valid, st0)
        fwd_cost_3 = jnp.array([1.0, 1.0, 1.0], dtype=jnp.float32)
        is_solved_3 = jnp.array([False, False, True], dtype=jnp.bool_)
        parent_indices_3 = jnp.array([2, 2, -1], dtype=jnp.int32)
        replay_valid = _evaluate_replay_valid(
            sh,
            sc_3,
            states_3,
            is_solved_3,
            parent_indices_3,
            fwd_next_3,
            fwd_cost_3,
            using_triangular_sampling=False,
        )
        assert bool(replay_valid[0]) is True
        assert bool(replay_valid[1]) is False
        assert bool(replay_valid[2]) is True

        diff_q = _compute_diffusion_q(
            sc_3,
            states_3,
            is_solved_3,
            jnp.full((3, 1), valid_action, dtype=jnp.int32),
            jnp.array([5.0, 1.0, 0.0], dtype=jnp.float32),
            jnp.ones((3, 1), dtype=jnp.float32),
            parent_indices_3,
            k_max=4,
            valid_rows=replay_valid,
        )
        diff_q_k0 = _compute_diffusion_q(
            sc_3,
            states_3,
            is_solved_3,
            jnp.full((3, 1), valid_action, dtype=jnp.int32),
            jnp.array([5.0, 1.0, 0.0], dtype=jnp.float32),
            jnp.ones((3, 1), dtype=jnp.float32),
            parent_indices_3,
            k_max=0,
            valid_rows=replay_valid,
        )
        assert float(diff_q_k0[0, 0]) == 5.0
        assert float(diff_q[0, 0]) == 1.0


# Author: tinker495.
# Wide keys whose 128-bit xnp.unique_mask hashes collide must still split into exact
# distinct groups while merging genuine duplicates, and real Sokoban rows 1124/1130
# (heuristic) and 1134 (Q) must remain separated from hash-colliding neighbors.
def test_deduplicate_key_tree_splits_hash_collisions_and_preserves_sokoban_labels() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        colliding = jnp.array(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0x80000000, 0x80000000],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0x80000000, 0x80000000],
            ],
            dtype=jnp.uint32,
        )
        mask, indices, inverse, count = deduplicate_key_tree(colliding)
        assert int(count) == 2
        assert mask.tolist() == [True, True, False, False]
        assert indices[:2].tolist() == [0, 1]
        assert inverse.tolist() == [0, 1, 0, 1]

        # Directly verify both heuristic and Q diffusion keep colliding states separated
        # while taking the minimum across genuine duplicate rows:
        #   group A (rows 0, 2): costs [10.0, 4.0] -> merged to 4.0
        #   group B (rows 1, 3): costs [15.0, 12.0] -> merged to 12.0 (never collapsed to 4.0!)
        wide_puzzle = _CollidingWidePuzzle()
        sc = wide_puzzle.get_solve_config()
        sc_4 = jax.tree.map(lambda x: jnp.stack([x] * 4), sc)
        states_4 = _CollidingWideState(words=colliding)
        is_solved_4 = jnp.array([False, False, False, False], dtype=jnp.bool_)
        move_costs_4 = jnp.array([10.0, 15.0, 4.0, 12.0], dtype=jnp.float32)
        action_costs_4 = jnp.ones((4,), dtype=jnp.float32)
        parent_indices_4 = jnp.array([-1, -1, -1, -1], dtype=jnp.int32)

        diff_h = _compute_diffusion_distance(
            wide_puzzle,
            sc_4,
            states_4,
            is_solved_4,
            move_costs_4,
            action_costs_4,
            parent_indices_4,
            k_max=0,
        )
        np.testing.assert_allclose(np.asarray(diff_h), [4.0, 12.0, 4.0, 12.0], atol=1e-6)

        diff_q = _compute_diffusion_q(
            sc_4,
            states_4,
            is_solved_4,
            jnp.zeros((4, 1), dtype=jnp.int32),
            move_costs_4,
            action_costs_4[:, jnp.newaxis],
            parent_indices_4,
            k_max=0,
        )
        np.testing.assert_allclose(np.asarray(diff_q[:, 0]), [4.0, 12.0, 4.0, 12.0], atol=1e-6)

        # End-to-end Sokoban hash-collision regressions: rows 1124/1130 (heuristic) and
        # row 1134 (Q) must preserve their exact non-merged targets.
        soko = Sokoban()
        state = _DummyState()
        build_h = get_heuristic_dataset_builder(
            soko,
            lambda _cfg, s: s.board_unpacked.astype(jnp.float32),
            type(
                "_Const99H",
                (),
                {
                    "supports_row_independent_inference": False,
                    "apply": staticmethod(
                        lambda _vars, x, **kwargs: jnp.full((x.shape[0], 1), 99.0, jnp.float32)
                    ),
                },
            )(),
            dataset_size=16384,
            k_max=16,
            dataset_minibatch_size=256,
            using_hindsight_target=False,
            non_backtracking_steps=3,
            label="td",
            diffusion_cap_slack=0.0,
        )
        data_h = build_h(state, jax.random.key(0), 0)
        assert float(data_h["distance"][1124]) == 4.0
        assert float(data_h["distance"][1130]) == 10.0

        d_vals = np.asarray(data_h["distance"], dtype=np.float32).reshape(-1)
        assert np.all(np.isfinite(d_vals)) and np.all(d_vals >= 0.0)
        boards = np.asarray(data_h["state"].board_unpacked)
        goals = np.asarray(data_h["solve_config"].GoalSpec.board_unpacked)
        seen_vals: dict[tuple[bytes, bytes], float] = {}
        for i in range(len(d_vals)):
            key = (goals[i].tobytes(), boards[i].tobytes())
            if key in seen_vals:
                assert d_vals[i] == pytest.approx(seen_vals[key], abs=1e-5)
            else:
                seen_vals[key] = float(d_vals[i])

        build_q = get_qfunction_dataset_builder(
            soko,
            lambda _cfg, s: s.board_unpacked.astype(jnp.float32),
            _ConstQModel(q_values=(99.0, 99.0, 99.0, 99.0), action_size=4),
            dataset_size=16384,
            k_max=16,
            dataset_minibatch_size=256,
            using_hindsight_target=False,
            non_backtracking_steps=3,
            label="td",
            diffusion_cap_slack=0.0,
        )
        data_q = build_q(state, jax.random.key(0), 0)
        assert float(data_q["distance"][1134, 0]) == 15.0


# Author: tinker495.
# In directed puzzles, taking an action that leads to an inescapable dead-end must emit
# +inf Q targets with target_mask=False (both DQN and Double DQN, scan and row-independent),
# and build_distance_train_loss must mask non-finite targets to yield exact finite gradients.
def test_directed_dead_end_q_targets_and_masked_finite_loss_and_grads() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        puzzle = _DirectedThreeStatePuzzle()
        state = _DummyState()
        for row_indep in (False, True):
            for double_dqn in (False, True):
                build = get_qfunction_dataset_builder(
                    puzzle,
                    lambda _cfg, s: jnp.asarray([s.val], dtype=jnp.float32),
                    _ConstQModel(
                        q_values=(5.0, 5.0),
                        action_size=2,
                        row_independent=row_indep,
                    ),
                    dataset_size=16,
                    k_max=1,
                    dataset_minibatch_size=16,
                    using_hindsight_target=False,
                    non_backtracking_steps=1,
                    use_double_dqn=double_dqn,
                    label="td",
                    diffusion_cap_slack=0.0,
                )
                data = build(state, jax.random.key(0), 0)
                actions = np.asarray(data["action"]).reshape(-1)
                targets = np.asarray(data["distance"]).reshape(-1)
                mask = np.asarray(data["target_mask"]).reshape(-1)
                goal_rows = actions == 0
                dead_rows = actions == 1
                assert np.any(goal_rows) and np.any(dead_rows)
                np.testing.assert_allclose(targets[goal_rows], 1.0, atol=1e-6)
                assert np.all(mask[goal_rows])
                assert np.all(np.isposinf(targets[dead_rows]))
                assert not np.any(mask[dead_rows])

        # Verify ScalarHead and HLGHead masked finite loss & gradients with partial and all infs.
        def _loss_preproc(_cfg, s):
            return jnp.stack([jnp.ones((), dtype=jnp.float32), s.val.astype(jnp.float32)])

        sc_batch = jax.tree.map(lambda x: jnp.stack([x, x]), puzzle.get_solve_config())
        st_batch = jax.tree.map(
            lambda x: jnp.stack([x, x]), puzzle.get_initial_state(puzzle.get_solve_config())
        )
        x_sample = jnp.ones((2, 2), dtype=jnp.float32)
        actions_batch = jnp.array([[0], [1]], dtype=jnp.int32)
        key = jax.random.key(0)

        for head in (ScalarHead(), HLGHead(vmin=0.0, vmax=10.0, categorial_n=20)):
            model = _HeadLossModule(head=head)
            variables = model.init(key, x_sample)
            params = variables["params"]
            loss_fn = build_distance_train_loss(model, _loss_preproc, "mse", None)

            def scalar_obj(p, t):
                loss_val, _ = loss_fn(p, None, sc_batch, st_batch, t, actions_batch, key)
                return loss_val

            loss_partial, grads_partial = jax.value_and_grad(scalar_obj)(
                params, jnp.array([[1.0], [jnp.inf]], dtype=jnp.float32)
            )
            assert np.isfinite(float(loss_partial))
            for leaf in jax.tree_util.tree_leaves(grads_partial):
                assert np.all(np.isfinite(np.asarray(leaf)))

            loss_all_inf, grads_all_inf = jax.value_and_grad(scalar_obj)(
                params, jnp.array([[jnp.inf], [jnp.inf]], dtype=jnp.float32)
            )
            assert float(loss_all_inf) == 0.0
            for leaf in jax.tree_util.tree_leaves(grads_all_inf):
                np.testing.assert_allclose(np.asarray(leaf), 0.0, atol=1e-7)

        partial_scalars, _ = _distance_scalars([], jnp.array([[1.0], [jnp.inf]], dtype=jnp.float32))
        assert float(partial_scalars["Metrics/target/mean"]) == 1.0
        assert float(partial_scalars["Metrics/target/std"]) == 0.0
        assert float(partial_scalars["Metrics/target/p95"]) == 1.0

        all_inf_scalars, _ = _distance_scalars(
            [], jnp.array([[jnp.inf], [jnp.inf]], dtype=jnp.float32)
        )
        assert float(all_inf_scalars["Metrics/target/mean"]) == 0.0
        assert float(all_inf_scalars["Metrics/target/std"]) == 0.0
        assert float(all_inf_scalars["Metrics/target/p95"]) == 0.0
