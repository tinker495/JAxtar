"""Checkpoint roundtrip/rejection, blueprints, analytic heuristics, encoders, and AQT contracts.

Author: tinker495.
Covers checkpoint metadata validation, legacy ResBlock parameter remapping, YAML blueprint
presets & safety checks (cycles, input-kind mismatch, instance norm rejection, resolve=False),
all analytic heuristics + QFromHeuristic + all 8 encoders + row-independent inference parity,
and AQT quantization (QuantMode.TRAIN grads and to_inference serving preservation).
"""

import pickle
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from aqt.jax.v2.flax import aqt_flax
from pydantic import ValidationError
from puxle import (
    DotKnot,
    LightsOut,
    Maze,
    PancakeSorting,
    RubiksCube,
    SlidePuzzle,
    SlidePuzzleRandom,
    Sokoban,
    TSP,
)
from xtructure import FieldDescriptor, Xtructurable

from heuristic import (
    DotKnotHeuristic,
    EmptyHeuristic,
    LightsOutHeuristic,
    MazeHeuristic,
    PancakeHeuristic,
    PDDLHeuristic,
    RubiksCubeHeuristic,
    SlidePuzzleHeuristic,
    SokobanHeuristic,
    TSPHeuristic,
)
from heuristic.neuralheuristic.neuralheuristic_base import NeuralHeuristic
from neural_util.aqt_utils import get_aqt_cfg
from neural_util.basemodel import ResMLPModel
from neural_util.blueprint import (
    PRESET_DIR,
    Blueprint,
    ConvResSpec,
    ResMLPSpec,
    load_blueprint,
)
from neural_util.encoders import (
    ENCODER_CLASSES_BY_KIND,
    LightsOutConvEncoder,
    LightsOutFlatEncoder,
    PancakeOneHotEncoder,
    RubiksCubeOneHotEncoder,
    SlidePuzzleConvEncoder,
    SlidePuzzleOneHotEncoder,
    SokobanOneHotEncoder,
    WorldModelLatentEncoder,
)
from neural_util.heads import ScalarHead
from neural_util.param_manager import (
    load_params_with_metadata,
    merge_params,
    save_params_with_metadata,
)
from qfunction.neuralq.neuralq_base import NeuralQFunction
from qfunction.q_base import QFromHeuristic
from tests.conftest import (
    make_tiny_neural_heuristic,
    make_tiny_neural_qfunction,
    tiny_blueprint,
)


# Author: tinker495.
# from_checkpoint must roundtrip valid checkpoints identically while rejecting mismatched
# puzzle metadata (size or family), role swaps, fixed-goal models on random-goal puzzles,
# corrupt pickle payloads, and mismatched parameter trees, and must accept legacy ResBlock keys.
def test_checkpoint_roundtrip_negative_rejections_and_legacy_resblock_remap(
    tmp_path: Path,
) -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        p3 = SlidePuzzle(size=3)
        h_model = make_tiny_neural_heuristic(p3)
        q_model = make_tiny_neural_qfunction(p3)
        h_path = tmp_path / "h_slide3.pkl"
        q_path = tmp_path / "q_slide3.pkl"
        h_model.save_model(str(h_path))
        q_model.save_model(str(q_path))

        # Exact roundtrip for NeuralHeuristic and NeuralQFunction.
        reloaded_h = NeuralHeuristic.from_checkpoint(p3, h_path)
        assert reloaded_h.blueprint == h_model.blueprint
        sc, st = p3.get_inits(jax.random.PRNGKey(0))
        hp_orig = h_model.prepare_heuristic_parameters(sc)
        hp_reload = reloaded_h.prepare_heuristic_parameters(sc)
        np.testing.assert_allclose(
            float(h_model.distance(hp_orig, st)),
            float(reloaded_h.distance(hp_reload, st)),
            atol=1e-6,
        )

        # Reject mismatched puzzle size (SlidePuzzle(3) -> SlidePuzzle(4)) and family (LightsOut).
        with pytest.raises(ValueError, match="was trained on"):
            NeuralHeuristic.from_checkpoint(SlidePuzzle(size=4), h_path)
        with pytest.raises(ValueError, match="was trained on"):
            NeuralHeuristic.from_checkpoint(LightsOut(size=3), h_path)

        # Reject role swap (heuristic <-> qfunction).
        with pytest.raises(ValueError, match="role"):
            NeuralQFunction.from_checkpoint(p3, h_path)
        with pytest.raises(ValueError, match="role"):
            NeuralHeuristic.from_checkpoint(p3, q_path)

        # Reject goal=fixed blueprint/checkpoint on SlidePuzzleRandom(3).
        p3_rand = SlidePuzzleRandom(size=3)
        with pytest.raises(ValueError, match="goal"):
            NeuralHeuristic.from_blueprint(p3_rand, tiny_blueprint(p3))
        with pytest.raises(ValueError, match="goal"):
            NeuralHeuristic.from_checkpoint(p3_rand, h_path)

        # Reject corrupt .pkl and non-dict payload.
        corrupt_path = tmp_path / "corrupt.pkl"
        corrupt_path.write_bytes(b"\x80\x04truncated-garbage")
        with pytest.raises(ValueError, match="Corrupt or unreadable"):
            NeuralHeuristic.from_checkpoint(p3, corrupt_path)

        bad_payload = tmp_path / "bad_payload.pkl"
        bad_payload.write_bytes(pickle.dumps([1, 2, 3]))
        with pytest.raises(ValueError, match="Unrecognized or invalid"):
            NeuralHeuristic.from_checkpoint(p3, bad_payload)

        # Reject mismatched parameter tree (extra unexpected leaf).
        raw_params, raw_meta = load_params_with_metadata(str(h_path))
        mutated_params = {
            **raw_params,
            "params": {**raw_params["params"], "extra_key": jnp.ones(1)},
        }
        bad_tree_path = tmp_path / "bad_tree.pkl"
        save_params_with_metadata(str(bad_tree_path), mutated_params, raw_meta)
        with pytest.raises(ValueError, match="parameters do not match blueprint"):
            NeuralHeuristic.from_checkpoint(p3, bad_tree_path)

        # Accept legacy ResBlock key remap via merge_params:
        # ResBlock_0/{BatchNorm_1,Dense_1} -> ResBlock_0/MLP_0/{BatchNorm_0,Dense_0}.
        target_tree = {
            "params": {
                "ResBlock_0": {
                    "MLP_0": {
                        "BatchNorm_0": {"scale": jnp.zeros((4,)), "bias": jnp.zeros((4,))},
                        "Dense_0": {"kernel": jnp.zeros((4, 4)), "bias": jnp.zeros((4,))},
                    }
                }
            }
        }
        legacy_tree = {
            "params": {
                "ResBlock_0": {
                    "BatchNorm_1": {"scale": jnp.full((4,), 2.0), "bias": jnp.full((4,), 0.5)},
                    "Dense_1": {"kernel": jnp.full((4, 4), 3.0), "bias": jnp.full((4,), -1.0)},
                }
            }
        }
        merged_legacy = merge_params(target_tree, legacy_tree)
        np.testing.assert_allclose(
            np.asarray(merged_legacy["params"]["ResBlock_0"]["MLP_0"]["BatchNorm_0"]["scale"]),
            2.0,
        )
        np.testing.assert_allclose(
            np.asarray(merged_legacy["params"]["ResBlock_0"]["MLP_0"]["Dense_0"]["kernel"]),
            3.0,
        )


# Author: tinker495.
# Every bundled YAML preset under neural_util/blueprints must validate cleanly, while cyclic
# inheritance, encoder/backbone input_kind mismatches, ResMLPSpec norm_fn='instance', and
# OmegaConf env interpolation (resolve=False) must all be rejected safely.
def test_blueprint_presets_validation_cycles_and_no_env_resolution(tmp_path: Path) -> None:
    yaml_files = sorted(PRESET_DIR.rglob("*.yaml"))
    assert len(yaml_files) == 10
    for yaml_path in yaml_files:
        bp = load_blueprint(str(yaml_path))
        assert isinstance(bp, Blueprint)

    # Cyclic base inheritance must fail with ValueError.
    a_yaml = tmp_path / "a.yaml"
    b_yaml = tmp_path / "b.yaml"
    a_yaml.write_text(f"base: {b_yaml}\n", encoding="utf-8")
    b_yaml.write_text(f"base: {a_yaml}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cyclic blueprint inheritance"):
        load_blueprint(str(a_yaml))

    # Encoder/backbone flat vs. grid mismatch must fail validation.
    with pytest.raises(ValidationError, match="input"):
        Blueprint(
            encoder=SlidePuzzleConvEncoder(),
            backbone=ResMLPSpec(),
            head=ScalarHead(),
        )
    with pytest.raises(ValidationError, match="input"):
        Blueprint(
            encoder=SlidePuzzleOneHotEncoder(),
            backbone=ConvResSpec(),
            head=ScalarHead(),
        )

    # ResMLPSpec has no spatial axes and must reject norm_fn='instance'.
    with pytest.raises(ValueError, match="instance"):
        ResMLPSpec(norm_fn="instance")

    # resolve=False ensures OmegaConf resolvers like ${oc.env:...} are never evaluated.
    env_yaml = tmp_path / "env_interp.yaml"
    env_yaml.write_text(
        "encoder:\n  kind: slidepuzzle_onehot\n"
        "backbone:\n  kind: resmlp\n  norm_fn: '${oc.env:PATH,FALLBACK_SENTINEL}'\n"
        "head:\n  kind: scalar\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError) as exc_info:
        load_blueprint(str(env_yaml))
    assert "${oc.env:PATH,FALLBACK_SENTINEL}" in str(exc_info.value)


class _StubPDDLState(Xtructurable, bitpack="off"):
    atoms: FieldDescriptor.tensor(dtype=jnp.bool_, shape=(4,))

    @property
    def unpacked_atoms(self):
        return self.atoms


# Author: tinker495.
# Every analytic heuristic class must output non-negative finite distances, h(goal)==0 for
# goal-state puzzles, batched_distance == stacked distance, and admissible values on depth-1
# states for admissible heuristics; QFromHeuristic must equal step_cost + h(neighbor).
def test_analytic_heuristics_and_q_from_heuristic_contracts() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        goal_puzzles = [
            ("EmptyHeuristic", SlidePuzzle(3), EmptyHeuristic, True),
            ("SlidePuzzleHeuristic", SlidePuzzle(3), SlidePuzzleHeuristic, True),
            ("LightsOutHeuristic", LightsOut(3), LightsOutHeuristic, False),
            ("RubiksCubeHeuristic", RubiksCube(2), RubiksCubeHeuristic, False),
            # PancakeHeuristic uses directional (top + 1 != bottom), which returns 2 on 1-flip [2,1,3,4].
            ("PancakeHeuristic", PancakeSorting(4), PancakeHeuristic, False),
            ("MazeHeuristic", Maze(5), MazeHeuristic, True),
        ]
        for label, puzzle, h_cls, is_admissible in goal_puzzles:
            h = h_cls(puzzle)
            sc, st = puzzle.get_inits(jax.random.PRNGKey(0))
            goal = puzzle.solve_config_to_state_transform(sc)
            hp = h.prepare_heuristic_parameters(sc)
            h_goal = float(h.distance(hp, goal))
            h_start = float(h.distance(hp, st))
            assert np.isfinite(h_goal) and h_goal == pytest.approx(0.0, abs=1e-6), label
            assert np.isfinite(h_start) and h_start >= 0.0, label

            batch = jax.tree.map(lambda a, b: jnp.stack([a, b]), goal, st)
            batched = np.asarray(h.batched_distance(hp, batch))
            np.testing.assert_allclose(batched, [h_goal, h_start], atol=1e-5)

            if is_admissible:
                # 1-step inverse neighbor of goal has true optimal distance <= step_cost.
                inv_neighbors, inv_costs = puzzle.get_inverse_neighbours(sc, goal)
                finite_idx = np.flatnonzero(np.isfinite(np.asarray(inv_costs)))
                if finite_idx.size > 0:
                    idx0 = int(finite_idx[0])
                    nbr = jax.tree.map(lambda x: x[idx0], inv_neighbors)
                    assert float(h.distance(hp, nbr)) <= float(inv_costs[idx0]) + 1e-5, label

        # Non-single-goal puzzles (DotKnot, Sokoban, TSP): non-negative finite & batched parity.
        for label, puzzle, h_cls in (
            ("DotKnotHeuristic", DotKnot(4, color_num=2), DotKnotHeuristic),
            ("SokobanHeuristic", Sokoban(), SokobanHeuristic),
            ("TSPHeuristic", TSP(4), TSPHeuristic),
        ):
            h = h_cls(puzzle)
            sc, st = puzzle.get_inits(jax.random.PRNGKey(0))
            hp = h.prepare_heuristic_parameters(sc)
            d0 = float(h.distance(hp, st))
            assert np.isfinite(d0) and d0 >= 0.0, label
            batch = jax.tree.map(lambda x: jnp.stack([x, x]), st)
            np.testing.assert_allclose(
                np.asarray(h.batched_distance(hp, batch)), [d0, d0], atol=1e-5
            )

        # PDDLHeuristic: exact count of unsatisfied goal atoms, h(goal)==0, batched parity.
        stub_puzzle = types.SimpleNamespace(action_size=2)
        pddl_h = PDDLHeuristic(stub_puzzle)  # type: ignore[arg-type]
        sc_pddl = types.SimpleNamespace(
            GoalSpec=types.SimpleNamespace(
                GoalMask=jnp.array([True, False, True, True], dtype=jnp.bool_)
            )
        )
        st_goal = _StubPDDLState(atoms=jnp.array([True, False, True, True], dtype=jnp.bool_))
        st_miss2 = _StubPDDLState(atoms=jnp.array([True, True, False, False], dtype=jnp.bool_))
        assert float(pddl_h.distance(sc_pddl, st_goal)) == 0.0
        assert float(pddl_h.distance(sc_pddl, st_miss2)) == 2.0
        pddl_batch = jax.tree.map(lambda a, b: jnp.stack([a, b]), st_goal, st_miss2)
        np.testing.assert_allclose(
            np.asarray(pddl_h.batched_distance(sc_pddl, pddl_batch)), [0.0, 2.0]
        )

        # QFromHeuristic must match neighbor step_cost + h(neighbor) exactly.
        sp = SlidePuzzle(3)
        sp_h = SlidePuzzleHeuristic(sp)
        q_adapter = QFromHeuristic(sp_h)
        sc, st = sp.get_inits(jax.random.PRNGKey(3))
        qp = q_adapter.prepare_q_parameters(sc)
        q_vals = np.asarray(q_adapter.q_value(qp, st))
        nbrs, costs = sp.get_neighbours(sc, st)
        expected_q = np.asarray(sp_h.batched_distance(sc, nbrs) + costs)
        np.testing.assert_allclose(q_vals, expected_q, atol=1e-5)


# Author: tinker495.
# All 8 registered encoders in ENCODER_CLASSES_BY_KIND must emit finite arrays with the
# documented dimensionality (1D flat vs 3D grid), and supports_row_independent_inference must
# reflect norm choice and preserve exact single-vs-batched inference parity when True.
def test_all_eight_encoders_and_row_independent_inference_parity() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        assert len(ENCODER_CLASSES_BY_KIND) == 8
        rc = RubiksCube(2)
        sp = SlidePuzzle(3)
        lo = LightsOut(3)
        pk = PancakeSorting(4)
        sk = Sokoban()

        encoder_cases = [
            (RubiksCubeOneHotEncoder(goal="fixed"), rc, *rc.get_inits(jax.random.PRNGKey(0)), 1),
            (RubiksCubeOneHotEncoder(goal="random"), rc, *rc.get_inits(jax.random.PRNGKey(0)), 1),
            (SlidePuzzleOneHotEncoder(goal="fixed"), sp, *sp.get_inits(jax.random.PRNGKey(0)), 1),
            (SlidePuzzleOneHotEncoder(goal="random"), sp, *sp.get_inits(jax.random.PRNGKey(0)), 1),
            (SlidePuzzleConvEncoder(), sp, *sp.get_inits(jax.random.PRNGKey(0)), 3),
            (LightsOutFlatEncoder(goal="fixed"), lo, *lo.get_inits(jax.random.PRNGKey(0)), 1),
            (LightsOutFlatEncoder(goal="random"), lo, *lo.get_inits(jax.random.PRNGKey(0)), 1),
            (LightsOutConvEncoder(), lo, *lo.get_inits(jax.random.PRNGKey(0)), 3),
            (PancakeOneHotEncoder(goal="fixed"), pk, *pk.get_inits(jax.random.PRNGKey(0)), 1),
            (PancakeOneHotEncoder(goal="random"), pk, *pk.get_inits(jax.random.PRNGKey(0)), 1),
            (SokobanOneHotEncoder(), sk, *sk.get_inits(jax.random.PRNGKey(0)), 1),
        ]
        seen_kinds: set[str] = set()
        for enc, puz, sc, st, expected_ndim in encoder_cases:
            out = np.asarray(enc.encode(puz, sc, st))
            assert out.ndim == expected_ndim, enc.kind
            assert out.size > 0 and np.all(np.isfinite(out)), enc.kind
            seen_kinds.add(enc.kind)

        # WorldModelLatentEncoder: exact ((concat(current, target) - 0.5) * 2.0) contract.
        wm_enc = WorldModelLatentEncoder()
        wm_sc = types.SimpleNamespace(
            GoalSpec=types.SimpleNamespace(latent_unpacked=jnp.array([0, 1, 0, 1], dtype=jnp.uint8))
        )
        wm_st = types.SimpleNamespace(latent_unpacked=jnp.array([1, 0, 1, 0], dtype=jnp.uint8))
        wm_out = np.asarray(wm_enc.encode(None, wm_sc, wm_st), dtype=np.float32)
        assert wm_out.ndim == 1
        np.testing.assert_allclose(wm_out, [1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0], atol=1e-5)
        seen_kinds.add(wm_enc.kind)
        assert seen_kinds == set(ENCODER_CLASSES_BY_KIND.keys())

        # supports_row_independent_inference: float ResMLP with batch/layer norm is True at
        # training=False (exact batched-vs-single parity); AQT-quantized ResMLP is False.
        x = jax.random.normal(jax.random.PRNGKey(5), (4, 12), dtype=jnp.float32)
        for norm_name in ("layer", "batch"):
            model = ResMLPModel(
                cfg=ResMLPSpec(Res_N=1, initial_dim=16, hidden_dim=16, norm_fn=norm_name),
                head=ScalarHead(),
                action_size=1,
            )
            assert model.supports_row_independent_inference is True
            variables = model.init(jax.random.PRNGKey(6), x)
            batched_out = np.asarray(model.apply(variables, x, training=False))
            single_outs = np.concatenate(
                [
                    np.asarray(model.apply(variables, x[i : i + 1], training=False))
                    for i in range(4)
                ],
                axis=0,
            )
            np.testing.assert_allclose(batched_out, single_outs, atol=1e-4)

        aqt_model = ResMLPModel(
            cfg=ResMLPSpec(Res_N=1, initial_dim=16, hidden_dim=16, norm_fn="layer"),
            head=ScalarHead(),
            action_size=1,
            aqt_cfg=get_aqt_cfg("int8"),
        )
        assert aqt_model.supports_row_independent_inference is False


# Author: tinker495.
# get_aqt_cfg must resolve all 4 named quantization presets and reject invalid names;
# QuantMode.TRAIN must yield finite float32 gradients; to_inference(aqt_cfg='int8') must
# preserve int8 leaves in the frozen 'aqt' collection without mutating trained batch_stats.
def test_aqt_configs_train_grads_and_to_inference_int8_serving() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        for cfg_name in ("int8", "int4", "int4_w8a", "int8_w_only"):
            cfg = get_aqt_cfg(cfg_name)
            assert cfg is not None
        assert get_aqt_cfg(None) is None
        with pytest.raises(ValueError, match="Invalid AQT configuration"):
            get_aqt_cfg("invalid_aqt_mode")

        # QuantMode.TRAIN produces finite gradients on float32 master params.
        train_model = ResMLPModel(
            cfg=ResMLPSpec(Res_N=1, initial_dim=16, hidden_dim=16, norm_fn="layer"),
            head=ScalarHead(),
            action_size=1,
            aqt_cfg=get_aqt_cfg("int8"),
            quant_mode=aqt_flax.QuantMode.TRAIN,
        )
        x = jax.random.normal(jax.random.PRNGKey(30), (4, 16), dtype=jnp.float32)
        variables = train_model.init(jax.random.PRNGKey(31), x)

        def loss_fn(p):
            preds = train_model.apply(
                {"params": p}, x, training=True, rngs={"params": jax.random.PRNGKey(32)}
            )
            return jnp.mean((preds - 1.0) ** 2)

        loss_val, grads = jax.value_and_grad(loss_fn)(variables["params"])
        assert np.isfinite(float(loss_val))
        for leaf in jax.tree_util.tree_leaves(grads):
            assert np.all(np.isfinite(np.asarray(leaf)))

        # to_inference(aqt_cfg='int8') preserves int8 leaves in 'aqt' and leaves batch_stats intact.
        sp = SlidePuzzle(size=3)
        nh = make_tiny_neural_heuristic(sp)
        orig_bs = jax.tree.map(lambda a: np.asarray(a).copy(), nh.params["batch_stats"])
        nh.to_inference(aqt_cfg="int8")
        assert "aqt" in nh.params
        aqt_dtypes = {leaf.dtype for leaf in jax.tree_util.tree_leaves(nh.params["aqt"])}
        assert jnp.dtype(jnp.int8) in aqt_dtypes
        for before, after in zip(
            jax.tree_util.tree_leaves(orig_bs),
            jax.tree_util.tree_leaves(nh.params["batch_stats"]),
            strict=True,
        ):
            np.testing.assert_allclose(np.asarray(after, dtype=np.float32), before, atol=1e-2)

        sc, st = sp.get_inits(jax.random.PRNGKey(40))
        hp = nh.prepare_heuristic_parameters(sc)
        assert np.isfinite(float(nh.distance(hp, st)))

        # ConvResSpec is non-quantizable and must reject AQT conversion.
        conv_bp = load_blueprint(
            "slidepuzzle/conv", ("backbone.channels=8", "backbone.dense_dim=16")
        )
        conv_nh = NeuralHeuristic.from_blueprint(sp, conv_bp)
        with pytest.raises(ValueError, match="does not support AQT"):
            conv_nh.to_inference(aqt_cfg="int8")
