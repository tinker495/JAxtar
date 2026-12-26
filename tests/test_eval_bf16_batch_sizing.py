"""Training-eval bf16 alignment and hardware-aware eval batch sizing specs approved by tinker495."""

from __future__ import annotations

import contextlib
import ctypes
import math
import types
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from flax.core.frozen_dict import FrozenDict, freeze
from puxle import RubiksCube, SlidePuzzle

from cli.train_commands import train_session
from cli.train_commands.train_session import (
    TrainingEvalContext,
    finalize_training,
    run_training_eval,
)
from config.pydantic_models import DistTrainOptions, EvalOptions, PuzzleOptions
from helpers.metrics import AccuracyReport, SearchConfigSummary, SearchSweepReport
from heuristic.neuralheuristic.neuralheuristic_base import NeuralHeuristic
from JAxtar.utils.batch_switcher import (
    DEFAULT_BUCKET_ALIGNMENT,
    _largest_halfstep_leq,
    build_eval_radices,
)
from neural_util import hardware_specs, neural_distance_base
from neural_util.blueprint import ConvResSpec, ResMLPSpec, resolve_blueprint_for_puzzle
from neural_util.dtypes import DTYPE
from neural_util.hardware_specs import (
    GpuHardwareSpecs,
    _parse_gpu_topology_proto,
    _query_cuda_driver_specs,
    _query_gpu_specs_cached,
    query_active_gpu_hardware_specs,
)
from neural_util.neural_distance_base import (
    _GEMM_TILE_SIZE,
    _GPU_L2_TARGET_BYTES,
    _L2_PARAM_CONFLICT_FRACTION,
    _L2_SNAP_MARGIN,
    _L2_USABLE_FRACTION,
    _PREFERRED_EVAL_CAPS,
    _SM_FLOOR_WAVES,
    _TPU_PREFERRED_EVAL_BATCH_SIZE,
)
from neural_util.param_manager import (
    align_inference_params_dtype,
    align_params_dtype,
    load_params_with_metadata,
)


def _analytical_resmlp_fallback_cap(backbone: ResMLPSpec, effective_param_bytes: int) -> int:
    bytes_per_sample = max(
        2.6 * backbone.initial_dim,
        10.0 * backbone.hidden_dim * backbone.hidden_node_multiplier,
    )
    available_bytes = max(
        16 * 1024 * 1024,
        _GPU_L2_TARGET_BYTES - int(_L2_PARAM_CONFLICT_FRACTION * effective_param_bytes),
    )
    raw_cap = available_bytes / bytes_per_sample
    eligible = [cap for cap in _PREFERRED_EVAL_CAPS if cap <= raw_cap]
    return eligible[-1] if eligible else _PREFERRED_EVAL_CAPS[0]


def _analytical_gpu_regime_cap(
    specs: GpuHardwareSpecs,
    *,
    hidden_dim: int,
    effective_param_bytes: int,
    bytes_per_sample: float,
) -> tuple[int, str]:
    n_tiles_n = max(1, math.ceil(hidden_dim / _GEMM_TILE_SIZE))
    m_one_wave = math.ceil(specs.sm_count / n_tiles_n) * _GEMM_TILE_SIZE
    m_floor = math.ceil(_SM_FLOOR_WAVES * specs.sm_count / n_tiles_n) * _GEMM_TILE_SIZE
    m_l2 = (
        max(
            0.0,
            _L2_USABLE_FRACTION * specs.l2_cache_bytes
            - _L2_PARAM_CONFLICT_FRACTION * effective_param_bytes,
        )
        / bytes_per_sample
    )
    if m_l2 < m_one_wave:
        return _PREFERRED_EVAL_CAPS[-1], "stream"
    c_floor = next(
        (cap for cap in _PREFERRED_EVAL_CAPS if cap >= m_floor),
        _PREFERRED_EVAL_CAPS[-1],
    )
    l2_eligible = [cap for cap in _PREFERRED_EVAL_CAPS if cap <= _L2_SNAP_MARGIN * m_l2]
    c_l2 = l2_eligible[-1] if l2_eligible else _PREFERRED_EVAL_CAPS[0]
    return max(c_floor, c_l2), ("floor" if c_floor > c_l2 else "L2")


def _encode_varint(value: int) -> bytes:
    out = bytearray()
    while True:
        chunk = value & 0x7F
        value >>= 7
        if value:
            out.append(chunk | 0x80)
        else:
            out.append(chunk)
            return bytes(out)


def _pb_varint(field_num: int, value: int) -> bytes:
    return _encode_varint((field_num << 3) | 0) + _encode_varint(value)


def _pb_bytes(field_num: int, payload: bytes) -> bytes:
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(payload)) + payload


def _build_synthetic_topology_proto(
    *,
    core_count: int,
    memory_bandwidth: int,
    l2_cache_size: int,
    device_name: str = "NVIDIA GeForce RTX 5090",
) -> bytes:
    device_info = (
        _pb_varint(6, core_count)
        + _pb_varint(11, memory_bandwidth)
        + _pb_varint(12, l2_cache_size)
        + _pb_varint(14, 32 * 1024**3)
        + _pb_bytes(34, device_name.encode("utf-8"))
    )
    target_cfg = _pb_bytes(1, device_info)
    # Include outer field 6 = 1 (num_devices_per_partition) matching XLA GpuTopologyProto
    # to verify the parser does not mistake outer topology metadata for core_count.
    gpu_topology = _pb_varint(6, 1) + _pb_bytes(8, target_cfg)
    any_msg = _pb_bytes(1, b"type.googleapis.com/xla.GpuTopologyProto") + _pb_bytes(2, gpu_topology)
    return _pb_bytes(9, any_msg)


def _collection_dtypes(params: Any) -> dict[str, set[str]]:
    if not isinstance(params, dict):
        return {}
    return {
        col: {str(leaf.dtype) for leaf in jax.tree_util.tree_leaves(tree)}
        for col, tree in params.items()
    }


def _dummy_accuracy_report() -> AccuracyReport:
    return AccuracyReport(
        metrics={"mae": 0.5},
        y_true=np.array([1.0], dtype=np.float64),
        y_pred=np.array([1.5], dtype=np.float64),
        bins=[],
        model_role="heuristic",
        estimator_label="h(s)",
        eval_set_meta={},
    )


def _dummy_sweep_report() -> SearchSweepReport:
    summary = SearchConfigSummary(
        config_id="em_inf_cw_0.6_bs_1024",
        is_representative=True,
        expansion_margin=float("inf"),
        cost_weight=0.6,
        batch_size=1024,
        workload_scope="gpu_workload",
        gpu_workload_eligible=True,
        n_requested=1,
        n_attempted=1,
        n_solved=1,
        early_stopped=False,
        success_rate=100.0,
        nodes_median=10.0,
        nodes_mean=10.0,
        time_s_median=0.01,
        time_s_mean=0.01,
        path_cost=1.0,
    )
    return SearchSweepReport(
        summary_df=pd.DataFrame(
            [summary.to_row_dict(include_optimal=False, include_cost_gap=False)]
        ),
        results_df=pd.DataFrame(),
        representative_summary=summary,
        representative_config={"config_id": summary.config_id},
        configs=[{"config_id": summary.config_id}],
        node_metric_label="Nodes Generated",
        has_benchmark_optimal=False,
        has_benchmark_optimal_cost=False,
    )


# Author: tinker495.
# Body matmuls execute in DTYPE (bfloat16) even when training or direct callers hold
# float32 master weights. On the fallback L2 path (active CPU device),
# preferred_eval_batch_size must cap floating-point parameter leaf bytes at DTYPE width
# so float32 models do not suffer the artificial L2 budget cliff (e.g. rubikscube/resmlp
# falling below 4096 under uncapped fp32), while preserving exact narrower/non-floating
# leaf widths such as 1-byte AQT int8 qvalues, 1-byte float8 weights, and 4-byte int32
# metadata leaves on the half-step ladder.
def test_preferred_eval_batch_size_caps_floating_leaves_to_compute_dtype() -> None:
    compute_itemsize = int(jnp.dtype(DTYPE).itemsize)

    with jax.default_device(jax.devices("cpu")[0]):
        rc = RubiksCube()
        for bp_name, expected_bucket in (
            ("rubikscube/resmlp", 4096),
            ("rubikscube/resmlp-4m", 8192),
        ):
            bp = resolve_blueprint_for_puzzle(bp_name, (), rc)
            assert isinstance(bp.backbone, ResMLPSpec)
            model = NeuralHeuristic(rc, bp)
            shape_tree = jax.eval_shape(model.get_new_params)
            total_params = sum(int(leaf.size) for leaf in jax.tree_util.tree_leaves(shape_tree))

            # Derive expected cap analytically from _GPU_L2_TARGET_BYTES and DTYPE width.
            analytical_cap = _analytical_resmlp_fallback_cap(
                bp.backbone, total_params * compute_itemsize
            )
            assert analytical_cap == expected_bucket
            if bp_name == "rubikscube/resmlp":
                # Confirm the analytical fp32 cliff: uncapped 4 B/param drops below 4096.
                assert _analytical_resmlp_fallback_cap(bp.backbone, total_params * 4) == 3072

            model.params = jax.tree_util.tree_map(
                lambda s: np.zeros(s.shape, dtype=np.float32), shape_tree
            )
            cap_fp32 = model.preferred_eval_batch_size
            model.params = align_params_dtype(model.params, jnp.bfloat16)
            cap_bf16 = model.preferred_eval_batch_size
            model.params = None

            assert cap_fp32 == analytical_cap
            assert cap_bf16 == analytical_cap
            assert cap_fp32 == cap_bf16

        # Synthetic 40M-element boundary cases on rubikscube/resmlp (bytes_per_sample=13,000):
        #   1 B/elem -> 40 MB  -> (65.01M - 10M)/13000 = 4231.7 -> 4096
        #   2 B/elem -> 80 MB  -> (65.01M - 20M)/13000 = 3462.4 -> 3072 (half-step rung)
        #   4 B/elem -> 160 MB -> (65.01M - 40M)/13000 = 1924.0 -> 1024
        resmlp_bp = resolve_blueprint_for_puzzle("rubikscube/resmlp", (), rc)
        assert isinstance(resmlp_bp.backbone, ResMLPSpec)
        boundary_model = NeuralHeuristic(rc, resmlp_bp)
        n_elems = 40_000_000

        cases: list[tuple[str, Any, int, int]] = [
            ("jax_int8", {"aqt": {"q": jnp.zeros((n_elems,), dtype=jnp.int8)}}, 1, 4096),
            ("np_int8", {"aqt": {"q": np.zeros((n_elems,), dtype=np.int8)}}, 1, 4096),
            (
                "jax_float8",
                {"params": {"w": jnp.zeros((n_elems,), dtype=jnp.float8_e4m3fn)}},
                min(1, compute_itemsize),
                4096,
            ),
            (
                "jax_float32",
                {"params": {"w": jnp.zeros((n_elems,), dtype=jnp.float32)}},
                min(4, compute_itemsize),
                3072,
            ),
            (
                "np_float32",
                {"params": {"w": np.zeros((n_elems,), dtype=np.float32)}},
                min(4, compute_itemsize),
                3072,
            ),
            ("jax_int32", {"meta": {"i": jnp.zeros((n_elems,), dtype=jnp.int32)}}, 4, 1024),
        ]
        for label, param_tree, effective_itemsize, expected_bucket in cases:
            analytical_cap = _analytical_resmlp_fallback_cap(
                resmlp_bp.backbone, n_elems * effective_itemsize
            )
            assert analytical_cap == expected_bucket, label
            boundary_model.params = param_tree
            assert boundary_model.preferred_eval_batch_size == analytical_cap, label
            boundary_model.params = None


# Author: tinker495.
# A single hardcoded 62 MiB L2 target starves SMs on low-L2/high-SM GPUs (RTX 3090, A100,
# L40S, H100) and under-utilizes large L2 caches on Blackwell GPUs (RTX 5090, B200).
# Verify the 2-attribute (L2_bytes, N_SM) regime-switching model analytically across all
# 8 reference GPUs for ResMLP-14M and ResMLP-4M — covering DRAM streaming (M_L2 < M_1w ->
# 16384), SM wave floor dominance, and L2 half-step selection — plus fp32/bf16 invariance,
# ConvResSpec handling, and TPU device routing.
def test_preferred_eval_batch_size_hardware_aware_regime_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compute_itemsize = int(jnp.dtype(DTYPE).itemsize)
    mib = 1024 * 1024

    with jax.default_device(jax.devices("cpu")[0]):
        rc = RubiksCube()
        models_info: dict[str, tuple[NeuralHeuristic, int, int, float]] = {}
        for bp_name in ("rubikscube/resmlp", "rubikscube/resmlp-4m"):
            bp = resolve_blueprint_for_puzzle(bp_name, (), rc)
            assert isinstance(bp.backbone, ResMLPSpec)
            model = NeuralHeuristic(rc, bp)
            shape_tree = jax.eval_shape(model.get_new_params)
            total_params = sum(int(leaf.size) for leaf in jax.tree_util.tree_leaves(shape_tree))
            model.params = jax.tree_util.tree_map(
                lambda s: np.zeros(s.shape, dtype=np.float32), shape_tree
            )
            hidden_dim = bp.backbone.hidden_dim * bp.backbone.hidden_node_multiplier
            bps = max(2.6 * bp.backbone.initial_dim, 10.0 * hidden_dim)
            models_info[bp_name] = (model, hidden_dim, total_params * compute_itemsize, bps)

        gpu_matrix: list[tuple[str, GpuHardwareSpecs, tuple[int, str], tuple[int, str]]] = [
            ("RTX 3090", GpuHardwareSpecs(6 * mib, 82), (16384, "stream"), (16384, "stream")),
            ("A100 SXM", GpuHardwareSpecs(40 * mib, 108), (3072, "floor"), (6144, "floor")),
            ("RTX 4080S", GpuHardwareSpecs(64 * mib, 80), (4096, "L2"), (8192, "L2")),
            ("RTX 4090", GpuHardwareSpecs(72 * mib, 128), (4096, "L2"), (8192, "L2")),
            ("L40S", GpuHardwareSpecs(48 * mib, 142), (4096, "floor"), (6144, "L2")),
            ("H100 SXM5", GpuHardwareSpecs(50 * mib, 132), (4096, "floor"), (6144, "L2")),
            ("RTX 5090", GpuHardwareSpecs(96 * mib, 170), (6144, "L2"), (12288, "L2")),
            ("B200 HGX", GpuHardwareSpecs(126 * mib, 148), (8192, "L2"), (16384, "L2")),
        ]

        for gpu_name, specs, expected_14m, expected_4m in gpu_matrix:
            monkeypatch.setattr(
                neural_distance_base,
                "query_active_gpu_hardware_specs",
                lambda _s=specs: _s,
            )
            for bp_name, expected in (
                ("rubikscube/resmlp", expected_14m),
                ("rubikscube/resmlp-4m", expected_4m),
            ):
                model, hidden_dim, param_bytes_bf16, bps = models_info[bp_name]
                analytical_cap, regime = _analytical_gpu_regime_cap(
                    specs,
                    hidden_dim=hidden_dim,
                    effective_param_bytes=param_bytes_bf16,
                    bytes_per_sample=bps,
                )
                assert (analytical_cap, regime) == expected, f"{gpu_name} {bp_name}"
                assert model.preferred_eval_batch_size == analytical_cap, f"{gpu_name} {bp_name}"

        # Confirm fp32 vs bf16 invariance under the hardware-aware regime model (RTX 5090).
        rtx5090 = GpuHardwareSpecs(96 * mib, 170)
        monkeypatch.setattr(
            neural_distance_base, "query_active_gpu_hardware_specs", lambda: rtx5090
        )
        resmlp_model = models_info["rubikscube/resmlp"][0]
        cap_fp32 = resmlp_model.preferred_eval_batch_size
        resmlp_model.params = align_params_dtype(resmlp_model.params, jnp.bfloat16)
        assert resmlp_model.preferred_eval_batch_size == cap_fp32 == 6144

        for model, _, _, _ in models_info.values():
            model.params = None

        # Verify ConvResSpec uses max(dense_dim, channels) cleanly on DRAM-streaming vs L2 GPUs.
        sp = SlidePuzzle(size=3)
        conv_bp = resolve_blueprint_for_puzzle("slidepuzzle/conv", (), sp)
        assert isinstance(conv_bp.backbone, ConvResSpec)
        conv_model = NeuralHeuristic(sp, conv_bp)
        conv_shape = jax.eval_shape(conv_model.get_new_params)
        conv_params = sum(int(leaf.size) for leaf in jax.tree_util.tree_leaves(conv_shape))
        conv_model.params = jax.tree_util.tree_map(
            lambda s: np.zeros(s.shape, dtype=np.float32), conv_shape
        )
        enc_spec = jax.eval_shape(
            conv_model.pre_process, sp.SolveConfig.default(), sp.State.default()
        )
        spatial_elems = math.prod(enc_spec.shape[:-1]) * conv_bp.backbone.channels
        conv_bps = max(3.0 * spatial_elems, 10.0 * conv_bp.backbone.dense_dim)
        conv_hidden = max(conv_bp.backbone.dense_dim, conv_bp.backbone.channels)
        for specs in (GpuHardwareSpecs(6 * mib, 82), GpuHardwareSpecs(64 * mib, 80)):
            monkeypatch.setattr(
                neural_distance_base,
                "query_active_gpu_hardware_specs",
                lambda _s=specs: _s,
            )
            expected_conv_cap, _ = _analytical_gpu_regime_cap(
                specs,
                hidden_dim=conv_hidden,
                effective_param_bytes=conv_params * compute_itemsize,
                bytes_per_sample=conv_bps,
            )
            assert conv_model.preferred_eval_batch_size == expected_conv_cap
        conv_model.params = None

        # Active TPU device must short-circuit to _TPU_PREFERRED_EVAL_BATCH_SIZE.
        monkeypatch.setattr(
            neural_distance_base,
            "get_active_device",
            lambda: types.SimpleNamespace(platform="tpu", local_hardware_id=0, device_kind="TPU"),
        )
        assert conv_model.preferred_eval_batch_size == _TPU_PREFERRED_EVAL_BATCH_SIZE


# Author: tinker495.
# Hardware-attribute probing must respect jax.default_device(cpu) scopes without touching
# libcuda.so.1 or XLA topologies, index CUDA devices by local_hardware_id (not logical
# device.id when JAX_CUDA_VISIBLE_DEVICES remaps ordinals), fall back cleanly from CUDA
# to serialized DeviceTopology protobuf parsing (ROCm / non-CUDA GPUs), and return None
# safely on driver failures or malformed/out-of-range protobuf payloads.
def test_hardware_specs_active_device_cuda_ctypes_and_topology_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _query_gpu_specs_cached.cache_clear()
    try:
        # 1. CPU default_device scope must bypass both CUDA ctypes and topology queries.
        with jax.default_device(jax.devices("cpu")[0]):
            with monkeypatch.context() as mp:
                mp.setattr(
                    hardware_specs,
                    "_query_cuda_driver_specs",
                    lambda _ord: (_ for _ in ()).throw(AssertionError("CUDA must not be called")),
                )
                mp.setattr(
                    hardware_specs,
                    "_query_topology_specs",
                    lambda _plat: (_ for _ in ()).throw(
                        AssertionError("topology must not be called")
                    ),
                )
                assert query_active_gpu_hardware_specs() is None

        # 2. CUDA ctypes path must pass local_hardware_id (ordinal=2, not logical id=0)
        #    and query attributes 16 (SM count) & 38 (L2 cache bytes), then hit cache.
        cuda_calls: list[tuple[str, Any]] = []

        class _Fn:
            def __init__(self, fn: Any) -> None:
                self._fn = fn
                self.argtypes: Any = None
                self.restype: Any = None

            def __call__(self, *args: Any) -> int:
                return int(self._fn(*args))

        class _FakeCudaLib:
            def __init__(self, *, fail_init: bool = False, l2_val: int = 67_108_864) -> None:
                self._fail_init = fail_init
                self._l2_val = l2_val
                self.cuInit = _Fn(self._cu_init)
                self.cuDeviceGet = _Fn(self._cu_device_get)
                self.cuDeviceGetAttribute = _Fn(self._cu_device_get_attribute)

            def _cu_init(self, flags: int) -> int:
                cuda_calls.append(("cuInit", flags))
                return 1 if self._fail_init else 0

            def _cu_device_get(self, out_ptr: Any, ordinal: int) -> int:
                cuda_calls.append(("cuDeviceGet", ordinal))
                ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_int))[0] = 100 + ordinal
                return 0

            def _cu_device_get_attribute(self, out_ptr: Any, attr: int, dev: int) -> int:
                cuda_calls.append(("cuDeviceGetAttribute", (attr, dev)))
                val = 80 if attr == 16 else self._l2_val
                ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_int))[0] = val
                return 0

        fake_gpu_dev = types.SimpleNamespace(
            id=0, platform="gpu", local_hardware_id=2, device_kind="FakeCUDA"
        )
        with monkeypatch.context() as mp:
            mp.setattr(hardware_specs, "get_active_device", lambda: fake_gpu_dev)
            mp.setattr(ctypes, "CDLL", lambda name: _FakeCudaLib())
            first = query_active_gpu_hardware_specs()
            second = query_active_gpu_hardware_specs()
            assert first == GpuHardwareSpecs(l2_cache_bytes=67_108_864, sm_count=80)
            assert second == first
            assert cuda_calls == [
                ("cuInit", 0),
                ("cuDeviceGet", 2),
                ("cuDeviceGetAttribute", (16, 102)),
                ("cuDeviceGetAttribute", (38, 102)),
            ]

        # 3. Direct CUDA guard checks: negative/bool ordinal, failed cuInit, non-positive value.
        assert _query_cuda_driver_specs(-1) is None
        assert _query_cuda_driver_specs(True) is None
        with monkeypatch.context() as mp:
            mp.setattr(ctypes, "CDLL", lambda _n: _FakeCudaLib(fail_init=True))
            assert _query_cuda_driver_specs(0) is None
        with monkeypatch.context() as mp:
            mp.setattr(ctypes, "CDLL", lambda _n: _FakeCudaLib(l2_val=0))
            assert _query_cuda_driver_specs(0) is None

        # 4. When libcuda.so.1 is missing (e.g. ROCm), fall back to topology protobuf parsing.
        _query_gpu_specs_cached.cache_clear()
        rtx5090_proto = _build_synthetic_topology_proto(
            core_count=170,
            memory_bandwidth=1_792_000_000_000,
            l2_cache_size=96 * 1024 * 1024,
        )
        topo_platforms: list[str] = []

        class _FakeTopo:
            def serialize(self) -> bytes:
                return rtx5090_proto

        rocm_dev = types.SimpleNamespace(
            id=0, platform="gpu", local_hardware_id=0, device_kind="FakeROCm"
        )
        with monkeypatch.context() as mp:
            mp.setattr(hardware_specs, "get_active_device", lambda: rocm_dev)
            mp.setattr(
                ctypes,
                "CDLL",
                lambda _n: (_ for _ in ()).throw(OSError("libcuda.so.1: cannot open")),
            )
            import jax.experimental.topologies as jax_topologies

            def _fake_get_topo(platform: str | None = None) -> _FakeTopo:
                topo_platforms.append(str(platform))
                return _FakeTopo()

            mp.setattr(jax_topologies, "get_attached_topology", _fake_get_topo)
            assert query_active_gpu_hardware_specs() == GpuHardwareSpecs(
                l2_cache_bytes=96 * 1024 * 1024,
                sm_count=170,
            )
            assert topo_platforms == ["gpu"]

        # Both CUDA and topology failing must cleanly return None (62 MiB fallback).
        _query_gpu_specs_cached.cache_clear()
        with monkeypatch.context() as mp:
            mp.setattr(hardware_specs, "get_active_device", lambda: rocm_dev)
            mp.setattr(
                ctypes,
                "CDLL",
                lambda _n: (_ for _ in ()).throw(OSError("no libcuda")),
            )
            mp.setattr(
                jax_topologies,
                "get_attached_topology",
                lambda platform=None: (_ for _ in ()).throw(NotImplementedError("unsupported")),
            )
            assert query_active_gpu_hardware_specs() is None

        # 5. Protobuf parser edge cases: valid nested proto, truncated, invalid wire type,
        #    missing memory_bandwidth, out-of-range values, and excessive nesting depth.
        assert _parse_gpu_topology_proto(rtx5090_proto) == GpuHardwareSpecs(
            l2_cache_bytes=96 * 1024 * 1024,
            sm_count=170,
        )
        assert _parse_gpu_topology_proto(b"") is None
        assert _parse_gpu_topology_proto(rtx5090_proto[:-3]) is None
        assert _parse_gpu_topology_proto(b"\x0f\x00\x00\x00\x00\x00\x00") is None
        # Missing memory_bandwidth (field 11) must not match.
        no_bw = _pb_varint(6, 80) + _pb_varint(12, 64 * 1024 * 1024)
        assert _parse_gpu_topology_proto(no_bw) is None
        # Out-of-range core_count / l2_cache_size must not match.
        bad_range = _build_synthetic_topology_proto(
            core_count=99999,
            memory_bandwidth=1_000_000_000_000,
            l2_cache_size=64 * 1024 * 1024,
        )
        assert _parse_gpu_topology_proto(bad_range) is None
        # Exceeding max_depth must fail closed.
        deep = _pb_varint(6, 80) + _pb_varint(11, 700_000_000_000) + _pb_varint(12, 64 * 1024**2)
        for _ in range(8):
            deep = _pb_bytes(1, deep)
        assert _parse_gpu_topology_proto(deep) is None
    finally:
        _query_gpu_specs_cached.cache_clear()


# Author: tinker495.
# Expanding _PREFERRED_EVAL_CAPS with half-step rungs {3072, 6144, 12288} breaks
# monotonicity in build_eval_radices whenever eff_cap < r0 snapped down to a power of two
# (e.g. flat=4096, eff=3072 dropped cap=4096 to r0=2048 while cap=3072 kept r0=3072).
# Verify _largest_halfstep_leq honors 128-lane alignment (snapping 192..255 to 128) and
# build_eval_radices preserves exact mutual divisibility (r0 % r1 == 0, r1 % r2 == 0),
# 128-alignment, and monotonicity of r0(cap) across all half-step caps and eff_cap sizes.
def test_batch_switcher_halfstep_radices_monotonicity_and_divisibility() -> None:
    # _largest_halfstep_leq alignment and boundary behavior.
    assert _largest_halfstep_leq(128) == 128
    for small_eff in (192, 200, 255):
        # 192 is not 128-aligned; must snap down to 128 under default alignment=128.
        assert _largest_halfstep_leq(small_eff) == 128
    assert _largest_halfstep_leq(192, alignment=1) == 192
    assert _largest_halfstep_leq(384) == 384
    assert _largest_halfstep_leq(768) == 768
    assert _largest_halfstep_leq(1536) == 1536
    assert _largest_halfstep_leq(3072) == 3072
    assert _largest_halfstep_leq(4095) == 3072
    assert _largest_halfstep_leq(6144) == 6144
    assert _largest_halfstep_leq(11000) == 8192
    assert _largest_halfstep_leq(12288) == 12288
    assert _largest_halfstep_leq(16384) == 16384

    # Exact radix tuples, 128-alignment, and mutual divisibility for all 8 half-step caps.
    expected_halfsteps = {
        3072: (3072, 1536, 384),
        6144: (6144, 3072, 768),
        12288: (12288, 3072, 768),
    }
    for cap in _PREFERRED_EVAL_CAPS:
        radices, folds = build_eval_radices(120_000, preferred_batch_size=cap)
        assert radices[0] == cap
        if cap in expected_halfsteps:
            assert radices == expected_halfsteps[cap]
        assert len(folds) == len(radices) - 1
        assert all(r % DEFAULT_BUCKET_ALIGNMENT == 0 for r in radices)
        assert all(radices[i] % radices[i + 1] == 0 for i in range(len(radices) - 1))

    # Specific non-monotonicity regression scenarios documented for half-step caps.
    rads_4096_3072, _ = build_eval_radices(4096, preferred_batch_size=3072, effective_max_size=3072)
    rads_4096_4096, _ = build_eval_radices(4096, preferred_batch_size=4096, effective_max_size=3072)
    assert rads_4096_3072[0] == 3072
    assert rads_4096_4096[0] == 3072

    rads_12k_6144, _ = build_eval_radices(
        12_000, preferred_batch_size=6144, effective_max_size=11_000
    )
    rads_12k_12288, _ = build_eval_radices(
        12_000, preferred_batch_size=12288, effective_max_size=11_000
    )
    assert rads_12k_6144[0] == 6144
    assert rads_12k_12288[0] == 8192
    assert rads_12k_12288[0] >= rads_12k_6144[0]

    # Broad monotonicity, alignment, and divisibility sweep across eff_cap regimes.
    for flat, eff in (
        (256, 200),
        (512, 384),
        (1024, 768),
        (4096, 3072),
        (6000, 4500),
        (8192, 6144),
        (12_000, 11_000),
        (16_384, 12_288),
        (120_000, 110_000),
    ):
        prev_r0 = 0
        for cap in _PREFERRED_EVAL_CAPS:
            radices, _ = build_eval_radices(flat, preferred_batch_size=cap, effective_max_size=eff)
            assert radices[0] >= prev_r0, (flat, eff, cap, radices)
            assert all(r % DEFAULT_BUCKET_ALIGNMENT == 0 for r in radices), (
                flat,
                eff,
                cap,
                radices,
            )
            assert all(radices[i] % radices[i + 1] == 0 for i in range(len(radices) - 1)), (
                flat,
                eff,
                cap,
                radices,
            )
            prev_r0 = radices[0]


# Author: tinker495.
# Training evaluation must align 2D+ body weights to INFERENCE_PARAM_DTYPE (bf16) while
# keeping batch_stats, 1D parameters, and HEAD_DTYPE subtrees in float32 so in-training
# Eval/search matches checkpoint serving (to_inference) without bf16 epilogue/BN drift,
# while enforcing all three training invariants: (1) finalize_training checkpoints stay
# float32, (2) Stage 1 accuracy evaluation runs before the swap on float32 orig_params to
# avoid double-JIT of ModelAccuracyEvaluator._predict, and (3) orig_params is unconditionally
# restored on normal return and on exceptions (including align_inference_params_dtype
# failure), with no-op guards when INFERENCE_PARAM_DTYPE is None or orig_params is None.
def test_run_training_eval_aligns_search_params_and_restores_fp32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        puzzle = SlidePuzzle(size=3)
        bp = resolve_blueprint_for_puzzle(
            "slidepuzzle/resmlp",
            ("backbone.initial_dim=16", "backbone.hidden_dim=16", "backbone.Res_N=1"),
            puzzle,
        )
        model = NeuralHeuristic.from_blueprint(puzzle, bp)
        assert "params" in model.params and "batch_stats" in model.params
        orig_params: dict[str, Any] = {
            **model.params,
            "meta": {"step_counter": jnp.array(7, dtype=jnp.int32)},
        }
        model.params = orig_params

        events: list[tuple[str, bool, dict[str, set[str]]]] = []
        expected_orig_ref: list[Any] = [orig_params]

        class _FakePbar:
            @contextlib.contextmanager
            def pause(self):
                yield

        class _FakeAccuracyEvaluator:
            def evaluate(self, params: Any) -> AccuracyReport:
                events.append(
                    ("accuracy", params is expected_orig_ref[0], _collection_dtypes(params))
                )
                return _dummy_accuracy_report()

        class _FakeReporter:
            def report_evaluation(self, **kwargs: Any) -> None:
                del kwargs
                events.append(
                    (
                        "report",
                        model.params is expected_orig_ref[0],
                        _collection_dtypes(model.params),
                    )
                )

        class _FakeSweepEvaluator:
            def __init__(self, **kwargs: Any) -> None:
                sm = kwargs["search_model"]
                self.search_model = sm
                self.benchmark_meta = None
                events.append(
                    ("sweep_init", sm.params is expected_orig_ref[0], _collection_dtypes(sm.params))
                )

            def run(self) -> SearchSweepReport:
                sm = self.search_model
                events.append(
                    ("sweep_run", sm.params is expected_orig_ref[0], _collection_dtypes(sm.params))
                )
                if sm.params is not None:
                    out = sm._model_values(
                        sm.params, puzzle.SolveConfig.default(), puzzle.State.default()
                    )
                    assert bool(jnp.all(jnp.isfinite(out)))
                return _dummy_sweep_report()

        ctx = TrainingEvalContext(
            train_options=DistTrainOptions(eval_count=1, accuracy_eval_count=1),
            search_model=model,
            search_model_name="heuristic",
            eval_puzzle=puzzle,
            eval_puzzle_name="n-puzzle-3",
            eval_puzzle_opts=PuzzleOptions(puzzle="n-puzzle-3"),
            eval_kwargs={},
            reporter=_FakeReporter(),  # type: ignore[arg-type]
            accuracy_evaluator=_FakeAccuracyEvaluator(),  # type: ignore[arg-type]
            pbar=_FakePbar(),
        )

        monkeypatch.setattr(train_session, "print_config", lambda *args, **kwargs: None)
        monkeypatch.setattr(train_session, "SearchSweepEvaluator", _FakeSweepEvaluator)

        # 1. Normal path: fp32 Stage 1 accuracy -> selective bf16 Stage 2 sweep -> fp32 restore.
        run_training_eval(
            ctx=ctx,
            step=10,
            eval_options=EvalOptions(num_eval=1),
            output_dir=tmp_path / "eval_normal",
        )
        expected_fp32_dtypes = {
            "params": {"float32"},
            "batch_stats": {"float32"},
            "meta": {"int32"},
        }
        expected_inference_dtypes = {
            "params": {"bfloat16", "float32"},
            "batch_stats": {"float32"},
            "meta": {"int32"},
        }
        assert [name for name, _, _ in events] == ["accuracy", "sweep_init", "sweep_run", "report"]
        assert events[0] == ("accuracy", True, expected_fp32_dtypes)
        assert events[1] == ("sweep_init", False, expected_inference_dtypes)
        assert events[2] == ("sweep_run", False, expected_inference_dtypes)
        assert events[3] == ("report", True, expected_fp32_dtypes)
        assert model.params is orig_params
        assert _collection_dtypes(orig_params) == expected_fp32_dtypes

        # 2. Exception in evaluator.run() still restores orig_params (fp32).
        class _ExplodingSweepEvaluator(_FakeSweepEvaluator):
            def run(self) -> SearchSweepReport:
                raise RuntimeError("sweep failed")

        with monkeypatch.context() as mp:
            mp.setattr(train_session, "SearchSweepEvaluator", _ExplodingSweepEvaluator)
            with pytest.raises(RuntimeError, match="sweep failed"):
                run_training_eval(
                    ctx=ctx,
                    step=10,
                    eval_options=EvalOptions(num_eval=1),
                    output_dir=tmp_path / "eval_run_error",
                )
        assert model.params is orig_params
        assert _collection_dtypes(model.params) == expected_fp32_dtypes

        # 3. Exception in align_inference_params_dtype() restores orig_params cleanly.
        with monkeypatch.context() as mp:
            mp.setattr(
                train_session,
                "align_inference_params_dtype",
                lambda *_args, **_kwargs: (_ for _ in ()).throw(MemoryError("simulated oom")),
            )
            with pytest.raises(MemoryError, match="simulated oom"):
                run_training_eval(
                    ctx=ctx,
                    step=10,
                    eval_options=EvalOptions(num_eval=1),
                    output_dir=tmp_path / "eval_align_error",
                )
        assert model.params is orig_params
        assert _collection_dtypes(model.params) == expected_fp32_dtypes

        # 4. Guard: INFERENCE_PARAM_DTYPE=None leaves params unswapped in fp32.
        events.clear()
        with monkeypatch.context() as mp:
            mp.setattr(train_session, "INFERENCE_PARAM_DTYPE", None)
            run_training_eval(
                ctx=ctx,
                step=10,
                eval_options=EvalOptions(num_eval=1),
                output_dir=tmp_path / "eval_dtype_none",
            )
        assert events[1] == ("sweep_init", True, expected_fp32_dtypes)
        assert events[2] == ("sweep_run", True, expected_fp32_dtypes)
        assert model.params is orig_params

        # 5. Guard: orig_params=None is a safe no-op.
        events.clear()
        model.params = None
        expected_orig_ref[0] = None
        run_training_eval(
            ctx=ctx,
            step=10,
            eval_options=EvalOptions(num_eval=1),
            output_dir=tmp_path / "eval_params_none",
            precomputed_accuracy=_dummy_accuracy_report(),
        )
        assert events == [
            ("sweep_init", True, {}),
            ("sweep_run", True, {}),
            ("report", True, {}),
        ]
        assert model.params is None

        # 6. finalize_training saves float32 checkpoint before search eval and restores fp32.
        events.clear()
        fp32_final_params = NeuralHeuristic.from_blueprint(puzzle, bp).params
        model.params = fp32_final_params
        expected_orig_ref[0] = fp32_final_params
        fake_state = types.SimpleNamespace(get_full_eval_params=lambda: fp32_final_params)
        fake_logger = types.SimpleNamespace(
            log_dir=str(tmp_path),
            log_artifact=lambda *_args, **_kwargs: None,
            close=lambda: None,
        )
        finalize_training(
            ctx=ctx,
            state=fake_state,  # type: ignore[arg-type]
            save_prefix="heuristic",
            steps=10,
            eval_options=EvalOptions(num_eval=1),
            logger=fake_logger,
        )

        saved_params, _ = load_params_with_metadata(str(tmp_path / "heuristic_final.pkl"))
        assert _collection_dtypes(saved_params) == {
            "params": {"float32"},
            "batch_stats": {"float32"},
        }
        assert events[0] == (
            "accuracy",
            True,
            {"params": {"float32"}, "batch_stats": {"float32"}},
        )
        assert events[1] == (
            "sweep_init",
            False,
            {"params": {"bfloat16", "float32"}, "batch_stats": {"float32"}},
        )
        assert events[2] == (
            "sweep_run",
            False,
            {"params": {"bfloat16", "float32"}, "batch_stats": {"float32"}},
        )
        assert model.params is fp32_final_params
        assert _collection_dtypes(model.params) == {
            "params": {"float32"},
            "batch_stats": {"float32"},
        }


# Author: tinker495.
# Regression spec for #371: downcasting batch_stats, 1D biases/norm/activation leaves, or
# HEAD_DTYPE subtrees (final_dense, tail_head_resblocks_*, logit_scale) to bfloat16 causes
# XLA GEMM epilogue truncation before BatchNorm and BN/head precision loss. Verify that
# align_inference_params_dtype / to_inference casts only 2D+ body kernels inside 'params'
# across ResMLP (standard, tail_head_precision=1, hlg), ConvResModel, and FrozenDict/'aqt'
# containers, and preserves float32 master-weight predictions.
def test_align_inference_params_dtype_preserves_precision_and_matches_fp32() -> None:
    with jax.default_device(jax.devices("cpu")[0]):
        rc = RubiksCube()
        sp = SlidePuzzle(size=3)

        cases: list[tuple[str, Any, str, tuple[str, ...]]] = [
            (
                "resmlp_standard",
                rc,
                "rubikscube/resmlp-4m",
                ("backbone.Res_N=1", "backbone.initial_dim=32", "backbone.hidden_dim=16"),
            ),
            (
                "resmlp_tail_head",
                rc,
                "rubikscube/resmlp-4m",
                (
                    "backbone.Res_N=2",
                    "backbone.initial_dim=32",
                    "backbone.hidden_dim=16",
                    "backbone.tail_head_precision=1",
                ),
            ),
            (
                "resmlp_hlg",
                rc,
                "rubikscube/resmlp-hlg",
                ("backbone.Res_N=1", "backbone.initial_dim=32", "backbone.hidden_dim=16"),
            ),
            (
                "conv_res",
                sp,
                "slidepuzzle/conv",
                ("backbone.channels=8", "backbone.dense_dim=16"),
            ),
        ]

        for label, puzzle, bp_name, overrides in cases:
            bp = resolve_blueprint_for_puzzle(bp_name, overrides, puzzle)
            model = NeuralHeuristic.from_blueprint(puzzle, bp)
            leaves, treedef = jax.tree_util.tree_flatten_with_path(model.params)
            keys = jax.random.split(jax.random.PRNGKey(371), len(leaves))
            perturbed_leaves = []
            for (path, leaf), key in zip(leaves, keys, strict=True):
                path_keys = [e.key for e in path if isinstance(e, jax.tree_util.DictKey)]
                if jnp.issubdtype(leaf.dtype, jnp.floating):
                    val = leaf + jax.random.normal(key, leaf.shape, dtype=jnp.float32) * 0.5
                    if path_keys and path_keys[0] == "batch_stats" and path_keys[-1] == "var":
                        val = jnp.abs(val) + 0.05
                    perturbed_leaves.append(val)
                else:
                    perturbed_leaves.append(leaf)
            fp32_params = jax.tree_util.tree_unflatten(treedef, perturbed_leaves)

            model.params = fp32_params
            scs, sts = jax.vmap(lambda k: puzzle.get_inits(k))(
                jax.random.split(jax.random.PRNGKey(7), 8)
            )
            xs = jax.vmap(model.pre_process)(scs, sts)
            y_fp32 = np.asarray(model.model.apply(fp32_params, xs, training=False))

            model.to_inference()
            inf_params = model.params

            saw_body_bf16 = False
            for path, leaf in jax.tree_util.tree_leaves_with_path(inf_params):
                path_keys = [e.key for e in path if isinstance(e, jax.tree_util.DictKey)]
                in_head = any(
                    isinstance(k, str)
                    and (k in ("final_dense", "logit_scale") or k.startswith("tail_head_resblocks"))
                    for k in path_keys[1:]
                )
                is_body_kernel = (
                    bool(path_keys) and path_keys[0] == "params" and not in_head and leaf.ndim >= 2
                )
                if is_body_kernel:
                    assert leaf.dtype == jnp.bfloat16, (label, path_keys, leaf.dtype)
                    saw_body_bf16 = True
                else:
                    assert leaf.dtype == jnp.float32, (label, path_keys, leaf.dtype)
            assert saw_body_bf16, label

            y_inf = np.asarray(model.model.apply(inf_params, xs, training=False))
            np.testing.assert_allclose(y_inf, y_fp32, atol=1e-5, rtol=0.0, err_msg=label)

        # FrozenDict container and non-'params' collections ('aqt', 'batch_stats') stay intact.
        frozen_vars = freeze(
            {
                "params": {
                    "initial_mlp": {
                        "Dense_0": {
                            "kernel": jnp.ones((8, 8), dtype=jnp.float32),
                            "bias": jnp.ones((8,), dtype=jnp.float32),
                        }
                    },
                    "final_dense": {
                        "kernel": jnp.ones((8, 1), dtype=jnp.float32),
                        "bias": jnp.ones((1,), dtype=jnp.float32),
                    },
                },
                "batch_stats": {"initial_mlp": {"BatchNorm_0": {"mean": jnp.ones((8,))}}},
                "aqt": {
                    "q": jnp.ones((8, 8), dtype=jnp.int8),
                    "scale": jnp.ones((8, 8), dtype=jnp.float32),
                },
            }
        )
        aligned_frozen = align_inference_params_dtype(frozen_vars, jnp.bfloat16)
        assert isinstance(aligned_frozen, FrozenDict)
        assert aligned_frozen["params"]["initial_mlp"]["Dense_0"]["kernel"].dtype == jnp.bfloat16
        assert aligned_frozen["params"]["initial_mlp"]["Dense_0"]["bias"].dtype == jnp.float32
        assert aligned_frozen["params"]["final_dense"]["kernel"].dtype == jnp.float32
        assert aligned_frozen["params"]["final_dense"]["bias"].dtype == jnp.float32
        assert (
            aligned_frozen["batch_stats"]["initial_mlp"]["BatchNorm_0"]["mean"].dtype == jnp.float32
        )
        assert aligned_frozen["aqt"]["q"].dtype == jnp.int8
        assert aligned_frozen["aqt"]["scale"].dtype == jnp.float32
