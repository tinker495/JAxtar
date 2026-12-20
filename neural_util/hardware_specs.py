"""Runtime GPU hardware geometry queries (L2 cache bytes, SM count) for batch sizing."""

from __future__ import annotations

import ctypes
import functools
from dataclasses import dataclass

import jax

# Stable NVIDIA CUDA Driver API attribute enum values from cuda.h (CUdevice_attribute).
_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
_CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38

# XLA stream_executor::GpuDeviceInfoProto wire field numbers (ROCm/non-CUDA fallback).
_PROTO_GPU_CORE_COUNT_FIELD = 6
_PROTO_GPU_MEMORY_BANDWIDTH_FIELD = 11
_PROTO_GPU_L2_CACHE_SIZE_FIELD = 12

# Plausibility bounds that prevent nested non-device protobuf blobs from matching.
_MIN_SM_COUNT = 1
_MAX_SM_COUNT = 4096
_MIN_L2_CACHE_BYTES = 256 * 1024
_MAX_L2_CACHE_BYTES = 4 * 1024 * 1024 * 1024
_MIN_MEMORY_BANDWIDTH_BPS = 10**9
_MAX_MEMORY_BANDWIDTH_BPS = 10**15
_MAX_PROTO_DEPTH = 6


@dataclass(frozen=True)
class GpuHardwareSpecs:
    """Static GPU L2 cache size and streaming-multiprocessor count."""

    l2_cache_bytes: int
    sm_count: int


def get_active_device() -> jax.Device | None:
    """Return the active JAX default device, respecting ``jax.default_device`` scopes."""
    default_device = jax.config.jax_default_device
    if default_device is not None:
        return default_device
    try:
        devices = jax.devices()
    except (RuntimeError, ValueError):
        return None
    return devices[0] if devices else None


def _query_cuda_driver_specs(ordinal: int) -> GpuHardwareSpecs | None:
    """Query ``(l2_cache_bytes, sm_count)`` via ``libcuda.so.1`` without creating a context."""
    if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
        return None
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
        cu_init = libcuda.cuInit
        cu_device_get = libcuda.cuDeviceGet
        cu_device_get_attribute = libcuda.cuDeviceGetAttribute
    except (OSError, AttributeError):
        return None

    cu_init.argtypes = [ctypes.c_uint]
    cu_init.restype = ctypes.c_int
    cu_device_get.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    cu_device_get.restype = ctypes.c_int
    cu_device_get_attribute.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
    ]
    cu_device_get_attribute.restype = ctypes.c_int

    if cu_init(0) != 0:
        return None

    device_handle = ctypes.c_int(0)
    if cu_device_get(ctypes.byref(device_handle), ordinal) != 0:
        return None

    sm_count = ctypes.c_int(0)
    l2_bytes = ctypes.c_int(0)
    if (
        cu_device_get_attribute(
            ctypes.byref(sm_count),
            _CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            device_handle.value,
        )
        != 0
    ):
        return None
    if (
        cu_device_get_attribute(
            ctypes.byref(l2_bytes),
            _CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
            device_handle.value,
        )
        != 0
    ):
        return None

    if sm_count.value <= 0 or l2_bytes.value <= 0:
        return None
    return GpuHardwareSpecs(
        l2_cache_bytes=int(l2_bytes.value),
        sm_count=int(sm_count.value),
    )


def _decode_varint(data: bytes, pos: int, end: int) -> tuple[int, int] | None:
    value = 0
    shift = 0
    while pos < end and shift < 70:
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return value, pos
        shift += 7
    return None


def _parse_gpu_topology_proto(
    payload: bytes, *, max_depth: int = _MAX_PROTO_DEPTH
) -> GpuHardwareSpecs | None:
    """Walk serialized XLA DeviceTopology bytes to extract ``GpuDeviceInfoProto`` geometry."""

    def _walk(data: bytes, depth: int) -> GpuHardwareSpecs | None:
        if depth > max_depth or len(data) < 6:
            return None
        pos = 0
        end = len(data)
        core_count: int | None = None
        mem_bw: int | None = None
        l2_bytes: int | None = None
        submessages: list[bytes] = []

        while pos < end:
            decoded_tag = _decode_varint(data, pos, end)
            if decoded_tag is None:
                return None
            tag, pos = decoded_tag
            field_num = tag >> 3
            wire_type = tag & 0x7
            if field_num == 0:
                return None

            if wire_type == 0:
                decoded_val = _decode_varint(data, pos, end)
                if decoded_val is None:
                    return None
                val, pos = decoded_val
                if field_num == _PROTO_GPU_CORE_COUNT_FIELD:
                    core_count = val
                elif field_num == _PROTO_GPU_MEMORY_BANDWIDTH_FIELD:
                    mem_bw = val
                elif field_num == _PROTO_GPU_L2_CACHE_SIZE_FIELD:
                    l2_bytes = val
            elif wire_type == 1:
                if pos + 8 > end:
                    return None
                pos += 8
            elif wire_type == 2:
                decoded_len = _decode_varint(data, pos, end)
                if decoded_len is None:
                    return None
                length, pos = decoded_len
                if length < 0 or pos + length > end:
                    return None
                if length >= 6:
                    submessages.append(data[pos : pos + length])
                pos += length
            elif wire_type == 5:
                if pos + 4 > end:
                    return None
                pos += 4
            else:
                return None

        if (
            core_count is not None
            and mem_bw is not None
            and l2_bytes is not None
            and _MIN_SM_COUNT <= core_count <= _MAX_SM_COUNT
            and _MIN_MEMORY_BANDWIDTH_BPS <= mem_bw <= _MAX_MEMORY_BANDWIDTH_BPS
            and _MIN_L2_CACHE_BYTES <= l2_bytes <= _MAX_L2_CACHE_BYTES
        ):
            return GpuHardwareSpecs(l2_cache_bytes=l2_bytes, sm_count=core_count)

        for sub in submessages:
            found = _walk(sub, depth + 1)
            if found is not None:
                return found
        return None

    return _walk(payload, 0)


def _query_topology_specs(platform: str) -> GpuHardwareSpecs | None:
    """Fallback GPU geometry query via XLA's serialized attached DeviceTopology."""
    try:
        from jax.experimental import topologies

        payload = topologies.get_attached_topology(platform=platform).serialize()
    except (ImportError, RuntimeError, ValueError, NotImplementedError, AttributeError):
        return None
    if not isinstance(payload, (bytes, bytearray)):
        return None
    return _parse_gpu_topology_proto(bytes(payload))


@functools.lru_cache(maxsize=32)
def _query_gpu_specs_cached(
    platform: str,
    local_hardware_id: int | None,
    device_kind: str,
) -> GpuHardwareSpecs | None:
    del device_kind
    if local_hardware_id is not None:
        cuda_specs = _query_cuda_driver_specs(local_hardware_id)
        if cuda_specs is not None:
            return cuda_specs
    return _query_topology_specs(platform)


def query_active_gpu_hardware_specs() -> GpuHardwareSpecs | None:
    """Return static ``(l2_cache_bytes, sm_count)`` for the active GPU, or ``None``.

    Resolves the active device dynamically on every call so ``jax.default_device(cpu)``
    scopes bypass CUDA/topology queries cleanly, while caching per-device hardware lookups.
    """
    device = get_active_device()
    if device is None or device.platform != "gpu":
        return None
    raw_ordinal = device.local_hardware_id
    ordinal = (
        raw_ordinal
        if isinstance(raw_ordinal, int) and not isinstance(raw_ordinal, bool) and raw_ordinal >= 0
        else None
    )
    return _query_gpu_specs_cached(device.platform, ordinal, str(device.device_kind))
