from __future__ import annotations

from typing import Any, Dict

import jax
import numpy as np

from helpers.metrics import (
    GPU_WORKLOAD_MIN_BATCH_SIZE,
    classify_workload_scope,
    is_gpu_workload_batch_size,
)
from JAxtar.annotate import MIN_EVAL_BATCH_SIZE
from JAxtar.stars.common import SearchResult


def as_int(x: Any) -> int:
    """Convert JAX / NumPy scalar-like values to int."""
    try:
        return int(np.asarray(x))
    except (TypeError, ValueError, OverflowError):
        return int(x)


def as_float(x: Any) -> float:
    """Convert JAX / NumPy scalar-like values to float."""
    try:
        return float(np.asarray(x))
    except (TypeError, ValueError, OverflowError):
        return float(x)


def extract_xtructure_signature(search_result: Any) -> Dict[str, Any]:
    """Extract xtr_* workload counters, container batch/capacity scales, and active averages."""
    if not isinstance(search_result, SearchResult):
        return {}
    if not bool(jax.device_get(search_result.xtr_enabled)):
        return {}

    raw_counts = jax.device_get(
        (
            search_result.xtr_steps,
            search_result.xtr_cand_total,
            search_result.xtr_cand_valid,
            search_result.xtr_cand_unique,
            search_result.xtr_accept,
            search_result.xtr_ht_inserted,
            search_result.xtr_ht_lookup,
            search_result.xtr_ht_found,
            search_result.xtr_pq_insert_calls,
            search_result.xtr_pq_insert_items,
            search_result.xtr_pq_delete_calls,
            search_result.xtr_pq_popped_items,
            search_result.xtr_pq_processed_items,
            search_result.xtr_pq_requeued_items,
            search_result.xtr_pq_heap_size_sum,
            search_result.xtr_pq_buffer_size_sum,
            search_result.xtr_pq_size_samples,
            search_result.hashtable.size,
        )
    )
    (
        steps,
        cand_total,
        cand_valid,
        cand_unique,
        accept,
        ht_inserted,
        ht_lookup,
        ht_found,
        pq_insert_calls,
        pq_insert_items,
        pq_delete_calls,
        pq_popped,
        pq_processed,
        pq_requeued,
        pq_heap_sum,
        pq_buffer_sum,
        pq_samples,
        ht_size_end,
    ) = (as_int(v) for v in raw_counts)

    configured_batch_size = int(search_result.batch_size)
    pq_batch_size = int(search_result.priority_queue.batch_size)
    pq_capacity = int(search_result.priority_queue.max_size)
    ht_insert_batch_size = int(search_result.ht_insert_batch_size)
    ht_capacity = int(search_result.hashtable.capacity)
    eval_batch_floor = min(configured_batch_size, MIN_EVAL_BATCH_SIZE)

    dup_ratio = 0.0 if cand_valid == 0 else (1.0 - (cand_unique / cand_valid))
    hit_ratio = 0.0 if ht_lookup == 0 else (ht_found / ht_lookup)
    accept_ratio = 0.0 if cand_valid == 0 else (accept / cand_valid)
    pop_calls_eff = 0.0 if steps == 0 else (pq_delete_calls / steps)
    processed_ratio = 0.0 if pq_popped == 0 else (pq_processed / pq_popped)
    requeue_ratio = 0.0 if pq_popped == 0 else (pq_requeued / pq_popped)
    heap_avg = 0.0 if pq_samples == 0 else (pq_heap_sum / pq_samples)
    buffer_avg = 0.0 if pq_samples == 0 else (pq_buffer_sum / pq_samples)
    pq_active_pop_avg = 0.0 if pq_delete_calls == 0 else (pq_popped / pq_delete_calls)
    pq_active_expand_avg = 0.0 if steps == 0 else (pq_processed / steps)
    pq_active_insert_avg = 0.0 if pq_insert_calls == 0 else (pq_insert_items / pq_insert_calls)
    ht_active_insert_items = cand_valid if cand_total > 0 else pq_processed
    ht_active_insert_avg = 0.0 if steps == 0 else (ht_active_insert_items / steps)
    ht_active_lookup_avg = 0.0 if pq_delete_calls == 0 else (ht_lookup / pq_delete_calls)
    occupancy = float(ht_size_end) / float(ht_capacity) if ht_capacity > 0 else 0.0

    return {
        "xtr_configured_batch_size": configured_batch_size,
        "xtr_pq_batch_size": pq_batch_size,
        "xtr_pq_capacity": pq_capacity,
        "xtr_ht_insert_batch_size": ht_insert_batch_size,
        "xtr_ht_capacity": ht_capacity,
        "xtr_ht_size_end": ht_size_end,
        "xtr_eval_batch_floor": eval_batch_floor,
        "xtr_gpu_workload_min_batch_size": GPU_WORKLOAD_MIN_BATCH_SIZE,
        "xtr_workload_scope": classify_workload_scope(configured_batch_size),
        "xtr_gpu_workload_eligible": is_gpu_workload_batch_size(configured_batch_size),
        "xtr_steps": steps,
        "xtr_cand_total": cand_total,
        "xtr_cand_valid": cand_valid,
        "xtr_cand_unique": cand_unique,
        "xtr_accept": accept,
        "xtr_ht_inserted": ht_inserted,
        "xtr_ht_lookup": ht_lookup,
        "xtr_ht_found": ht_found,
        "xtr_pq_insert_calls": pq_insert_calls,
        "xtr_pq_insert_items": pq_insert_items,
        "xtr_pq_delete_calls": pq_delete_calls,
        "xtr_pq_popped_items": pq_popped,
        "xtr_pq_processed_items": pq_processed,
        "xtr_pq_requeued_items": pq_requeued,
        "xtr_pq_heap_size_sum": pq_heap_sum,
        "xtr_pq_buffer_size_sum": pq_buffer_sum,
        "xtr_pq_size_samples": pq_samples,
        "xtr_dup_ratio_eff": as_float(dup_ratio),
        "xtr_hit_ratio_eff": as_float(hit_ratio),
        "xtr_accept_ratio": as_float(accept_ratio),
        "xtr_pop_calls_eff": as_float(pop_calls_eff),
        "xtr_processed_ratio_eff": as_float(processed_ratio),
        "xtr_requeue_ratio_eff": as_float(requeue_ratio),
        "xtr_pq_heap_size_avg": as_float(heap_avg),
        "xtr_pq_buffer_size_avg": as_float(buffer_avg),
        "xtr_pq_active_pop_avg": as_float(pq_active_pop_avg),
        "xtr_pq_active_expand_avg": as_float(pq_active_expand_avg),
        "xtr_pq_active_insert_avg": as_float(pq_active_insert_avg),
        "xtr_ht_active_insert_avg": as_float(ht_active_insert_avg),
        "xtr_ht_active_lookup_avg": as_float(ht_active_lookup_avg),
        "xtr_ht_occupancy_end": as_float(occupancy),
    }
