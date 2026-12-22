import os

import jax.numpy as jnp

# Search state and loop carries use KEY_DTYPE; cast Puzzle float32 costs at those boundaries.
# float16 keeps search fast and compact, at a known range limit: from g = 2048 a unit step is
# below one ULP, so g stops growing, cheaper rediscoveries go unnoticed, and optimality no
# longer holds. Costs that round past 65504 become +inf.
KEY_DTYPE = jnp.float16
# Action ids run from 0 to action_size - 1, and the largest value is reserved as ACTION_PAD.
ACTION_DTYPE = jnp.uint16
ACTION_PAD = jnp.array(jnp.iinfo(ACTION_DTYPE).max, dtype=ACTION_DTYPE)
HASH_SIZE_MULTIPLIER = int(os.environ.get("JAXTAR_HASH_SIZE_MULTIPLIER", "1"))
CUCKOO_TABLE_N = int(os.environ.get("JAXTAR_HASH_BUCKET_SIZE", "16"))
DEDUPE_MODE = os.environ.get(
    "JAXTAR_DEDUPE_MODE", os.environ.get("XTRUCTURE_HASHTABLE_DEDUPE_MODE", "approx")
)
os.environ["XTRUCTURE_HASHTABLE_DEDUPE_MODE"] = DEDUPE_MODE
# Minimum compiled batch size for `variable_batch_switcher_builder` so distance
# functions that may run neural networks keep accelerator efficiency; smaller
# active batches are padded up to this size inside the switcher. Kept independent
# of the 1,024 GPU container workload validation floor.
MIN_EVAL_BATCH_SIZE = 128

# Parent-pointer trace arena (id_stars). TRACE_INVALID marks a chain root and doubles as
# an out-of-bounds scatter target, so `mode="drop"` discards writes past the arena.
TRACE_INDEX_DTYPE = jnp.uint32
TRACE_INVALID_INT = int(jnp.iinfo(TRACE_INDEX_DTYPE).max)
TRACE_INVALID = jnp.array(TRACE_INVALID_INT, dtype=TRACE_INDEX_DTYPE)


def validate_action_size(action_size: int) -> None:
    """Reject puzzles whose action ids would wrap or collide with ``ACTION_PAD``."""
    limit = int(jnp.iinfo(ACTION_DTYPE).max)
    if action_size > limit:
        raise ValueError(
            f"action_size={action_size} exceeds the {limit} actions that "
            f"{jnp.dtype(ACTION_DTYPE).name} action ids support."
        )
