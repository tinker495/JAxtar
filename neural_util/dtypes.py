import jax.numpy as jnp

DTYPE = jnp.bfloat16
# Use float32 for numerically sensitive heads / losses.
HEAD_DTYPE = jnp.float32
# Default parameter dtype (aligned to DTYPE for efficiency)
PARAM_DTYPE = jnp.float32
# Parameter dtype used for 2D+ body matmul/conv kernels when serving a checkpoint
# (to_inference / in-training search eval). Body matmuls already compute in DTYPE
# (bfloat16), so storing their 2D+ kernels in bf16 halves parameter HBM bandwidth while
# keeping batch_stats, 1D parameters (Dense/Conv biases, norm affine params, activation
# params), and HEAD_DTYPE subtrees in fp32 to match float32 master weights and prevent
# bf16 epilogue truncation before BatchNorm. Set to None to keep PARAM_DTYPE (f32).
INFERENCE_PARAM_DTYPE = jnp.bfloat16
