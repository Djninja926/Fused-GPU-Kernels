"""Fused residual add + RMSNorm + FP8 quantize for TPU.

Contract
  new_residual[t][j] = x[t][j] + residual[t][j]          (rounded to BF16)
  rms                = sqrt( (1/H) * sum_j new_residual[t][j]^2 + eps )
  out[t][j]          = fp8( clamp( new_residual[t][j] / rms * weight[j] / scale, -448, 448 ) )
  x, residual: BF16 [num_tokens, H]
  weight:      BF16 [H]
  scale:       FP32 [1]
  Returns (out, new_residual). out is uint8 with the raw FP8 E4M3 bits, as in fp8_quant.py.

Your kernel goes here (you write it): the pl.kernel function, the pipeline body,
the grid, the BlockSpecs and the buffering.
"""

import jax.numpy as jnp
from jax import pallas as pl  # noqa: F401
from jax.pallas import tpu as pltpu  # noqa: F401


def fused_add_rmsnorm_quant(x, residual, weight, scale, eps=1e-6, *, interpret=None):
    assert x.dtype == residual.dtype == weight.dtype == jnp.bfloat16, "inputs must be BF16"
    assert x.ndim == 2 and x.shape == residual.shape and weight.shape == (x.shape[1],)
    assert scale.dtype == jnp.float32 and scale.size == 1, "scale must be one FP32 number"
    # Pass `interpret` on to @pl.kernel. The tests use it to run on a CPU.
    raise NotImplementedError("fused_add_rmsnorm_quant: not implemented yet")
