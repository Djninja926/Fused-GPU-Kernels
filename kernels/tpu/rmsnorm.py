"""RMSNorm for TPU.

Contract (per row t, hidden size H)
  rms       = sqrt( (1/H) * sum_j x[t][j]^2 + eps )
  out[t][j] = (x[t][j] / rms) * weight[j]
  x, out: BF16 [num_tokens, H]
  weight: BF16 [H]
  Accumulate the sum of squares in FP32.

Your kernel goes here (you write it): the pl.kernel function, the pipeline body,
the grid, the BlockSpecs and the buffering.
"""

import jax.numpy as jnp
from jax import pallas as pl  # noqa: F401
from jax.pallas import tpu as pltpu  # noqa: F401


def rmsnorm(x, weight, eps=1e-6, *, interpret=None):
    assert x.dtype == weight.dtype == jnp.bfloat16, "x and weight must be BF16"
    assert x.ndim == 2 and weight.shape == (x.shape[1],), "x must be [num_tokens, hidden], weight [hidden]"
    # Pass `interpret` on to @pl.kernel. The tests use it to run on a CPU.
    raise NotImplementedError("rmsnorm: not implemented yet")
