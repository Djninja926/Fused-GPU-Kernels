"""Residual add for TPU.

Contract
  out[t][j] = x[t][j] + residual[t][j]
  x, residual, out: BF16 [num_tokens, hidden]

Tile shapes: the last two block dimensions must be multiples of 8 and 128, or equal
the full array dimension. The tests include 7 tokens and hidden = 2056 (16 * 128 + 8).

Your kernel goes here (you write it): the pl.kernel function, the pipeline body,
the grid, the BlockSpecs and the buffering.
"""

import jax.numpy as jnp
from jax import pallas as pl  # noqa: F401
from jax.pallas import tpu as pltpu  # noqa: F401


def residual_add(x, residual, *, interpret=None):
    assert x.dtype == residual.dtype == jnp.bfloat16, "x and residual must be BF16"
    assert x.ndim == 2 and x.shape == residual.shape, "x and residual must be [num_tokens, hidden]"
    # Pass `interpret` on to @pl.kernel. The tests use it to run on a CPU.
    raise NotImplementedError("residual_add: not implemented yet")
