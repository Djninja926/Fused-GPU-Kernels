"""FP8 quantize for TPU.

Contract (static per-tensor scale)
  out[t][j] = fp8( clamp( x[t][j] / scale, -448, 448 ) )
  x:     BF16 [num_tokens, hidden]
  scale: FP32 [1]
  out:   uint8 [num_tokens, hidden], holding the raw FP8 E4M3 bits (float8_e4m3fn)
  Round to nearest.

FP8 is not in Pallas TPU's documented dtype list (checked 2026-12-27), so the output is
uint8 and the bits have to be built by hand. Recheck when the TPU phase starts.

Your kernel goes here (you write it): the pl.kernel function, the pipeline body,
the grid, the BlockSpecs and the buffering.
"""

import jax.numpy as jnp
from jax import pallas as pl  # noqa: F401
from jax.pallas import tpu as pltpu  # noqa: F401


def fp8_quant(x, scale, *, interpret=None):
    assert x.dtype == jnp.bfloat16 and x.ndim == 2, "x must be BF16 [num_tokens, hidden]"
    assert scale.dtype == jnp.float32 and scale.size == 1, "scale must be one FP32 number"
    # Pass `interpret` on to @pl.kernel. The tests use it to run on a CPU.
    raise NotImplementedError("fp8_quant: not implemented yet")
