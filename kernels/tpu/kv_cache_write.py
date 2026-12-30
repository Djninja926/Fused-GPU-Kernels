"""Paged KV cache write for TPU (stretch goal).

Contract
  For each token t with slot = slot_mapping[t]:
    if slot < 0: skip (padding token)
    page   = slot / page_size
    offset = slot % page_size
    key_cache[page][offset][h][d]   = key[t][h][d]
    value_cache[page][offset][h][d] = value[t][h][d]
  key, value:             BF16 [num_tokens, num_kv_heads, head_size]
  key_cache, value_cache: BF16 [num_pages, page_size, num_kv_heads, head_size]
  slot_mapping:           INT32 [num_tokens]
  Returns the new (key_cache, value_cache). JAX arrays cannot be changed in place.

Your kernel goes here (you write it): the pl.kernel function, the pipeline body,
the grid, the BlockSpecs and the buffering.
"""

import jax.numpy as jnp
from jax import pallas as pl  # noqa: F401
from jax.pallas import tpu as pltpu  # noqa: F401


def kv_cache_write(key, value, key_cache, value_cache, slot_mapping, *, interpret=None):
    assert key.dtype == key_cache.dtype == jnp.bfloat16, "key and key_cache must be BF16"
    assert key.shape == value.shape and key_cache.shape == value_cache.shape
    assert key_cache.shape[2:] == key.shape[1:] and slot_mapping.shape == key.shape[:1]
    # Pass `interpret` on to @pl.kernel. The tests use it to run on a CPU.
    raise NotImplementedError("kv_cache_write: not implemented yet")
