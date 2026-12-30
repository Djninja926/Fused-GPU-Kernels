"""Plain JAX reference for every TPU kernel. Same math as cuda_hip_kernels/reference.py.

FP8 results are returned as uint8 holding the raw float8_e4m3fn bits.
"""

import jax
import jax.numpy as jnp

FP8_MAX = 448.0


def _to_fp8_bits(v):
    fp8 = jnp.clip(v, -FP8_MAX, FP8_MAX).astype(jnp.float8_e4m3fn)
    return jax.lax.bitcast_convert_type(fp8, jnp.uint8)


def _norm(x, weight, eps):
    xf = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return xf * inv_rms * weight.astype(jnp.float32)


def residual_add(x, residual):
    return (x.astype(jnp.float32) + residual.astype(jnp.float32)).astype(x.dtype)


def rmsnorm(x, weight, eps=1e-6):
    return _norm(x, weight, eps).astype(x.dtype)


def fp8_quant(x, scale):
    return _to_fp8_bits(x.astype(jnp.float32) / scale)


def kv_cache_write(key, value, key_cache, value_cache, slot_mapping):
    num_slots = key_cache.shape[0] * key_cache.shape[1]
    # JAX reads index -1 as "last", so send padding tokens out of range and drop them.
    slots = jnp.where(slot_mapping < 0, num_slots, slot_mapping)

    def write(cache, new):
        flat = cache.reshape(num_slots, *cache.shape[2:])
        return flat.at[slots].set(new, mode="drop").reshape(cache.shape)

    return write(key_cache, key), write(value_cache, value)


def fused_add_rmsnorm_quant(x, residual, weight, scale, eps=1e-6):
    new_residual = residual_add(x, residual)
    return _to_fp8_bits(_norm(new_residual, weight, eps) / scale), new_residual
