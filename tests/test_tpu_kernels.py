"""Every TPU kernel vs its plain JAX reference.

    pytest tests/test_tpu_kernels.py -q

On a TPU the kernels run for real. Anywhere else they run in Pallas interpret mode on
the CPU, which checks correctness but says nothing about speed.
"""

import importlib.util

import numpy as np
import pytest

jax = pytest.importorskip("jax", reason="TPU kernels need JAX (requirements-tpu.txt)")
pytest.importorskip("jax.pallas", reason="needs a newer JAX (requirements-tpu.txt)")

if importlib.util.find_spec("libtpu") is None:
    jax.config.update("jax_platforms", "cpu")  # leave any GPU to the PyTorch tests

import jax.numpy as jnp  # noqa: E402
from jax.pallas import tpu as pltpu  # noqa: E402

from kernels import tpu  # noqa: E402
from kernels.tpu import reference as ref  # noqa: E402

TOKENS = [1, 7, 128]  # 7 is not a multiple of 8
HIDDEN = [2056, 4096]  # 2056 is not a multiple of 128
shapes = pytest.mark.parametrize("shape", [(t, h) for t in TOKENS for h in HIDDEN], ids=str)


def run_or_skip(fn, *args):
    interpret = None if jax.default_backend() == "tpu" else pltpu.InterpretParams()
    try:
        return fn(*args, interpret=interpret)
    except NotImplementedError as e:
        if "not implemented yet" in str(e):
            pytest.skip(str(e))
        raise


def make(shape, seed, scale=1.0):
    return (jax.random.normal(jax.random.key(seed), shape) * scale).astype(jnp.bfloat16)


def assert_equal(out, expected):
    assert out.dtype == expected.dtype
    np.testing.assert_array_equal(np.asarray(out, np.float32), np.asarray(expected, np.float32))


def assert_fp8_close(out, expected, max_code_diff=1):
    """FP8 values may differ by at most one representable step (rounding at a tie)."""
    assert out.dtype == expected.dtype == jnp.uint8
    diff = np.abs(np.asarray(out, np.int32) - np.asarray(expected, np.int32))
    assert diff.max() <= max_code_diff, f"max FP8 code difference {diff.max()}"


def assert_norm_close(out, expected, atol):
    assert out.dtype == expected.dtype
    np.testing.assert_allclose(np.asarray(out, np.float32), np.asarray(expected, np.float32), rtol=2e-2, atol=atol)


@shapes
def test_residual_add(shape):
    x, r = make(shape, 0), make(shape, 1)
    assert_equal(run_or_skip(tpu.residual_add, x, r), ref.residual_add(x, r))


@shapes
def test_rmsnorm(shape):
    x, w = make(shape, 0), make(shape[1:], 1)
    assert_norm_close(run_or_skip(tpu.rmsnorm, x, w, 1e-6), ref.rmsnorm(x, w, 1e-6), atol=2e-2)


def test_rmsnorm_tiny_values():
    """Mean square (about 1e-8) is far below eps (1e-6), so eps must be inside the square root."""
    x, w = make((128, 4096), 0, 1e-4), make((4096,), 1)
    assert_norm_close(run_or_skip(tpu.rmsnorm, x, w, 1e-6), ref.rmsnorm(x, w, 1e-6), atol=0)


@shapes
def test_fp8_quant(shape):
    x, scale = make(shape, 0, 50.0), jnp.array([0.25], jnp.float32)
    assert_fp8_close(run_or_skip(tpu.fp8_quant, x, scale), ref.fp8_quant(x, scale))


@pytest.mark.parametrize("tokens", [1, 37])
def test_kv_cache_write(tokens):
    heads, head_size, page_size = 8, 128, 16
    num_pages = (tokens + page_size - 1) // page_size + 4
    key, value = make((tokens, heads, head_size), 0), make((tokens, heads, head_size), 1)
    slots = jax.random.permutation(jax.random.key(2), num_pages * page_size)[:tokens].astype(jnp.int32)
    slots = slots.at[1::5].set(-1)  # some padding tokens
    cache = make((num_pages, page_size, heads, head_size), 3)
    out = run_or_skip(tpu.kv_cache_write, key, value, cache, cache, slots)
    for got, expected in zip(out, ref.kv_cache_write(key, value, cache, cache, slots)):
        assert_equal(got, expected)


@shapes
def test_fused_add_rmsnorm_quant(shape):
    x, r, w = make(shape, 0), make(shape, 1), make(shape[1:], 2)
    scale = jnp.array([0.02], jnp.float32)
    out, new_r = run_or_skip(tpu.fused_add_rmsnorm_quant, x, r, w, scale, 1e-6)
    expected, r_ref = ref.fused_add_rmsnorm_quant(x, r, w, scale, 1e-6)
    assert_equal(new_r, r_ref)
    assert_fp8_close(out, expected)
