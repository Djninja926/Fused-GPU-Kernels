"""Every kernel vs its PyTorch reference.

Run on a GPU machine:  pytest tests -q
Kernels that still say "not implemented yet" are reported as skipped.
"""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU (CUDA or ROCm)", allow_module_level=True)

import cuda_hip_kernels as chk
from cuda_hip_kernels import reference as ref
from cuda_hip_kernels import vllm_baseline

DEVICE = "cuda"  # also correct on ROCm builds of PyTorch
TOKENS = [1, 7, 128, 1000]
HIDDEN = [2056, 4096, 4104, 5120, 8192]  # 2056 = 8 * 257 and 4104 = 8 * 513 catch tail handling bugs


def run_or_skip(fn, *args):
    try:
        return fn(*args)
    except RuntimeError as e:
        if "not implemented yet" in str(e):
            pytest.skip(str(e).splitlines()[0])
        raise


def fp8_steps(t: torch.Tensor) -> torch.Tensor:
    """Number of representable steps from zero, negative below zero.

    The highest bit of an FP8 code is the sign, so codes 0 (zero) and 129 (the first negative
    number) are neighbours even though the raw codes are 129 apart.
    """
    codes = t.view(torch.uint8).int()
    steps = codes & 0x7F
    return torch.where(codes >= 0x80, -steps, steps)


def assert_fp8_close(out: torch.Tensor, expected: torch.Tensor, max_steps: int = 1):
    """FP8 values may differ by at most one representable step (rounding at a tie)."""
    assert out.dtype == expected.dtype
    assert torch.equal(out.float().isnan(), expected.float().isnan()), "NaN in different places"
    diff = (fp8_steps(out) - fp8_steps(expected)).abs().max().item()
    assert diff <= max_steps, f"FP8 values differ by up to {diff} steps"


def make(shape, dtype=torch.bfloat16):
    return torch.randn(shape, device=DEVICE, dtype=dtype)


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("hidden", HIDDEN)
def test_residual_add(tokens, hidden):
    x, r = make((tokens, hidden)), make((tokens, hidden))
    out = run_or_skip(chk.residual_add, x, r)
    torch.testing.assert_close(out, ref.residual_add(x, r), atol=0, rtol=0)


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("hidden", HIDDEN)
def test_rmsnorm(tokens, hidden):
    x, w = make((tokens, hidden)), make((hidden,))
    out = run_or_skip(chk.rmsnorm, x, w, 1e-6)
    torch.testing.assert_close(out, ref.rmsnorm(x, w, 1e-6), atol=2e-2, rtol=2e-2)


def test_rmsnorm_tiny_values():
    """Mean square (about 1e-8) is far below eps (1e-6), so eps must be inside the square root."""
    x, w = make((128, 4096)) * 1e-4, make((4096,))
    out = run_or_skip(chk.rmsnorm, x, w, 1e-6)
    torch.testing.assert_close(out, ref.rmsnorm(x, w, 1e-6), atol=0, rtol=2e-2)


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("hidden", HIDDEN)
def test_fp8_quant(tokens, hidden):
    x = make((tokens, hidden)) * 50
    scale = torch.tensor([0.25], device=DEVICE, dtype=torch.float32)
    out = run_or_skip(chk.fp8_quant, x, scale)
    assert_fp8_close(out, ref.fp8_quant(x, scale, chk.fp8_dtype()))


@pytest.mark.parametrize("tokens", [1, 37, 512])
def test_kv_cache_write(tokens):
    heads, head_size, page_size = 8, 128, 16
    num_pages = (tokens + page_size - 1) // page_size + 4
    key, value = make((tokens, heads, head_size)), make((tokens, heads, head_size))
    slots = torch.randperm(num_pages * page_size, device=DEVICE)[:tokens]
    slots[::5] = -1  # some padding tokens
    kc = torch.zeros((num_pages, page_size, heads, head_size), device=DEVICE, dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)
    kc_ref, vc_ref = kc.clone(), vc.clone()

    run_or_skip(chk.kv_cache_write, key, value, kc, vc, slots)
    ref.kv_cache_write(key, value, kc_ref, vc_ref, slots)
    assert torch.equal(kc, kc_ref)
    assert torch.equal(vc, vc_ref)


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("hidden", HIDDEN)
def test_fused_add_rmsnorm_quant(tokens, hidden):
    x, r, w = make((tokens, hidden)), make((tokens, hidden)), make((hidden,))
    scale = torch.tensor([0.02], device=DEVICE, dtype=torch.float32)
    r_ref = r.clone()

    out = run_or_skip(chk.fused_add_rmsnorm_quant, x, r, w, scale, 1e-6)
    expected = ref.fused_add_rmsnorm_quant(x, r_ref, w, scale, 1e-6, chk.fp8_dtype())
    torch.testing.assert_close(r, r_ref, atol=0, rtol=0)  # residual updated in place
    assert_fp8_close(out, expected)


# vLLM's kernels must give the same results as mine, or the benchmark comparison would not be fair.


@pytest.fixture(scope="module")
def vllm_kernels():
    try:
        vllm_baseline.load()
    except ImportError as e:
        pytest.skip(str(e))
    return vllm_baseline


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("hidden", HIDDEN)
def test_vllm_fused_matches_mine(vllm_kernels, tokens, hidden):
    x, r, w = make((tokens, hidden)), make((tokens, hidden)), make((hidden,))
    scale = torch.tensor([0.02], device=DEVICE, dtype=torch.float32)
    r_vllm = r.clone()

    out = run_or_skip(chk.fused_add_rmsnorm_quant, x, r, w, scale, 1e-6)
    out_vllm = vllm_kernels.fused_add_rmsnorm_quant(x, r_vllm, w, scale, 1e-6, chk.fp8_dtype())
    assert torch.equal(r, r_vllm)
    assert_fp8_close(out, out_vllm)


@pytest.mark.parametrize("tokens", [1, 37, 512])
def test_vllm_kv_cache_write_matches_mine(vllm_kernels, tokens):
    heads, head_size, page_size = 8, 128, 16
    num_pages = (tokens + page_size - 1) // page_size + 4
    key, value = make((tokens, heads, head_size)), make((tokens, heads, head_size))
    slots = torch.randperm(num_pages * page_size, device=DEVICE)[:tokens]
    slots[::5] = -1  # some padding tokens
    kc = torch.zeros((num_pages, page_size, heads, head_size), device=DEVICE, dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)
    kc_vllm, vc_vllm = kc.clone(), vc.clone()

    run_or_skip(chk.kv_cache_write, key, value, kc, vc, slots)
    unused_scale = torch.ones(1, device=DEVICE, dtype=torch.float32)
    vllm_kernels.kv_cache_write(key, value, kc_vllm, vc_vllm, slots, unused_scale)
    assert torch.equal(kc, kc_vllm)
    assert torch.equal(vc, vc_vllm)
