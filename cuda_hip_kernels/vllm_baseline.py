"""vLLM's production kernels, wrapped to look like mine (for tests and benchmarks).

    pip install --no-deps vllm==0.36.0

--no-deps keeps the installed PyTorch. Only vLLM's compiled kernel library is
loaded, never its Python code, so its many dependencies are not needed.

Counterparts (both update the residual or the caches in place, as mine do):
    fused_add_rmsnorm_quant  ->  fused_add_rms_norm_static_fp8_quant
    kv_cache_write           ->  reshape_and_cache_flash
vLLM's plain reshape_and_cache uses a different cache layout, so it is not comparable.
"""

import importlib.metadata
import importlib.util
from pathlib import Path

import torch

LIBRARY = "_C_stable_libtorch.abi3.so"


def load() -> str:
    """Loads vLLM's kernels and returns the vLLM version. Raises ImportError if vLLM is missing."""
    spec = importlib.util.find_spec("vllm")  # finds the folder without importing vLLM
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("vLLM is not installed. Run: pip install --no-deps vllm==0.36.0")
    path = Path(list(spec.submodule_search_locations)[0]) / LIBRARY
    if not path.exists():
        raise ImportError(f"{path} not found. This wrapper was written for vLLM 0.36.0")
    torch.ops.load_library(str(path))
    return importlib.metadata.version("vllm")


def fused_add_rmsnorm_quant(x, residual, weight, scale, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """Unlike my kernel, vLLM rounds the normalized value to BF16 before quantizing."""
    out = torch.empty(x.shape, dtype=out_dtype, device=x.device)
    torch.ops._C.fused_add_rms_norm_static_fp8_quant(out, x, residual, weight, scale, eps)
    return out


def kv_cache_write(key, value, key_cache, value_cache, slot_mapping, unused_scale) -> None:
    """The "auto" setting stores BF16 unchanged, so vLLM requires a scale (one FP32 number) but never uses it."""
    torch.ops._C_cache_ops.reshape_and_cache_flash(
        key, value, key_cache, value_cache, slot_mapping, "auto", unused_scale, unused_scale)
