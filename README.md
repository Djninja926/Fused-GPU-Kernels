# Fused GPU Kernels

Hand-written kernels for LLM inference on three kinds of hardware: CUDA for NVIDIA GPUs, HIP for AMD GPUs, and JAX Pallas for Google TPUs. The goal is to fuse several small steps into one kernel, measure the result against each chip's memory bandwidth limit and learn about the process of writing and optimizing GPU/TPU kernels especially considering hardware constraints.

**Status:** in progress (winter 2026-27). Results will appear here as each kernel is optimized.

| Stage | Hardware | Written in | Folder | Status |
| --- | --- | --- | --- | --- |
| 1 | NVIDIA GPUs | CUDA C++ | `kernels/cuda` | In progress |
| 2 | AMD MI300X | HIP, ported from the CUDA code | `kernels/rocm` | Planned |
| 3 | Google TPUs | JAX Pallas, redesigned for TPU | `kernels/tpu` | Planned |

## Kernels

| Kernel | What it does |
| --- | --- |
| `residual_add` | `out = x + residual` |
| `rmsnorm` | Root-mean-square normalization per token, with a learned weight |
| `fp8_quant` | BF16 to FP8 (E4M3) with a per-tensor scale |
| `kv_cache_write` | Writes each token's K and V into a paged KV cache through a slot mapping |
| `fused_add_rmsnorm_quant` | Residual add + RMSNorm + FP8 quantize in one kernel |

All five are memory-bound, so each is scored by achieved bandwidth as a percentage of the chip's peak.

## Google TPU version (planned)

CUDA code can be converted to HIP, but not to TPU code. A TPU has no GPU-style threads: one or two cores per chip copy tiles of data into fast on-chip memory and compute on them with wide vector units. So the TPU kernels are a redesign of the same math, written in [Pallas](https://docs.jax.dev/en/latest/pallas/index.html), JAX's language for custom kernels.

The plan covers `residual_add`, `rmsnorm`, `fp8_quant` and the fused kernel, with `kv_cache_write` as a stretch goal. The baseline is plain JAX compiled with `jax.jit`, which already fuses simple operations by itself.

## Build and test (Linux, NVIDIA or AMD GPU)

```bash
pip install -r requirements-dev.txt
export TORCH_CUDA_ARCH_LIST="9.0"        # H100; use 8.9 for RTX 4090
# export PYTORCH_ROCM_ARCH="gfx942"      # MI300X
pip install -e . --no-build-isolation
pytest tests -q
python bench/bench.py --kernel all --label baseline

# Optional: compare with vLLM's production kernels
pip install --no-deps vllm==0.36.0
python bench/bench.py --kernel all --label vllm --vllm
```

## Results

Coming soon: bandwidth vs token count for each optimization step on NVIDIA and AMD, then the TPU kernels against `jax.jit`.

## License

MIT
