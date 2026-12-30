# Fused GPU Kernels

Hand-written kernels for LLM inference on three kinds of hardware: CUDA for NVIDIA GPUs, HIP for AMD GPUs, and JAX Pallas for Google TPUs. The goal is to fuse several small steps into one kernel, measure the result against each chip's memory bandwidth limit and learn about the process of writing and optimizing GPU/TPU kernels especially considering hardware constraints.

**Status:** in progress (winter 2026-27). The NVIDIA kernels are done and measured (see [Results](#results-nvidia-l4)). The AMD versions are next.

| Stage | Hardware | Written in | Folder | Status |
| --- | --- | --- | --- | --- |
| 1 | NVIDIA GPUs | CUDA C++ | `kernels/cuda` | Done, measured on an L4 |
| 2 | AMD MI300X | HIP, ported from the CUDA code | `kernels/rocm` | In progress |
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
export TORCH_CUDA_ARCH_LIST="8.9"        # L4 or RTX 4090; use 9.0 for H100
# export PYTORCH_ROCM_ARCH="gfx942"      # MI300X
pip install -e . --no-build-isolation
pytest tests -q
python bench/bench.py --kernel all --label baseline

# Optional: compare with vLLM's production kernels
pip install --no-deps vllm==0.36.0
python bench/bench.py --kernel all --label vllm --vllm
```

## Results: NVIDIA L4

Measured on a Google Colab L4 (300 GB/s peak memory bandwidth) with PyTorch 2.14.1 and CUDA 13.0. Times are GPU time, the median of 100 runs, with the GPU cache cleared before each run.

![Share of peak memory bandwidth by token count for the fused kernel, three separate kernels and PyTorch eager](results/NVIDIA_L4/fused.png)

**Fused kernel** (8192 numbers per token, time in microseconds, lower is better):

| Tokens | Fused | Three separate kernels | PyTorch eager | `torch.compile` | vLLM 0.36.0 |
| --- | --- | --- | --- | --- | --- |
| 1 | 8.2 | 13.3 | 34.8 | 7.2 | 8.2 |
| 128 | 37.9 | 50.2 | 128.0 | 36.9 | 41.0 |
| 2048 | 513.0 | 785.4 | 5175.3 | 514.0 | 517.1 |
| 16384 | 3945.5 | 7454.7 | 41589.8 | 4080.6 | 3993.6 |

- **Why fusing helps:** the fused kernel moves 1.81x less data to and from GPU memory than the three separate kernels (measured with Nsight Compute). At 16384 tokens it is 1.88x faster than they are and 10.5x faster than PyTorch eager.
- **Against `torch.compile`:** within about 5% from 512 tokens up. At 1 and 16 tokens, `torch.compile` is about 1 microsecond faster.
- **Against vLLM's production kernel:** within 2% from 2048 tokens up. The worst case is 512 tokens with 4096 numbers per token, where mine is 4 to 7% slower.

**What each version changed:**

| Version | Change | Result |
| --- | --- | --- |
| `residual_add` v1 | Read and write 8 numbers at a time | 1.15x faster at 128 tokens, no real change from 2048 up |
| `rmsnorm` v1 | Read and write 8 numbers at a time | 3.1x faster at 1 token, up to 7% faster from 2048 up |
| `rmsnorm` v2 | Sum within each warp using shuffles | No clear change |
| `fp8_quant` v1 | Read and write 8 numbers at a time | 1.19x faster at 128 tokens, about 6% slower at 16384 (cause not known yet) |
| `kv_cache_write` v1 | Copy 8 numbers at a time | 1.43x faster at 512 tokens, up to 2% faster from 8192 up |
| `fused_add_rmsnorm_quant` v0 | One kernel instead of three | Up to 1.86x faster than the three separate kernels |
| `fused_add_rmsnorm_quant` v1 | 1024 threads per block instead of 256 | 1.37x faster at 1 token, slower at 512 tokens with 4096 numbers per token |
| `fused_add_rmsnorm_quant` v2 | Block size chosen from the row length | Little change |

Speedups compare with the version before, at the best row length for each size. Every measurement is in [results.csv](results/NVIDIA_L4/results.csv), and [LEARNING.md](docs/LEARNING.md) explains each step.

Coming next: the same kernels on an AMD MI300X, then the TPU kernels against `jax.jit`.

## License

MIT
