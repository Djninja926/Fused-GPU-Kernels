# Fused GPU Kernels

Hand-written kernels for LLM inference on three kinds of hardware: CUDA for NVIDIA GPUs, HIP for AMD GPUs, and JAX Pallas for Google TPUs. The goal is to fuse several small steps into one kernel, measure the result against each chip's memory bandwidth limit and learn about the process of writing and optimizing GPU/TPU kernels especially considering hardware constraints.

**Status:** in progress (winter 2026-27). The NVIDIA kernels are done and measured (see [Results](#results-nvidia-h100)). The AMD versions pass all tests on an MI300X and are being tuned.

| Stage | Hardware | Written in | Folder | Status |
| --- | --- | --- | --- | --- |
| 1 | NVIDIA GPUs | CUDA C++ | `kernels/cuda` | Done, measured on an H100 and an L4 |
| 2 | AMD MI300X | HIP, ported from the CUDA code | `kernels/rocm` | Tested on an MI300X, tuning in progress |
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

## Results: NVIDIA H100

Measured on a rented H100 SXM (3350 GB/s peak memory bandwidth) with PyTorch 2.14.1 and CUDA 13.0. Times are GPU time with the GPU cache cleared before each run: the median of three benchmark runs, each itself a median of 100.

![Share of peak memory bandwidth by token count for the fused kernel, three separate kernels and PyTorch eager](results/NVIDIA_H100_80GB_HBM3/fused.png)

**Fused kernel** (8192 numbers per token, time in microseconds, lower is better):

| Tokens | Fused | Three separate kernels | PyTorch eager | `torch.compile` | vLLM 0.36.0 |
| --- | --- | --- | --- | --- | --- |
| 1 | 6.8 | 13.7 | 41.5 | 6.0 | 7.1 |
| 128 | 9.1 | 16.7 | 62.1 | 8.1 | 9.3 |
| 2048 | 47.9 | 86.4 | 525.0 | 45.9 | 52.6 |
| 16384 | 315.0 | 618.3 | 3768.7 | 321.9 | 326.8 |

- **Why fusing helps:** at 16384 tokens the fused kernel is 1.96x faster than the three separate kernels and 11.9x faster than PyTorch eager. It moves 1.81x less data to and from GPU memory (measured with Nsight Compute on an L4, because the H100 host blocked profiling).
- **Against `torch.compile`:** `torch.compile` is faster up to 2048 tokens (it takes 4 to 18% less time), and the two are within about 3% from 4096 tokens up.
- **Against vLLM's production kernel:** never slower, and up to 1.09x faster (at 2048 tokens).

**Best share of peak bandwidth:** `residual_add` 90.6%, `fused_add_rmsnorm_quant` 89.0%, `fp8_quant` 87.0%, `rmsnorm` 82.0%, `kv_cache_write` 76.9%.

**KV cache write:** 2.73x faster than vLLM 0.36.0's kernel at 16384 tokens (52.1 against 142.4 microseconds), and about the same up to 128 tokens. On the L4 the two are tied from 2048 tokens up. The likely reasons are vLLM's larger thread blocks and 64-bit division, but I have not tested that. vLLM's development branch has since rewritten this kernel, so newer versions may close the gap.

**Weak spot:** `torch.compile` beats my `rmsnorm` at every size. The gap at 16384 tokens is small with 4096 numbers per token (94.1 against 97.7 microseconds) but large with 8192 (180.7 against 229.1). The cause is not known yet.

## Results: NVIDIA L4

Measured on a Google Colab L4 (300 GB/s peak), the GPU used for development. Same settings, one benchmark run.

| Tokens | Fused | Three separate kernels | PyTorch eager | `torch.compile` | vLLM 0.36.0 |
| --- | --- | --- | --- | --- | --- |
| 1 | 8.2 | 13.3 | 34.8 | 7.2 | 8.2 |
| 128 | 37.9 | 50.2 | 128.0 | 36.9 | 41.0 |
| 2048 | 513.0 | 785.4 | 5175.3 | 514.0 | 517.1 |
| 16384 | 3945.5 | 7454.7 | 41589.8 | 4080.6 | 3993.6 |

The fused kernel is within 2% of vLLM's from 2048 tokens up. The worst case is 512 tokens with 4096 numbers per token, where mine is 4 to 7% slower. See the [chart](results/NVIDIA_L4/fused.png).

## What each version changed

| Version | Change | On the L4 | On the H100 |
| --- | --- | --- | --- |
| `residual_add` v1 | Read and write 8 numbers at a time | 1.15x faster at 128 tokens, no real change from 2048 up | 1.58x faster at 16384 tokens |
| `rmsnorm` v1 | Read and write 8 numbers at a time | 3.1x faster at 1 token, up to 7% faster from 2048 up | 3.2x faster at 1 token, 1.94x at 16384 |
| `rmsnorm` v2 | Sum within each warp using shuffles | No clear change | Up to 1.13x faster at 1 token, 1.05x at 16384 |
| `fp8_quant` v1 | Read and write 8 numbers at a time | 1.19x faster at 128 tokens, about 6% slower at 16384 (cause not known yet) | 2.77x faster at 16384 tokens |
| `kv_cache_write` v1 | Copy 8 numbers at a time | 1.43x faster at 512 tokens, up to 2% faster from 8192 up | 1.68x faster at 16384 tokens |
| `fused_add_rmsnorm_quant` v0 | One kernel instead of three | Up to 1.86x faster than the three separate kernels | 1.90x faster than the three separate kernels at 16384 tokens |
| `fused_add_rmsnorm_quant` v1 | 1024 threads per block instead of 256 | 1.37x faster at 1 token, slower at 512 tokens with 4096 numbers per token | 1.49x faster at 1 token, but up to 1.15x slower from 512 tokens up with 4096 numbers per token |
| `fused_add_rmsnorm_quant` v2 | Block size chosen from the row length | Little change | Up to 1.16x faster than v1 with 4096 numbers per token, no change with 8192 |

Speedups compare with the version before, at the best row length for each size. On the H100, older versions were timed once and the latest version three times. Every measurement is in [the H100 results](results/NVIDIA_H100_80GB_HBM3/results.csv) and [the L4 results](results/NVIDIA_L4/results.csv), and [LEARNING.md](docs/LEARNING.md) explains each step.

Coming next: results for the same kernels on an AMD MI300X, then the TPU kernels against `jax.jit`.

## License

MIT
