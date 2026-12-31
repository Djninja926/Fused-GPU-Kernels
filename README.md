# Fused GPU Kernels

Hand-written kernels for LLM inference: CUDA for NVIDIA GPUs, HIP for AMD GPUs, and next, JAX Pallas for Google TPUs. The goal is to fuse several small steps into one kernel, measure the result against each chip's memory bandwidth limit and learn about the process of writing and optimizing GPU/TPU kernels, especially considering hardware constraints.

The CUDA and HIP kernels are done. I measured them on an H100 and an MI300X, against PyTorch and vLLM's production kernels. The TPU versions haven't been started.

| Kernel | What it does |
| --- | --- |
| `residual_add` | `out = x + residual` |
| `rmsnorm` | Root-mean-square normalization per token, with a learned weight |
| `fp8_quant` | BF16 to FP8 (E4M3) with a per-tensor scale |
| `kv_cache_write` | Writes each token's K and V into a paged KV cache through a slot mapping |
| `fused_add_rmsnorm_quant` | Residual add + RMSNorm + FP8 quantize in one kernel |

All five are limited by memory speed, so I score them by the share of the chip's peak bandwidth they reach.

## Results

Times are in microseconds with 8192 numbers per token. The GPU cache is cleared before every run, and each time is the median of three benchmark runs of 100 iterations.

### NVIDIA H100 SXM

| Tokens | Fused | Three separate kernels | PyTorch eager | `torch.compile` | vLLM 0.36.0 |
| --- | --- | --- | --- | --- | --- |
| 1 | 6.8 | 13.7 | 41.5 | 6.0 | 7.1 |
| 128 | 9.1 | 16.7 | 62.1 | 8.1 | 9.3 |
| 2048 | 47.9 | 86.4 | 525.0 | 45.9 | 52.6 |
| 16384 | 315.0 | 618.3 | 3768.7 | 321.9 | 326.8 |

![Share of peak memory bandwidth on the H100, by token count](results/NVIDIA_H100_80GB_HBM3/fused.png)

At 16384 tokens the fused kernel is 1.96x faster than running my three kernels separately and 11.9x faster than PyTorch eager. It's never slower than vLLM's version, and up to 1.09x faster. `torch.compile` beats it up to 2048 tokens (4 to 18% less time), and from 4096 up they're within about 3%.

Fusing cuts memory traffic by 1.81x. I measured that with Nsight Compute on an L4, because the H100 host blocked profiling.

### AMD MI300X

| Tokens | Fused | Three separate kernels | PyTorch eager | `torch.compile` | vLLM 0.36.0 |
| --- | --- | --- | --- | --- | --- |
| 1 | 8.9 | 13.6 | 42.5 | 8.7 | 9.0 |
| 128 | 10.1 | 16.5 | 74.1 | 10.8 | 10.7 |
| 2048 | 46.8 | 64.5 | 339.1 | 61.8 | 56.4 |
| 16384 | 282.1 | 519.5 | 2667.7 | 356.3 | 335.0 |

![Share of peak memory bandwidth on the MI300X, by token count](results/AMD_Instinct_MI300X_VF/fused.png)

Here the fused kernel is 1.84x faster than the separate kernels at 16384 tokens and 9.4x faster than PyTorch eager. It's never slower than vLLM's, and up to 1.27x faster (at 4096 tokens). Against `torch.compile` it's between 6% slower and 11% faster up to 512 tokens, then 1.16x to 1.39x faster from 2048 up.

### Best share of peak bandwidth

| Kernel | H100 (3350 GB/s) | MI300X (5300 GB/s) |
| --- | --- | --- |
| `residual_add` | 90.6% | 79.5% |
| `rmsnorm` | 82.0% | 57.7% |
| `fp8_quant` | 87.0% | 70.0% |
| `kv_cache_write` | 76.9% | 66.1% |
| `fused_add_rmsnorm_quant` | 89.0% | 63.4% |

`rmsnorm` is the weak one. On the H100 `torch.compile` beats it at every size, by a little with 4096 numbers per token (94.1 against 97.7 at 16384 tokens) and by a lot with 8192 (180.7 against 229.1). I don't know why yet. On the MI300X they're about even from 2048 tokens up, but mine is up to 14% slower on small inputs with 8192 numbers per token.

`kv_cache_write` is 2.73x faster than vLLM 0.36.0's on the H100 at 16384 tokens, and 1.34x to 1.40x faster on the MI300X from 2048 up. vLLM has since rewritten that kernel on its development branch, so newer versions may close the gap.

## Porting from CUDA to HIP

The structure of every kernel carried over, including moving 8 numbers per load and summing with shuffles. These parts had to change:

- AMD runs threads in groups of 64 instead of 32, so the shuffle sum needs one more step and a 64-bit mask.
- The MI300X has its own FP8 format (E4M3 FNUZ), which tops out at 240 instead of 448.
- 512 threads per block worked best for `rmsnorm` and the fused kernel on large inputs. The CUDA versions use 256, and up to 1024 for the fused one.
- Nontemporal loads, which tell the cache the data won't be needed again soon, were the biggest win. PyTorch's add was beating mine, and I found them by reading its source. They made `residual_add` up to 1.67x faster, `kv_cache_write` 1.42x and `fp8_quant` 1.40x. I haven't profiled why they help.

[docs/LEARNING.md](docs/LEARNING.md) covers every version, including the ones that got slower. The raw data is in [results/](results/).

## Build and test

Needs Linux with an NVIDIA or AMD GPU, and a matching PyTorch build.

```bash
pip install -r requirements-dev.txt
export TORCH_CUDA_ARCH_LIST="8.9"        # L4 or RTX 4090; use 9.0 for H100
# export PYTORCH_ROCM_ARCH="gfx942"      # MI300X
pip install -e . --no-build-isolation
pytest tests -q
python bench/bench.py --kernel all --label baseline

# Optional: compare with vLLM's kernels
pip install --no-deps vllm==0.36.0
python bench/bench.py --kernel all --label vllm --vllm
```

## Next: TPU

A TPU has no GPU-style threads. One or two cores per chip copy tiles of data into on-chip memory and compute on them with wide vector units, so these will be redesigns in [Pallas](https://docs.jax.dev/en/latest/pallas/index.html), JAX's language for custom kernels. The plan is `residual_add`, `rmsnorm`, `fp8_quant` and the fused kernel, then `kv_cache_write` if there's time. The baseline is plain JAX under `jax.jit`, which already fuses simple operations.

## License

MIT
