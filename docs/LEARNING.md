# Optimization log

What I changed in each version, what it did to the numbers, and why I think it did. Times are in microseconds (us). "Hidden" is the number of values per token. Apart from the memory traffic counts, these are timings without a profile, so most explanations are guesses that fit the numbers.

## Summary

CUDA. Speedups compare with the version before, at the best row length for each size. On the H100, older versions were timed once and the latest version three times.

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

HIP. The first versions were ports of the tuned CUDA kernels. Speedups compare with the version before, from 2048 tokens up, and every version was timed three times.

| Version | Change | On the MI300X |
| --- | --- | --- |
| `residual_add` v1 | 16 numbers per thread, taken as two neighbouring groups | Failed: takes 1.33x to 1.49x as long |
| `residual_add` v2 | Groups one block apart, load everything before storing | 1.24x to 1.44x faster than v1, but still slower than v0 |
| `residual_add` v3 | Nontemporal loads | 1.31x to 1.67x faster |
| `rmsnorm` v1 | Multiply by 1/rms instead of dividing, 512 threads per block | 1.08x to 1.20x faster |
| `rmsnorm` v2 | Nontemporal load in the second pass | No real change |
| `fp8_quant` v1 | Multiply by 1/scale instead of dividing | At most 1.07x faster |
| `fp8_quant` v2 | Nontemporal load | 1.27x to 1.40x faster |
| `kv_cache_write` v1 | Nontemporal loads | 1.15x to 1.42x faster |
| `fused_add_rmsnorm_quant` v1 | No division in the inner loop, at most 512 threads per block | 1.12x to 1.18x faster |
| `fused_add_rmsnorm_quant` v2 | Nontemporal loads for data that is not read again | 1.07x to 1.16x faster |

# NVIDIA L4

The development GPU, on Google Colab (300 GB/s peak, PyTorch 2.14.1, CUDA 13.0). Its timer moves in steps of about 1 us, and most shapes were measured once.

## v0 baseline

One number per thread. 16384 tokens, hidden 8192 (1024 numbers per token for the KV cache).

| Kernel | Time (us) | % of 300 GB/s peak | PyTorch eager (us) |
| --- | --- | --- | --- |
| `residual_add` | 3463 | 77.5 | 3405 |
| `rmsnorm` | 2279 | 78.5 | 22753 |
| `fp8_quant` | 1645 | 81.6 | 15409 |
| `kv_cache_write` | 631 | 71.0 | 1394 |

- PyTorch eager runs RMSNorm and FP8 as several separate operations, so those gaps say little about kernel quality.
- `rmsnorm` with 1 token takes 31.7 us, against 6.1 for `residual_add`. Going from hidden 4096 to 8192 adds 12.3 us, so most of the time grows with the length of the loop.

## rmsnorm v1: 8 numbers at a time

Each thread moves a `uint4` (8 BF16 numbers, 16 bytes) per memory access. At hidden 8192 each loop runs 4 rounds instead of 32.

| Tokens | v0 (us) | v1 (us) | Speedup | % of peak, v0 to v1 |
| --- | --- | --- | --- | --- |
| 1 | 31.74 | 10.24 | 3.10x | 0.5 to 1.6 |
| 16 | 30.72 | 11.26 | 2.72x | 5.9 to 16.0 |
| 128 | 44.03 | 22.53 | 1.95x | 31.9 to 62.3 |
| 512 | 114.69 | 88.06 | 1.30x | 48.8 to 63.6 |
| 2048 | 317.44 | 294.91 | 1.07x | 70.5 to 75.9 |
| 16384 | 2279.42 | 2269.18 | no real change (0.4%) | 78.5 to 78.9 |

With few tokens a thread mostly waits for one load after another, so fewer rounds means less waiting. With many tokens bandwidth is already the limit and the same bytes still have to move. PyTorch's own times moved by up to 3% between the two runs at small sizes, and about 1% from 2048 tokens up.

## residual_add v1: 8 numbers at a time

The launch needs 8 times fewer blocks (4096 to 512 for 128 x 8192). Hidden 8192:

| Tokens | v0 (us) | v1 (us) | PyTorch, same run (us) |
| --- | --- | --- | --- |
| 1 | 6.14 | 6.14 | 6.14 |
| 16 | 8.19 | 9.22 | 9.22 |
| 128 | 38.91 | 34.82 | 34.82 |
| 512 | 121.86 | 119.81 | 119.71 |
| 2048 | 452.61 | 452.61 | 452.61 |
| 16384 | 3463.17 | 3478.53 | 3487.74 |

The only clear gain is at 128 tokens: 1.11x at hidden 8192 and 1.15x at 4096 (23.6 to 20.5 us). The 16-token change is one timer step. v1 is within 1% of PyTorch at every size. The gain is smaller than for `rmsnorm` because there was no chain of loads to shorten, and it probably comes from launching fewer blocks.

## fp8_quant v1: load 8 BF16, store 8 FP8

Each thread loads a `uint4` (16 bytes) and stores a `uint2` (8 bytes). The output type has to match the bytes it holds, because it also sets the distance between groups. Hidden 8192:

| Tokens | v0 (us) | v1 (us) | v0 time / v1 time | % of peak, v0 to v1 |
| --- | --- | --- | --- | --- |
| 1 | 5.12 | 5.12 | 1.00x | 1.6 to 1.6 |
| 128 | 25.60 | 21.50 | 1.19x | 41.0 to 48.8 |
| 512 | 71.68 | 65.54 | 1.09x | 58.5 to 64.0 |
| 2048 | 251.90 | 231.42 | 1.08x | 66.6 to 72.5 |
| 4096 | 466.94 | 445.44 | 1.04x | 71.9 to 75.3 |
| 8192 | 858.11 | 877.57 | 0.97x (slower) | 78.2 to 76.5 |
| 16384 | 1644.54 | 1738.75 | 0.94x (slower) | 81.6 to 77.2 |

Faster in the middle, slower at the top. I ran each version three more times in one session and the slowdown held: 856.1 against 877.6 us at 8192 tokens (2.5% more time) and 1635.3 against 1733.6 at 16384 (6.0%). I never found the cause, and it doesn't happen on the H100. I kept v1 because it's faster up to 4096 tokens.

## kv_cache_write v1: 8 numbers at a time

A token has 1024 numbers, so 128 groups. The loop runs 1 round instead of 4, and 128 of the 256 threads in each block have nothing to do.

| Tokens | v0 (us) | v1 (us) | Speedup | % of peak, v0 to v1 |
| --- | --- | --- | --- | --- |
| 1 | 8.19 | 5.12 | 1.60x | 0.3 to 0.5 |
| 16 | 9.22 | 7.17 | 1.28x | 4.7 to 6.1 |
| 128 | 13.31 | 9.22 | 1.44x | 26.3 to 38.0 |
| 512 | 33.79 | 23.55 | 1.43x | 41.4 to 59.4 |
| 2048 | 105.47 | 94.21 | 1.11x | 53.1 to 59.4 |
| 4096 | 187.39 | 175.10 | 1.07x | 59.7 to 63.9 |
| 16384 | 630.78 | 614.40 | 1.02x | 71.0 to 72.9 |

Same reason as `rmsnorm`. PyTorch's times moved by up to 7% between runs, and the slots are random each time.

## Threads per block for kv_cache_write and fp8_quant

| Kernel | Tokens | 64 | 128 | 256 | 512 |
| --- | --- | --- | --- | --- | --- |
| `kv_cache_write` | 128 | 10.24 | 8.19 | 9.22 | 9.22 |
| `kv_cache_write` | 2048 | 94.21 | 93.18 | 94.21 | 94.21 |
| `kv_cache_write` | 16384 | 621.57 | 618.50 | 619.52 | 612.35 |
| `fp8_quant` (hidden 8192) | 128 | 19.46 | 20.48 | 21.50 | 21.50 |
| `fp8_quant` (hidden 8192) | 2048 | 227.33 | 227.33 | 228.35 | 227.33 |
| `fp8_quant` (hidden 8192) | 16384 | 1736.70 | 1727.49 | 1735.68 | 1736.70 |

No real difference: 1 or 2 timer steps at small sizes and about 1.5% at large ones. I kept 256. Idle threads cost little here. Block size also doesn't explain the `fp8_quant` slowdown, since v0 took 1635 us.

## rmsnorm v2: shuffle sum

Each warp adds its 32 partial sums with `__shfl_xor_sync` in 5 swaps. Shared memory holds 8 warp sums instead of 256 thread sums. Hidden 8192:

| Tokens | v1 (us) | v2 (us) | Speedup | % of peak, v1 to v2 |
| --- | --- | --- | --- | --- |
| 1 | 10.24 | 10.24 | 1.00x | 1.6 to 1.6 |
| 16 | 11.26 | 11.26 | 1.00x | 16.0 to 16.0 |
| 128 | 22.53 | 20.48 | 1.10x | 62.3 to 68.5 |
| 512 | 88.06 | 88.06 | 1.00x | 63.6 to 63.6 |
| 2048 | 294.91 | 295.94 | 1.00x | 75.9 to 75.6 |
| 16384 | 2269.18 | 2271.23 | 1.00x | 78.9 to 78.8 |

Mostly nothing. Of 16 shapes only two improved by more than 1%: 128 x 8192 by two timer steps and 16 x 4096 by one, which could be noise. I had predicted 1 to 2 us on small inputs. By my estimate, adding 256 numbers in a row takes about 0.5 us, less than the timer can show.

## fused_add_rmsnorm_quant v0: three kernels in one

"Separate" is my `residual_add` v1, `rmsnorm` v2 and `fp8_quant` v1 back to back. Both are scored against the fused kernel's minimum traffic. Hidden 8192:

| Tokens | Separate (us) | Fused (us) | Speedup | % of peak, separate to fused |
| --- | --- | --- | --- | --- |
| 1 | 13.31 | 11.26 | 1.18x | 1.8 to 2.2 |
| 16 | 17.41 | 14.34 | 1.21x | 17.9 to 21.7 |
| 128 | 50.18 | 39.94 | 1.26x | 48.9 to 61.4 |
| 512 | 166.91 | 148.48 | 1.12x | 58.7 to 65.9 |
| 2048 | 786.43 | 520.19 | 1.51x | 49.8 to 75.3 |
| 4096 | 1870.85 | 1021.95 | 1.83x | 41.9 to 76.6 |
| 8192 | 3734.53 | 2024.45 | 1.84x | 41.9 to 77.4 |
| 16384 | 7449.60 | 3993.60 | 1.86x | 42.0 to 78.4 |

Fusing moves 7 bytes per number instead of 13, which predicts 1.86x when bandwidth is the limit. At 512 tokens the gain is smaller, probably because the data passed between the separate kernels (8 MiB per tensor) stays in the L2 cache. Against PyTorch eager it's 3.1x at 1 token and 10.4x at 16384, but most of that comes from fusing at all: `torch.compile` fuses too, and it ties on large inputs.

Memory traffic at 16384 x 8192, counted with `ncu`:

| Kernel | Read (MB) | Expected | Write (MB) | Expected |
| --- | --- | --- | --- | --- |
| `residual_add` | 603.4 | 536.9 | 285.9 | 268.4 |
| `rmsnorm` | 299.6 | 268.4 | 281.6 | 268.4 |
| `fp8_quant` | 294.7 | 268.4 | 132.0 | 134.2 |
| three kernels together | 1197.7 | 1073.7 | 699.6 | 671.1 |
| fused | 608.8 | 536.9 | 438.3 | 402.7 |

The fused kernel moves 1047 MB instead of 1897, or 1.81x less. Its second loop gets the residual from the cache; reading it from memory again would have meant about 805 MB of reads. Reads are 10 to 13% above the expected bytes in every kernel. That could be ECC, which is on for this L4.

## fused_add_rmsnorm_quant v1: 1024 threads per block

Up from 256, with 32 slots for the warp sums instead of 8. A row of 8192 numbers now takes 1 trip per thread in each loop instead of 4.

| Tokens | Hidden 8192, v0 (us) | v1 (us) | Speedup | Hidden 4096, v0 (us) | v1 (us) | Speedup |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 11.26 | 8.19 | 1.37x | 8.19 | 7.17 | 1.14x |
| 16 | 14.34 | 10.24 | 1.40x | 10.24 | 9.22 | 1.11x |
| 128 | 39.94 | 37.89 | 1.05x | 21.50 | 20.48 | 1.05x |
| 512 | 148.48 | 137.22 | 1.08x | 73.73 | 80.90 | 0.91x (slower) |
| 2048 | 520.19 | 519.17 | 1.00x | 269.31 | 266.24 | 1.01x |
| 16384 | 3993.60 | 3963.87 | 1.01x | 2024.45 | 2049.02 | 0.99x |

Fewer trips in a row helps when there are few tokens. Rows of 4096 numbers have only 512 groups, so half of each block is idle, which looked like the reason for the slowdown at 512 tokens (v2 showed that it wasn't).

Against `torch.compile`:

| Tokens | Hidden 8192, mine | torch.compile | Hidden 4096, mine | torch.compile |
| --- | --- | --- | --- | --- |
| 1 | 8.19 | 7.17 | 7.17 | 6.14 |
| 16 | 10.24 | 9.22 | 9.22 | 8.19 |
| 128 | 36.86 | 34.82 | 21.50 | 20.48 |
| 512 | 140.29 | 138.24 | 80.90 | 81.92 |
| 2048 | 515.07 | 512.00 | 266.24 | 277.50 |
| 4096 | 1014.78 | 1020.93 | 530.43 | 521.22 |
| 8192 | 2002.94 | 2028.58 | 1027.10 | 1014.78 |
| 16384 | 3953.66 | 4083.71 | 2049.02 | 1999.87 |

From 512 tokens up it's a tie, within 5% either way. Up to 128 tokens `torch.compile` is 1 to 2 us ahead, often a single timer step. At 16384 x 8192 the fused kernel is 1.88x faster than the separate kernels and 10.5x faster than eager (2.7x to 10.5x depending on the shape).

My first `torch.compile` numbers were wrong. PyTorch switches to generic code once it has seen a second shape, so the result depended on what ran before: 1 token x 8192 took 7.17 us in one run and 11.26 in the next. The benchmark now compiles each shape from a clean state. `torch.compile` rows in the L4 CSV from before that fix shouldn't be used.

## Against vLLM 0.36.0

Fused v1:

| Tokens | Hidden 8192, mine | vLLM | Hidden 4096, mine | vLLM |
| --- | --- | --- | --- | --- |
| 1 | 8.19 | 8.19 | 7.17 | 7.17 |
| 16 | 10.24 | 10.24 | 9.22 | 9.15 |
| 128 | 37.89 | 40.96 | 21.50 | 23.55 |
| 512 | 141.31 | 146.43 | 78.85 | 73.73 |
| 2048 | 514.05 | 517.12 | 266.24 | 268.29 |
| 4096 | 1016.83 | 1015.81 | 514.05 | 513.02 |
| 8192 | 2014.21 | 2011.14 | 1032.19 | 1016.83 |
| 16384 | 3948.54 | 3987.46 | 2053.12 | 2014.21 |

`kv_cache_write` v1:

| Tokens | Mine | vLLM |
| --- | --- | --- |
| 1 | 6.14 | 7.17 |
| 16 | 7.17 | 7.17 |
| 128 | 9.22 | 10.24 |
| 512 | 23.55 | 26.62 |
| 2048 | 93.18 | 94.21 |
| 4096 | 176.13 | 178.18 |
| 8192 | 329.73 | 329.73 |
| 16384 | 618.50 | 610.30 |

- Fused: a tie at most sizes. Mine is 3 to 9% faster at 128 tokens and at 512 x 8192, 7% slower at 512 x 4096, and up to 2% slower elsewhere.
- KV cache: 12% faster at 512 tokens and within about 1% from 2048 up. The gaps at 1 and 128 tokens are one timer step.
- vLLM uses 256 threads per block from 256 tokens up. At 512 x 4096 it takes 73.73 us, exactly what my v0 took with 256 threads, so block size very likely explains the slow spot. With 8192 numbers per token, 1024 threads was at least as fast as 256 at every size.

## fused_add_rmsnorm_quant v2: block size from the row length

One thread per group, in whole warps, 1024 at most. Rows of 4096 numbers get 512 threads and rows of 8192 still get 1024. v0 was measured once, v1 three times, v2 twice and vLLM three times. Hidden 4096:

| Tokens | v0 (256 threads) | v1 (1024 threads) | v2 (512 threads) | vLLM 0.36.0 |
| --- | --- | --- | --- | --- |
| 1 | 8.19 | 7.17 | 7.17 | 7.17 |
| 16 | 10.24 | 9.22 | 9.22 | 9.15 to 9.22 |
| 128 | 21.50 | 20.48 to 21.50 | 19.46 to 20.48 | 23.55 to 25.60 |
| 512 | 73.73 | 78.85 to 80.90 | 77.82 to 78.85 | 73.73 to 74.75 |
| 2048 | 269.31 | 266.24 | 266.24 | 268.29 |
| 4096 | 517.12 | 514.05 to 530.43 | 515.07 to 516.10 | 512.00 to 513.02 |
| 8192 | 1022.98 | 1026.05 to 1032.19 | 1025.02 to 1026.05 | 1015.81 to 1017.86 |
| 16384 | 2024.45 | 2049.02 to 2053.12 | 2032.64 | 2014.21 to 2015.23 |

I was aiming for about 73.7 us at 512 tokens and got 77.8 to 78.8, still 4 to 7% slower than vLLM. Other gains over v1 are 1% or one timer step. So idle threads weren't the main cost: v2 removed them and that size barely moved, while 256 threads per block does fix it. I don't know why 256 is better there.

Final L4 times for the fused kernel, hidden 8192 ([chart](../results/NVIDIA_L4/fused.png)):

| Tokens | Fused | Three separate kernels | PyTorch eager | `torch.compile` | vLLM 0.36.0 |
| --- | --- | --- | --- | --- | --- |
| 1 | 8.2 | 13.3 | 34.8 | 7.2 | 8.2 |
| 128 | 37.9 | 50.2 | 128.0 | 36.9 | 41.0 |
| 2048 | 513.0 | 785.4 | 5175.3 | 514.0 | 517.1 |
| 16384 | 3945.5 | 7454.7 | 41589.8 | 4080.6 | 3993.6 |

# NVIDIA H100

H100 SXM, 3350 GB/s peak, PyTorch 2.14.1, CUDA 13.0. The latest versions are the median of three runs, which differed by at most 6.5%. Older versions were run once. At 16384 tokens:

| Kernel | Shape | v0 (us) | Latest (us) | H100 speedup |
| --- | --- | --- | --- | --- |
| `residual_add` | 8192 numbers per token | 419.4 | 265.3 | 1.58x |
| `rmsnorm` | 8192 numbers per token | 403.5 | 229.1 | 1.76x |
| `fp8_quant` | 8192 numbers per token | 383.9 | 138.2 | 2.77x |
| `kv_cache_write` | 8 heads of 128 numbers | 87.6 | 52.1 | 1.68x |
| `fused_add_rmsnorm_quant` | 8192 numbers per token | 324.4 | 315.0 | 1.03x |

- Moving 8 numbers at a time matters much more here. The L4's memory is slow enough that even v0 kept it busy. The H100 has about 11 times the bandwidth, so handling one number at a time became the limit.
- Fused v2 did almost nothing on the L4, but here it's 1.12x to 1.16x faster than v1 with rows of 4096 numbers, from 512 tokens up. v1's 1024 threads had made those rows slower than v0, so against v0 the gain at 16384 tokens is only 1.01x.
- `kv_cache_write` is 2.73x faster than vLLM 0.36.0 at 16384 tokens (52.1 against 142.4 us), though the two tie on the L4. Both use one block per token and 16-byte copies. vLLM launches 512 threads per block when only 128 have work, so fewer blocks fit on the GPU at once, and every thread does a slow 64-bit division. Those are my guesses for the gap. vLLM's development branch has changed both.
- `rmsnorm` with rows of 8192 numbers only reaches 70.0% of peak at 16384 tokens. `torch.compile` takes 180.7 us against my 229.1, and I don't know why.

# AMD MI300X

5300 GB/s peak, PyTorch 2.14.0, ROCm 10.2. Everything is the median of three runs unless it says otherwise. The KV cache rows use 8 heads of 128 numbers.

## v0: the CUDA kernels in HIP

16384 tokens, hidden 8192. Runs differed by at most 6.6%.

| Kernel | Time (us) | Share of peak | PyTorch eager (us) | `torch.compile` (us) |
| --- | --- | --- | --- | --- |
| `residual_add` | 243.2 | 62.5% | 190.4 | 248.6 |
| `rmsnorm` | 212.0 | 47.8% | 1438.6 | 171.6 |
| `fp8_quant` | 142.7 | 53.2% | 892.4 | 149.2 |
| `kv_cache_write` | 54.6 | 46.5% | 287.7 | not timed |
| `fused_add_rmsnorm_quant` | 356.9 | 49.7% | 2667.9 | 351.4 |

- All five were correct on the first run, but they use much less of peak than on the H100 (77 to 91%).
- PyTorch's add is up to 1.63x faster than mine (50.0 against 81.9 us at 4096 x 8192), so the chip can go faster than my kernel does.
- Fusing is worth 1.65x here, against 1.96x on the H100.

## Block sizes and vLLM

One run per block size, so a few percent can be noise. 16384 tokens, hidden 8192:

| Kernel | 64 threads | 128 | 256 | 512 | 1024 |
| --- | --- | --- | --- | --- | --- |
| `residual_add` | 252.2 | 244.7 | 243.6 | 248.2 | 246.0 |
| `rmsnorm` | 253.6 | 222.3 | 213.5 | 200.6 | 228.5 |
| `fp8_quant` | 186.4 | 144.6 | 143.4 | 144.7 | 148.7 |
| `kv_cache_write` | 55.2 | 54.8 | 53.3 | 55.2 | 56.6 |
| `fused_add_rmsnorm_quant` | 391.4 | 360.8 | 346.2 | 336.1 | 356.6 |

- For `residual_add`, `fp8_quant` and `kv_cache_write`, 256 threads is the best or within about 5% of it, so block size isn't what holds them back.
- `rmsnorm` and the fused kernel do best with 512 on large inputs. With few tokens 1024 is faster, because one row is the whole wait: 7.7 against 10.5 us for `rmsnorm` on 1 token of 8192 numbers.
- vLLM's fused kernel beat v0 at every size, taking 3 to 14% less time (335.6 against 354.4 us at 16384 x 8192). At vLLM's own 256 threads mine still takes 346.2. One difference in the code: vLLM multiplies by 1/rms and 1/scale, while v0 divides twice per number.
- `kv_cache_write` is 1.02x to 1.16x faster than vLLM's from 16 to 4096 tokens, tied at 8192 and 4% slower at 16384, inside the 5% spread between runs. The 2.73x gap from the H100 doesn't show up here.

## v1 of residual_add, rmsnorm and the fused kernel

16384 tokens, hidden 8192. My kernels differed by at most 4.3% between runs.

| Kernel | Change | v0 (us) | v1 (us) | v1 share of peak | Best other version (us) |
| --- | --- | --- | --- | --- | --- |
| `residual_add` | 16 numbers per thread instead of 8 | 243.2 | 361.8 | 42.0% | 190.2 (PyTorch eager) |
| `rmsnorm` | multiply by 1/rms, 512 threads instead of 256 | 212.0 | 178.1 | 56.8% | 172.5 (`torch.compile`) |
| `fused_add_rmsnorm_quant` | multiply by 1/rms and 1/scale, at most 512 threads instead of 1024 | 356.9 | 317.6 | 55.8% | 334.6 (vLLM 0.36.0) |

- Taking the division out of the inner loop helps by itself. With rows of 4096 numbers fused v0 already used 512 threads, so the division is the only difference there, and v1 is 1.06x to 1.16x faster.
- Fused v1 is 1.01x to 1.10x faster than vLLM everywhere except 1 token of 8192 numbers, where it's about 1% slower. It's 1.04x to 1.23x faster than `torch.compile` from 2048 tokens up.
- `rmsnorm` v1 is 1.09x to 1.38x faster than v0 and within 5% of `torch.compile` from 2048 tokens up, usually slightly behind.
- `residual_add` v1 failed: from 512 tokens up it takes 8 to 49% longer than v0. PyTorch also gives each thread 16 numbers on this chip, but it does two things differently:
  - v1 loads a group, adds, stores it, then loads the next, so each thread waits on memory twice in a row. PyTorch loads everything first.
  - v1 gives each thread two neighbouring groups (2i and 2i + 1), so one load by a wavefront uses only every other 16 bytes. PyTorch jumps by the block size, so a wavefront reads one solid stretch.

Fused looks 2.16x faster than the separate kernels in these runs, but part of that is `residual_add` getting slower, so I don't quote it.

## residual_add v2 and fp8_quant v1

16384 tokens, hidden 8192:

| Kernel | Change | Before (us) | After (us) | Share of peak | PyTorch eager (us) | `torch.compile` (us) |
| --- | --- | --- | --- | --- | --- | --- |
| `residual_add` v2 | jump by the block size, load both groups before storing | 361.8 (v1), 243.2 (v0) | 251.3 | 60.5% | 190.1 | 247.3 |
| `fp8_quant` v1 | multiply by 1/scale instead of dividing | 142.7 | 141.3 | 53.8% | 898.9 | 150.0 |

- `residual_add` v2 is up to 1.44x faster than v1, so layout and load order do matter. I changed both at once and can't say which mattered more. It's still 2 to 8% slower than v0 from 512 tokens up.
- v2 now has the same shape as PyTorch's kernel (256 threads, two 16-byte loads per input per thread, everything loaded before storing), and PyTorch is still 1.3x to 1.7x faster. What's left is the load itself: PyTorch uses a nontemporal load on this chip.
- An AI agent made the last fixes to `residual_add` v2 at my request (range checks and the second group's sum).
- `fp8_quant` v1 is up to 1.08x faster at 512 and 2048 tokens and about 1% faster at 16384, which is noise.
- Fusing is worth 1.62x with these versions at 16384 x 8192.

## residual_add v3: nontemporal loads

The only change from v2 is the kind of load. A nontemporal load tells the cache that the data won't be needed again soon. All from one session, hidden 8192:

| Tokens | v0 | v0 with the new loads (experiment) | v3 | PyTorch eager | `torch.compile` |
| --- | --- | --- | --- | --- | --- |
| 512 | 13.6 | 10.3 | 10.0 | 9.8 | 13.7 |
| 2048 | 43.4 | 29.8 | 27.9 | 27.3 | 44.5 |
| 4096 | 81.6 | 52.1 | 50.8 | 50.4 | 80.3 |
| 16384 | 246.4 | 187.4 | 191.2 | 190.8 | 247.5 |

- v3 is 1.20x to 1.61x faster than v0 from 512 tokens up. It reaches 79.5% of peak (v0: 61.7%) and is within 4% of PyTorch's add at all of those sizes.
- The loads do nearly all the work. v0 with only the loads changed is within 7% of v3, and 2% faster at 16384 x 8192. The two-group layout from v2 adds a little at medium sizes.
- I copied PyTorch's thread layout twice before noticing that its load instruction was different. Next time I'll read the whole kernel first.
- A faster `residual_add` also speeds up the separate kernels, so the fused kernel's lead drops from 1.72x to 1.65x at 16384 x 8192, and to 1.25x at 2048 tokens.

## Nontemporal loads in the other kernels

Only for data the kernel doesn't read again. 16384 tokens, hidden 8192:

| Kernel | Before | After | Share of peak | PyTorch eager | `torch.compile` | vLLM 0.36.0 |
| --- | --- | --- | --- | --- | --- | --- |
| `fp8_quant` v2 | 141.0 | 108.6 | 70.0% | 900.0 | 150.7 | none |
| `kv_cache_write` v1 | 54.5 | 38.3 | 66.1% | 291.4 | not timed | 53.9 |
| `rmsnorm` v2 | 179.5 | 175.6 | 57.7% | 1474.4 | 172.3 | none |
| fused v2 | 325.0 | 282.1 | 62.8% | 2667.7 | 356.3 | 335.0 |

- From 2048 tokens up, `fp8_quant` gains 1.27x to 1.40x and `kv_cache_write` 1.15x to 1.42x. They read everything once, so every load can use the hint.
- The fused kernel gains 1.07x to 1.16x. It's now never slower than vLLM's, and up to 1.27x faster.
- `rmsnorm` stays within about 4% either way. It reads `x` twice, and only the second read got the hint.

I also tried the hint on the first read (labels `rocm-ntall-run1` to `run3`), expecting it to be slower because the same data is read again. That was only partly right. `rmsnorm` got up to 1.20x faster from 512 to 8192 tokens but 16% slower at 16384 x 8192 (204.1 against 175.6 us). The fused kernel got up to 1.10x faster around 512 tokens but 13% slower at 16384 x 8192 (318.6 against 282.1). It may depend on whether the data still fits in the 256 MB cache, which I haven't tested.
