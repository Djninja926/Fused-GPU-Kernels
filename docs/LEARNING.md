# Learning log

One entry per optimization step: what changed, before and after numbers, and why it helped or didn't. This is the raw material for the README write-up and for interview answers.

Format:

```
## rmsnorm-v2 (warp-shuffle reduction), 2026-12-28, RTX 4090
- Change: replaced the shared-memory tree reduction with __shfl_xor_sync within each warp.
- Result: 4096 x 8192: 61% -> 78% of peak (612 -> 786 GB/s).
- Why: fewer __syncthreads() and no shared-memory round trips.
- Nsight Compute: memory throughput up, stall_barrier down.
```

(The example above is a format example, not a real result.)

---

## rmsnorm-v1 (load and store 8 numbers at a time), 2026-12-30, NVIDIA L4
- Change: each thread moves a `uint4` (8 BF16 numbers, 16 bytes) per memory access instead of 1 number. At hidden 8192, each loop runs 4 rounds instead of 32.
- Result, hidden 8192:

| Tokens | v0 (us) | v1 (us) | Speedup | % of peak, v0 to v1 |
| --- | --- | --- | --- | --- |
| 1 | 31.74 | 10.24 | 3.10x | 0.5 to 1.6 |
| 16 | 30.72 | 11.26 | 2.72x | 5.9 to 16.0 |
| 128 | 44.03 | 22.53 | 1.95x | 31.9 to 62.3 |
| 512 | 114.69 | 88.06 | 1.30x | 48.8 to 63.6 |
| 2048 | 317.44 | 294.91 | 1.07x | 70.5 to 75.9 |
| 16384 | 2279.42 | 2269.18 | no real change (0.4%) | 78.5 to 78.9 |

- Why: with few tokens, each thread spends its time waiting for one load after another, so fewer rounds means less waiting. With many tokens, memory bandwidth is already the limit, and the same bytes still have to move.
- Noise: the unchanged PyTorch baseline moved by up to 3% between the two runs at small sizes, and by about 1% or less from 2048 tokens up.
- Nsight Compute: not profiled yet.

## residual_add-v1 (load and store 8 numbers at a time), 2026-12-30, NVIDIA L4
- Change: each thread adds a `uint4` (8 BF16 numbers) instead of 1 number, so the launch needs 8 times fewer blocks (4096 to 512 for 128 x 8192).
- Result, hidden 8192:

| Tokens | v0 (us) | v1 (us) | PyTorch, same run (us) |
| --- | --- | --- | --- |
| 1 | 6.14 | 6.14 | 6.14 |
| 16 | 8.19 | 9.22 | 9.22 |
| 128 | 38.91 | 34.82 | 34.82 |
| 512 | 121.86 | 119.81 | 119.71 |
| 2048 | 452.61 | 452.61 | 452.61 |
| 16384 | 3463.17 | 3478.53 | 3487.74 |

- The only clear gain is at 128 tokens: 1.11x at hidden 8192 and 1.15x at hidden 4096. Everything else is within noise (the 16-token change is one 1 us timer step). v1 is within 1% of PyTorch at every size.
- Why: probably fewer threads and blocks to launch for the same bytes. Not confirmed with a profile. There was no long chain of loads per thread to shorten, unlike RMSNorm, so the gain is much smaller. Large inputs are limited by memory bandwidth.
- Nsight Compute: v1 not profiled yet.

## fp8_quant-v1 (load 8 BF16, store 8 FP8 at a time), 2026-12-30, NVIDIA L4
- Change: each thread loads a `uint4` (16 bytes, 8 BF16 numbers) and stores a `uint2` (8 bytes, 8 FP8 numbers). The box size has to match the bytes it holds, because it also sets the distance between groups.
- Result, hidden 8192:

| Tokens | v0 (us) | v1 (us) | v0 time / v1 time | % of peak, v0 to v1 |
| --- | --- | --- | --- | --- |
| 1 | 5.12 | 5.12 | 1.00x | 1.6 to 1.6 |
| 128 | 25.60 | 21.50 | 1.19x | 41.0 to 48.8 |
| 512 | 71.68 | 65.54 | 1.09x | 58.5 to 64.0 |
| 2048 | 251.90 | 231.42 | 1.08x | 66.6 to 72.5 |
| 4096 | 466.94 | 445.44 | 1.04x | 71.9 to 75.3 |
| 8192 | 858.11 | 877.57 | 0.97x (slower) | 78.2 to 76.5 |
| 16384 | 1644.54 | 1738.75 | 0.94x (slower) | 81.6 to 77.2 |

- Mixed result: faster in the middle sizes, slower at the largest ones. Three more runs of each version in one session confirmed the slowdown. Median v0 and v1 times: 856.1 and 877.6 us at 8192 tokens (2.5% more time), 1635.3 and 1733.6 us at 16384 tokens (6.0% more time).
- Why: the middle sizes probably gain from launching 8 times fewer blocks, as in residual_add. The slowdown at large sizes is not explained yet.
- Nsight Compute: not profiled yet.

## kv_cache_write-v1 (copy 8 numbers at a time), 2026-12-30, NVIDIA L4
- Change: each thread copies `uint4` groups (8 BF16 numbers). With 1024 numbers per token there are 128 groups, so the loop runs 1 round instead of 4, and 128 of the 256 threads in each block have nothing to do.
- Result, 1024 numbers per token for K and for V:

| Tokens | v0 (us) | v1 (us) | Speedup | % of peak, v0 to v1 |
| --- | --- | --- | --- | --- |
| 1 | 8.19 | 5.12 | 1.60x | 0.3 to 0.5 |
| 16 | 9.22 | 7.17 | 1.28x | 4.7 to 6.1 |
| 128 | 13.31 | 9.22 | 1.44x | 26.3 to 38.0 |
| 512 | 33.79 | 23.55 | 1.43x | 41.4 to 59.4 |
| 2048 | 105.47 | 94.21 | 1.11x | 53.1 to 59.4 |
| 4096 | 187.39 | 175.10 | 1.07x | 59.7 to 63.9 |
| 16384 | 630.78 | 614.40 | 1.02x | 71.0 to 72.9 |

- Why: fewer loads one after another per thread, as in RMSNorm. Large inputs are limited by memory bandwidth.
- Noise: PyTorch's times moved by up to 7% between the runs. The slots are random in each run.
- Nsight Compute: not profiled yet.

## Threads per block for kv_cache_write and fp8_quant, 2026-12-30, NVIDIA L4
- Change: measured both v1 kernels with 64, 128, 256 and 512 threads per block. No kernel code changed.
- Result (us):

| Kernel | Tokens | 64 | 128 | 256 | 512 |
| --- | --- | --- | --- | --- | --- |
| `kv_cache_write` | 128 | 10.24 | 8.19 | 9.22 | 9.22 |
| `kv_cache_write` | 2048 | 94.21 | 93.18 | 94.21 | 94.21 |
| `kv_cache_write` | 16384 | 621.57 | 618.50 | 619.52 | 612.35 |
| `fp8_quant` (hidden 8192) | 128 | 19.46 | 20.48 | 21.50 | 21.50 |
| `fp8_quant` (hidden 8192) | 2048 | 227.33 | 227.33 | 228.35 | 227.33 |
| `fp8_quant` (hidden 8192) | 16384 | 1736.70 | 1727.49 | 1735.68 | 1736.70 |

- Null result: at most 1 or 2 timer steps (about 1 us each) at small sizes, and within about 1.5% at large sizes. Keeping 256 for both.
- Why: idle threads cost little here. Memory is probably the limit rather than the number of working threads.
- Block size does not explain why `fp8_quant` v1 is slower than v0 at 16384 tokens (1635 us for v0).

## rmsnorm v2: warp-shuffle reduction, 2026-12-30, NVIDIA L4
- Change: each warp adds up its 32 partial sums with `__shfl_xor_sync` (5 swaps). Shared memory holds 8 warp sums instead of 256 thread sums, so thread 0 adds 8 numbers instead of 256.
- Result (hidden 8192):

| Tokens | v1 (us) | v2 (us) | Speedup | % of peak, v1 to v2 |
| --- | --- | --- | --- | --- |
| 1 | 10.24 | 10.24 | 1.00x | 1.6 to 1.6 |
| 16 | 11.26 | 11.26 | 1.00x | 16.0 to 16.0 |
| 128 | 22.53 | 20.48 | 1.10x | 62.3 to 68.5 |
| 512 | 88.06 | 88.06 | 1.00x | 63.6 to 63.6 |
| 2048 | 294.91 | 295.94 | 1.00x | 75.9 to 75.6 |
| 16384 | 2269.18 | 2271.23 | 1.00x | 78.9 to 78.8 |

- Mostly a null result. Of 16 shapes, only two improved by more than 1%: 128 tokens x 8192 (2 timer steps of about 1 us) and 16 tokens x 4096 (1 timer step). Each was measured once, so they could be noise.
- The prediction of 1 to 2 us on small inputs was wrong. A likely reason (estimate, not profiled): 256 adds in a row take roughly 0.5 us, which is less than one timer step.
- Nsight Compute: not profiled yet.

## fused_add_rmsnorm_quant v0: three kernels in one, 2026-12-30, NVIDIA L4
- Change: one kernel adds, normalizes and converts to FP8, instead of three kernels in a row. "Separate" below is my own residual_add v1, rmsnorm v2 and fp8_quant v1 called back to back.
- Result (hidden 8192). % of peak uses the fused kernel's minimum traffic for both:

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

- Why: 7 bytes of memory traffic per number instead of 13, which predicts 1.86x when bandwidth is the limit.
- Why less at 512 tokens: the data passed between the separate kernels (8 MiB per tensor) probably stays in the L2 cache, so they skip much of the traffic that fusion removes. Not profiled yet.
- Against PyTorch eager (three steps): 3.1x at 1 token, 10.4x at 16384 tokens. `torch.compile` can fuse steps too and has not been measured, so this is not the fairest comparison.
- Each shape was measured once.

## fused_add_rmsnorm_quant v0 against torch.compile, and its memory traffic, 2026-12-30, NVIDIA L4
- Change: none to the kernel. Added a `torch.compile` baseline and counted the bytes moved with `ncu`.
- Time (hidden 8192):

| Tokens | Mine, fused (us) | torch.compile (us) | Faster |
| --- | --- | --- | --- |
| 1 | 11.26 | 7.17 | torch.compile, by 1.57x |
| 128 | 39.94 | 35.84 | torch.compile, by 1.11x |
| 2048 | 524.29 | 524.29 | tie |
| 16384 | 3998.72 | 4030.46 | mine, by 0.8% (one run) |

- `torch.compile` fuses the steps too. My kernel matches it on large inputs and loses on small ones. The 10.4x over PyTorch eager is mostly the gain from fusing at all.
- Memory traffic (16384 tokens x 8192, from `ncu`):

| Kernel | Read (MB) | Expected | Write (MB) | Expected |
| --- | --- | --- | --- | --- |
| `residual_add` | 603.4 | 536.9 | 285.9 | 268.4 |
| `rmsnorm` | 299.6 | 268.4 | 281.6 | 268.4 |
| `fp8_quant` | 294.7 | 268.4 | 132.0 | 134.2 |
| three kernels together | 1197.7 | 1073.7 | 699.6 | 671.1 |
| fused | 608.8 | 536.9 | 438.3 | 402.7 |

- The fused kernel moves 1047 MB instead of 1897 MB, 1.81x less.
- Its second loop reads the residual from the cache. Reading it from GPU memory again would have taken about 805 MB of reads.
- Reads are 10 to 13% above the expected bytes in every kernel. Error correction (ECC), which is on for this L4, is a possible cause. Not confirmed.

## fused_add_rmsnorm_quant v1: 1024 threads per block, 2026-12-30, NVIDIA L4
- Change: 1024 threads per block instead of 256, and 32 slots for the warp sums instead of 8. A row of 8192 numbers (1024 groups) now takes 1 trip per thread in each loop instead of 4.
- Result:

| Tokens | Hidden 8192, v0 (us) | v1 (us) | Speedup | Hidden 4096, v0 (us) | v1 (us) | Speedup |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 11.26 | 8.19 | 1.37x | 8.19 | 7.17 | 1.14x |
| 16 | 14.34 | 10.24 | 1.40x | 10.24 | 9.22 | 1.11x |
| 128 | 39.94 | 37.89 | 1.05x | 21.50 | 20.48 | 1.05x |
| 512 | 148.48 | 137.22 | 1.08x | 73.73 | 80.90 | 0.91x (slower) |
| 2048 | 520.19 | 519.17 | 1.00x | 269.31 | 266.24 | 1.01x |
| 16384 | 3993.60 | 3963.87 | 1.01x | 2024.45 | 2049.02 | 0.99x |

- Why: fewer memory trips one after another, which matters when there are few tokens. Large inputs are limited by bandwidth.
- Slower at 512 tokens x 4096: these rows have only 512 groups, so half of each block's threads are idle but still take up room on the GPU. That is a likely cause, not a confirmed one. Measured once.
- Idea for later: choose the block size from the row length (512 threads for 4096 numbers, 1024 for 8192).
- `torch.compile` problem: at 1 token x 8192 it took 7.17 us in the previous run and 11.26 us in this one. PyTorch switches to generic code for any shape after it has seen a second shape, so the result depended on which shapes ran before. The benchmark now compiles each shape from a clean state. The `torch.compile` times measured before this fix may be too slow, so do not use them for claims.

## fused_add_rmsnorm_quant v1 against torch.compile, fair rerun, 2026-12-30, NVIDIA L4
- Change: none to the kernel. The benchmark now compiles each shape from a clean state. These are the `torch.compile` numbers to use.
- Result (us):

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

- From 512 tokens up it is a tie: within 5%, and each side wins some shapes.
- Up to 128 tokens `torch.compile` is ahead by 1 to 2 us. The timer moves in steps of about 1 us, so most of these gaps are a single step.
- At 16384 tokens x 8192, the fused kernel is 1.88x faster than my three separate kernels and 10.5x faster than PyTorch eager. The eager speedup depends on the shape (2.7x to 10.5x).
- Measured once.

## fused_add_rmsnorm_quant v1 and kv_cache_write v1 against vLLM 0.36.0, 2026-12-30, NVIDIA L4
- Change: none to my kernels. All 19 tests that compare vLLM's results with mine passed.
- Fused kernel (us):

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

- KV cache write (us):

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

- Fused: a tie at most sizes. Mine is 3 to 9% faster at 128 tokens (both row lengths) and at 512 tokens x 8192. It is 7% slower at 512 tokens x 4096, and up to 2% slower elsewhere.
- KV cache write: 12% faster at 512 tokens, within about 1% from 2048 tokens up. The gaps at 1 and 128 tokens are a single timer step (about 1 us).
- The slow spot: vLLM uses 256 threads per block from 256 tokens up. At 512 tokens x 4096 it takes 73.73 us, the same as my v0 with 256 threads. So the block size very likely explains it.
- With 8192 numbers per token, 1024 threads (v1) was at least as fast as 256 (v0) at every size.
- Measured once.

## fused_add_rmsnorm_quant v2: block size from the row length (NVIDIA L4)

- Change: one thread per group of 8 numbers, in whole warps, 1024 at most. Rows of 4096 numbers get 512 threads per block instead of 1024. Rows of 8192 still get 1024.
- Rows of 4096 numbers (us). v0 was measured once, v1 three times, v2 twice, vLLM three times:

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

- Mostly a null result. The goal was about 73.7 us at 512 tokens, and v2 is still 4 to 7% slower than vLLM there. The other gains over v1 are 1% or less, or about one timer step (1 us).
- Rows of 8192 numbers did not change, as expected.
- What it taught me: idle threads were not the main cost. v2 removed them and 512 tokens hardly got faster, while 256 threads per block did fix it. Why 256 is better at that size is not known yet.

## 2026-12-30: The same kernels on an H100

PyTorch 2.14.1, CUDA 13.0, 3350 GB/s peak. Latest versions: median of three runs, which differed by at most 6.5%. Older versions: one run. Speedup over v0 at 16384 tokens:

| Kernel | Shape | v0 (us) | Latest (us) | H100 speedup |
| --- | --- | --- | --- | --- |
| `residual_add` | 8192 numbers per token | 419.4 | 265.3 | 1.58x |
| `rmsnorm` | 8192 numbers per token | 403.5 | 229.1 | 1.76x |
| `fp8_quant` | 8192 numbers per token | 383.9 | 138.2 | 2.77x |
| `kv_cache_write` | 8 heads of 128 numbers | 87.6 | 52.1 | 1.68x |
| `fused_add_rmsnorm_quant` | 8192 numbers per token | 324.4 | 315.0 | 1.03x |

- Moving 8 numbers at a time matters much more here. The L4's memory is slow enough that even v0 kept it busy at large sizes. The H100 has about 11 times the bandwidth, so v0's one-number-at-a-time work became the limit.
- `fp8_quant` v1 was about 6% slower than v0 on the L4 at 16384 tokens. That does not happen on the H100.
- Fused v2 was almost a null result on the L4. On the H100 it is 1.12x to 1.16x faster than v1 with rows of 4096 numbers, from 512 tokens up. v1's 1024 threads had made those rows slower than v0, so against v0 the gain at 16384 tokens is only 1.01x.
- `kv_cache_write` is 2.73x faster than vLLM 0.36.0 at 16384 tokens (52.1 against 142.4 us), but they tie on the L4. Both use one block per token and 16-byte copies. Likely reasons, not tested: vLLM launches 512 threads per block when only 128 have work, so fewer blocks fit on the GPU at once, and every thread does slow 64-bit division. vLLM's development branch changed both.
- Open problem: `rmsnorm` with rows of 8192 numbers reaches only 70.0% of peak at 16384 tokens. `torch.compile` takes 180.7 us against 229.1. Cause not known.

## 2026-12-30: First MI300X results (HIP v0)

AMD Instinct MI300X, PyTorch 2.14.0, ROCm 10.2, 5300 GB/s peak. Median of three runs, which differed by at most 6.6%. At 16384 tokens (8192 numbers per token, or 8 heads of 128 for the KV cache):

| Kernel | Time (us) | Share of peak | PyTorch eager (us) | `torch.compile` (us) |
| --- | --- | --- | --- | --- |
| `residual_add` | 243.2 | 62.5% | 190.4 | 248.6 |
| `rmsnorm` | 212.0 | 47.8% | 1438.6 | 171.6 |
| `fp8_quant` | 142.7 | 53.2% | 892.4 | 149.2 |
| `kv_cache_write` | 54.6 | 46.5% | 287.7 | not timed |
| `fused_add_rmsnorm_quant` | 356.9 | 49.7% | 2667.9 | 351.4 |

- All five kernels were correct on the first run, but they use a much smaller share of peak than on the H100 (77 to 91%).
- PyTorch's own add is up to 1.63x faster than my `residual_add` (4096 tokens, 8192 numbers per token: 50.0 against 81.9 us). So the MI300X can go faster than my kernel does.
- A difference in PyTorch's code: on the MI300X each thread handles 16 numbers, while mine handles 8. Both use 256 threads per block. Whether that is the reason is not tested yet.
- Fusing still helps: 1.65x faster than the three separate kernels, against 1.96x on the H100.

## 2026-12-30: Block sizes and vLLM on the MI300X (HIP v0)

Block size sweep: one run per size, so differences of a few percent can be noise. Time in us at 16384 tokens (8192 numbers per token, or 8 heads of 128 for the KV cache):

| Kernel | 64 threads | 128 | 256 | 512 | 1024 |
| --- | --- | --- | --- | --- | --- |
| `residual_add` | 252.2 | 244.7 | 243.6 | 248.2 | 246.0 |
| `rmsnorm` | 253.6 | 222.3 | 213.5 | 200.6 | 228.5 |
| `fp8_quant` | 186.4 | 144.6 | 143.4 | 144.7 | 148.7 |
| `kv_cache_write` | 55.2 | 54.8 | 53.3 | 55.2 | 56.6 |
| `fused_add_rmsnorm_quant` | 391.4 | 360.8 | 346.2 | 336.1 | 356.6 |

- Block size does not explain the low share of peak. For `residual_add`, `fp8_quant` and `kv_cache_write`, 256 threads is already the best or within about 5% of it.
- `rmsnorm` and the fused kernel do best with 512 threads on large inputs with 8192 numbers per token. With few tokens, 1024 is faster, because one row is then the whole wait: 7.7 against 10.5 us for `rmsnorm` with 1 token of 8192 numbers (1024 against 256 threads).
- vLLM 0.36.0 (AMD build, median of three runs): its fused kernel is faster than mine at every size, taking 3 to 14% less time (335.6 against 354.4 us at 16384 tokens and 8192 numbers per token). Even at vLLM's own 256 threads mine takes 346.2 us, so block size is not the whole gap. A difference in the code, not tested yet: vLLM multiplies by 1/rms and 1/scale, while mine divides twice for every number.
- `kv_cache_write` against vLLM: 1.02x to 1.16x faster from 16 to 4096 tokens, tied at 8192, and 4% slower at 16384, which is within the 5% spread between runs. The 2.73x gap from the H100 does not appear here.

## 2026-12-30: HIP v1 on the MI300X

Median of three runs. My kernels differed by at most 4.3% between runs. At 16384 tokens and 8192 numbers per token:

| Kernel | Change | v0 (us) | v1 (us) | v1 share of peak | Best other version (us) |
| --- | --- | --- | --- | --- | --- |
| `residual_add` | 16 numbers per thread instead of 8 | 243.2 | 361.8 | 42.0% | 190.2 (PyTorch eager) |
| `rmsnorm` | multiply by 1/rms, 512 threads instead of 256 | 212.0 | 178.1 | 56.8% | 172.5 (`torch.compile`) |
| `fused_add_rmsnorm_quant` | multiply by 1/rms and 1/scale, at most 512 threads instead of 1024 | 356.9 | 317.6 | 55.8% | 334.6 (vLLM 0.36.0) |

- Removing the division from the inner loop helps by itself. With rows of 4096 numbers, fused v0 already used 512 threads, so the division is the only difference there: v1 is 1.06x to 1.16x faster.
- Fused v1 is now 1.01x to 1.10x faster than vLLM at every size except 1 token of 8192 numbers, where it is about 1% slower. Against `torch.compile` it is 1.04x to 1.23x faster from 2048 tokens up.
- `rmsnorm` v1 is 1.09x to 1.38x faster than v0. From 2048 tokens up it is within 5% of `torch.compile`, usually slightly behind it.
- `residual_add` v1 is a failed experiment: from 512 tokens up it takes 8 to 49% longer than v0. Doing twice the work per thread is not enough by itself.
- Two likely reasons, not tested yet. PyTorch also gives each thread 16 numbers on this chip, but it does two things differently:
  - Order: v1 loads a group, adds, stores it, and only then loads the next group, so each thread waits for memory twice in a row. PyTorch loads everything first, then adds, then stores.
  - Layout: v1 gives each thread two neighbouring groups (2i and 2i + 1), so one load by a wavefront uses only every other 16 bytes. PyTorch jumps by the block size, so the threads of a wavefront read one solid stretch of memory.
- The fused kernel is 2.16x faster than my three separate kernels here, but part of that comes from `residual_add` getting slower, so it should not be quoted.

## 2026-12-30: HIP residual_add v2 and fp8_quant v1 on the MI300X

Median of three runs. At 16384 tokens and 8192 numbers per token:

| Kernel | Change | Before (us) | After (us) | Share of peak | PyTorch eager (us) | `torch.compile` (us) |
| --- | --- | --- | --- | --- | --- | --- |
| `residual_add` v2 | jump by the block size, load both groups before storing | 361.8 (v1), 243.2 (v0) | 251.3 | 60.5% | 190.1 | 247.3 |
| `fp8_quant` v1 | multiply by 1/scale instead of dividing | 142.7 | 141.3 | 53.8% | 898.9 | 150.0 |

- `residual_add` v2 is up to 1.44x faster than v1, so the layout and the order of loads and stores do matter. I changed both at once, so I can't say which one mattered more.
- It is still 2 to 8% slower than v0 from 512 tokens up. So 16 numbers per thread is not why PyTorch's add is fast.
- v2 has the same shape as PyTorch's kernel (256 threads per block, two 16-byte loads per input per thread, everything loaded before storing), and PyTorch is still 1.3x to 1.7x faster from 512 tokens up. The difference left in PyTorch's code: on this chip it uses a special "nontemporal" load, which tells the cache that the data will not be needed again soon. `torch.compile`'s add is about as fast as mine. Whether the special load explains the gap is not tested yet.
- `fp8_quant` v1 is up to 1.08x faster than v0 at 512 and 2048 tokens, but only about 1% faster at 16384, which is within the noise. Removing one division helps little when memory is the limit.
- The fused kernel is 1.62x faster than my three separate kernels at 16384 tokens and 8192 numbers per token, measured with `rmsnorm` v1, `fp8_quant` v1 and `residual_add` v2.

## 2026-12-30: HIP residual_add v3, nontemporal loads

Median of three runs, all from the same session. The only change from v2 is the kind of load: a nontemporal load tells the cache that the data will not be needed again soon. Time in us with 8192 numbers per token:

| Tokens | v0 | v0 with the new loads (experiment) | v3 | PyTorch eager | `torch.compile` |
| --- | --- | --- | --- | --- | --- |
| 512 | 13.6 | 10.3 | 10.0 | 9.8 | 13.7 |
| 2048 | 43.4 | 29.8 | 27.9 | 27.3 | 44.5 |
| 4096 | 81.6 | 52.1 | 50.8 | 50.4 | 80.3 |
| 16384 | 246.4 | 187.4 | 191.2 | 190.8 | 247.5 |

- This was the missing piece. v3 is 1.20x to 1.61x faster than v0 from 512 tokens up, reaches 79.5% of peak (v0: 61.7%), and is within 4% of PyTorch's own add at every one of those sizes.
- The loads do nearly all of the work. v0 with only the loads changed gets within 7% of v3, and is 2% faster than v3 at 16384 tokens and 8192 numbers per token. The two-groups-per-thread layout from v2 adds a little at medium sizes.
- I know that the hint helps, but not exactly why. No hardware counters were measured.
- Lesson: when a library is faster, read its code to the end. I copied PyTorch's thread layout twice before noticing that its load instruction was different.
- A faster `residual_add` also makes the three separate kernels faster, so the fused kernel's lead over them drops from 1.72x to 1.65x at 16384 tokens and 8192 numbers per token, and to 1.25x at 2048 tokens.

## 2026-12-30: nontemporal loads in the other HIP kernels

Median of three runs. I used the new loads only for data that the kernel does not read again. Time in us at 16384 tokens and 8192 numbers per token (KV cache: 8 heads of 128 numbers):

| Kernel | Before | After | Share of peak | PyTorch eager | `torch.compile` | vLLM 0.36.0 |
| --- | --- | --- | --- | --- | --- | --- |
| `fp8_quant` v2 | 141.0 | 108.6 | 70.0% | 900.0 | 150.7 | none |
| `kv_cache_write` v1 | 54.5 | 38.3 | 66.1% | 291.4 | not timed | 53.9 |
| `rmsnorm` v2 | 179.5 | 175.6 | 57.7% | 1474.4 | 172.3 | none |
| fused v2 | 325.0 | 282.1 | 62.8% | 2667.7 | 356.3 | 335.0 |

- `fp8_quant` (1.27x to 1.40x) and `kv_cache_write` (1.15x to 1.42x) gain the most from 2048 tokens up. They read everything exactly once, so every load can use the hint.
- The fused kernel is 1.07x to 1.16x faster from 2048 tokens up. It is now never slower than vLLM's at any size, and up to 1.27x faster.
- `rmsnorm` did not really change (within about 4% either way). It reads `x` twice, and only the second read got the hint.
- Experiment: use the hint on the first read too, even though the same data is read again. I expected this to be slower. That was only partly right:
  - `rmsnorm` got up to 1.20x faster from 512 to 8192 tokens, but 16% slower at 16384 tokens and 8192 numbers per token (204.1 against 175.6 us).
  - The fused kernel got up to 1.10x faster around 512 tokens, but 13% slower at 16384 tokens and 8192 numbers per token (318.6 against 282.1 us).
- A possible reason is whether the data still fits in the chip's 256 MB cache. Not tested.
