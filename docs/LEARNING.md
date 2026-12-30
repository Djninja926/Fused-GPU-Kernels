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
