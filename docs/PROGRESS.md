# Progress log

Newest entry at the bottom. Numbers and explanations are in [LEARNING.md](LEARNING.md), reasons for choices in [DECISIONS.md](DECISIONS.md).

## 2026-12-21

Set up the repo: build, PyTorch references, tests, benchmark. No kernels yet.

## 2026-12-27

Added a TPU phase after HIP and renamed the GitHub repo from `gpu-kernels` to `Fused-GPU-Kernels`. The Python package name stays.

## 2026-12-29

- Wrote v0 of `residual_add`, `rmsnorm`, `fp8_quant` and `kv_cache_write` in CUDA.
- Added a small-value RMSNorm test that catches `eps` outside the square root.
- Split `kernels/` into `cuda`, `rocm` and `tpu`, with a JAX reference and tests for the TPU kernels. On a laptop CPU those 27 tests skip with the stubs and pass with the reference in their place, and deliberately wrong kernels fail.

## 2026-12-30, NVIDIA

- Measured v0 on a Colab L4, then optimized one kernel at a time (v1 of all four, `rmsnorm` v2).
- Wrote the fused kernel, v0 to v2. Added `torch.compile` and vLLM 0.36.0 to the benchmark, with 19 tests that check vLLM's results against mine.
- The first H100 I rented blocked `ncu`, so I deleted it. The second blocked it too, but I ran all the timings there: 87 tests passed, 1 skipped.

## 2026-12-30, AMD

- Ported all five kernels to HIP and tested them on a rented MI300X. The Colab build had stopped at a missing ROCm header package (`thrust/complex.h`).
- Compared block sizes and vLLM's AMD build, then tuned: `residual_add` v3, `rmsnorm` v2, `fp8_quant` v2, `kv_cache_write` v1, fused v2. 107 tests passed, 1 skipped.
- Fixed the FP8 comparison in the tests. In AMD's format zero is code 0 and the closest negative number is code 129, so a difference of one step was reported as 129.
- Added rows of 4104 numbers to the tests.

Open questions:

- Why `rmsnorm` is slow with rows of 8192 numbers on the H100 (70.0% of peak), and why it's the weakest kernel on the MI300X (57.7%).
- Why nontemporal loads help. No hardware counters were measured on the MI300X or the H100.
- Why `fp8_quant` v1 is slower than v0 on the L4 at 16384 tokens.

Next: the TPU phase, starting with `residual_add` in Pallas. Charts for each optimization step are still to be drawn from the CSVs.
