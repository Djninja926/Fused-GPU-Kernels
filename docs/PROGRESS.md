# Progress log

Newest entry at the bottom. Each entry: date, what was done, results (with numbers), problems, next steps.

## 2026-12-21: Repo created

**Done**

* Repo skeleton: build (`setup.py`), kernel stubs with contracts in `kernels/`, PyTorch references, tests, benchmark, docs.
* No kernels written yet. Every kernel raises "not implemented yet"; tests skip them.

**Next steps (in order)**

1. Push the repo to GitHub (public).
2. Week 1 learning: CUDA thread/block/grid model, global memory coalescing, a reduction kernel. Use the Programming Guide and PMPP.
3. Rent a cheap NVIDIA GPU on vast.ai. Clone, build, run `pytest tests -q` (all skipped), and check that `ncu` works on that host.
4. Write v0 `residual\_add` (one thread per element). Make its tests pass. Run the benchmark with `--label residual\_add-v0-naive`. Commit, tag `residual\_add-v0`.
5. Same for `rmsnorm` v0, `fp8\_quant` v0, `kv\_cache\_write` v0.
6. Run `python bench/bench.py --kernel all --label v0-baseline --compile` for the first full picture.

## 2026-12-21: Residual add v0 learning checklist

* Reviewed the wrapper, PyTorch reference and tests. The 4 token counts and 4 hidden sizes give 16 cases that require exact agreement with PyTorch.
* The kernel and launch are still unwritten. No GPU tests or benchmarks ran on the laptop.
* Next, trace a small example by hand, including a partially used block. Then write `residual_add` v0, verify all 16 cases on NVIDIA and record the baseline.

## 2026-12-27: Google TPU phase added to the plan

**Done**

* Added a TPU phase (JAX Pallas) after HIP, targeting weeks 5 and 6. Updated `AGENTS.md`, the plan, `DECISIONS.md` and the README. Nothing for TPU is built yet.
* Renamed the GitHub repo from `gpu-kernels` to `Fused-GPU-Kernels`. The Python package name is unchanged.
* Checked current docs first: the kernel API is now `jax.pallas` with `pl.kernel`, and FP8 is not in Pallas TPU's documented dtype list.

**Results**

* None. No kernels are written, and nothing has run on a GPU or TPU.

**Problems**

* Schedule: week 1 of the plan ends with all four v0 kernels still to write.

**Next steps (in order)**

1. Learn what `residual_add` needs: thread/block/grid indexing, coalescing, launch syntax, BF16 conversion.
2. Write `residual_add` v0 (kernel and launch) on the laptop.
3. Rent an RTX 4090 on vast.ai. Build, run `pytest tests -q`, and check that `ncu` works on that host.
4. Pass all 16 `residual_add` cases, benchmark with `--label residual_add-v0-naive`, commit, tag `residual_add-v0`.
5. Learn reductions, then `rmsnorm` v0. Then `fp8_quant` v0 and `kv_cache_write` v0.
6. Run `python bench/bench.py --kernel all --label v0-baseline --compile`.
7. Later, in order: optimize, fuse, port to HIP, then TPU.

## 2026-12-29: All four v0 kernels written, one folder per vendor

**Done**

* Wrote `residual_add`, `rmsnorm` and `fp8_quant` v0. Wrote `kv_cache_write` v0, which passed review but has not been compiled or run yet.
* Added a small-value RMSNorm test that catches `eps` outside the square root.
* Split `kernels/` into `cuda`, `rocm` and `tpu`. The ROCm and TPU files are stubs with contracts and no kernels.
* Added a JAX reference and tests for the TPU kernels.

**Results**

* Colab, PyTorch 2.14.1, CUDA 13.0: 49 tests passed (16 residual add, 17 RMSNorm, 16 FP8). Correctness only, no benchmarks yet.
* TPU tests on a laptop CPU: 27 skipped with the stubs, 27 passed with the reference standing in for the kernels. Deliberately wrong kernels failed.

**Problems**

* The CUDA files have not been rebuilt since the move. The ROCm stubs have never been compiled.

**Next steps (in order)**

1. Run all tests on Colab, which checks `kv_cache_write` v0 and the new folder layout.
2. Rent an RTX 4090, check `ncu`, run `python bench/bench.py --kernel all --label v0-baseline --compile`, tag the v0 kernels.
3. Optimize one kernel at a time, then write the fused kernel.

## 2026-12-30: v0 baseline measured

**Done**

* All four v0 kernels pass on Colab: 52 passed. This also confirms that the CUDA files build from `kernels/cuda`.
* Ran the v0 baseline on an NVIDIA L4 (`results/NVIDIA_L4/results.csv`) and confirmed that `ncu` works on Colab.

**Results** (16384 tokens; hidden size 8192, except the KV write, which has 1024 numbers per token)

| Kernel | Time (us) | % of 300 GB/s peak | PyTorch eager (us) |
| --- | --- | --- | --- |
| `residual_add` | 3463 | 77.5 | 3405 |
| `rmsnorm` | 2279 | 78.5 | 22753 |
| `fp8_quant` | 1645 | 81.6 | 15409 |
| `kv_cache_write` | 631 | 71.0 | 1394 |

* PyTorch eager runs RMSNorm and FP8 as several separate operations, so those gaps are not a fair measure of kernel quality. `torch.compile` has not been measured yet.
* `residual_add` is slower than PyTorch at 128 tokens (38.9 vs 34.8 us at hidden 8192).
* RMSNorm with 1 token at hidden 8192 takes 31.7 us, against 6.1 us for `residual_add`. Doubling the hidden size from 4096 adds 12.3 us, so most of the time grows with the loop length rather than being fixed cost.

**Next steps (in order)**

1. `rmsnorm-v1`: load and store 8 BF16 numbers at a time.
2. Continue optimizing one change at a time, then write the fused kernel.

## 2026-12-30: RMSNorm v1

**Done**

* `rmsnorm-v1`: loads and stores 8 BF16 numbers at a time. Passes on Colab (52 passed), tagged.
* The benchmark now labels these kernels `mine` instead of `ours`. Existing rows in `results.csv` were renamed to match; no measurements changed.

**Results** (NVIDIA L4, hidden size 8192)

* 1 token: 31.7 to 10.2 us (3.10x). 128 tokens: 44.0 to 22.5 us (1.95x). 16384 tokens: no real change. Full table in `docs/LEARNING.md`.

**Next steps (in order)**

1. `residual_add-v1`: the same change. It is slower than PyTorch at 128 tokens (38.9 vs 34.8 us at hidden 8192).
2. Then `fp8_quant` and `kv_cache_write`, one at a time.
3. Come back to RMSNorm with a warp-shuffle reduction, then write the fused kernel.

## 2026-12-30: Residual add v1

**Done**

* `residual_add-v1`: loads and stores 8 BF16 numbers at a time. Passes on Colab (52 passed), tagged.

**Results** (NVIDIA L4)

* 128 tokens: 38.9 to 34.8 us at hidden 8192 (1.11x), 23.6 to 20.5 us at hidden 4096 (1.15x). No clear change at other sizes.
* Now within 1% of PyTorch at every size. v0 was slower at 128 tokens.

**Next steps (in order)**

1. `fp8_quant-v1`: load 8 BF16 numbers (16 bytes), store 8 FP8 numbers (8 bytes).
2. `kv_cache_write-v1`: the same change.
3. Come back to RMSNorm with a warp-shuffle reduction, then write the fused kernel.

## 2026-12-30: FP8 quantize v1

**Done**

* `fp8_quant-v1`: loads 8 BF16 numbers and stores 8 FP8 numbers at a time. Passes on Colab (52 passed), tagged.

**Results** (NVIDIA L4, hidden size 8192)

* 128 tokens: 25.6 to 21.5 us (1.19x). 2048 tokens: 251.9 to 231.4 us (1.08x).
* Slower at large sizes: 16384 tokens went from 1645 to 1739 us (5.7% more time).

**Problems**

* The slowdown at large sizes is confirmed by three repeat runs of each version (6.0% more time at 16384 tokens) but still unexplained. Keeping v1, because it is faster up to 4096 tokens.

**Next steps (in order)**

1. Test and benchmark `kv_cache_write-v1` (copies 8 BF16 numbers at a time).
2. Try other block sizes for `fp8_quant` and `kv_cache_write`, and look for the cause of the FP8 slowdown.
3. Come back to RMSNorm with a warp-shuffle reduction, then write the fused kernel.

## 2026-12-30: KV cache write v1

**Done**

* `kv_cache_write-v1`: copies 8 BF16 numbers at a time. Passes on Colab (52 passed), tagged. All four kernels now use bigger loads.

**Results** (NVIDIA L4, 1024 numbers per token)

* 1 token: 8.2 to 5.1 us (1.60x). 512 tokens: 33.8 to 23.6 us (1.43x). 16384 tokens: 631 to 614 us (1.02x).

**Next steps (in order)**

1. Measure 64, 128, 256 and 512 threads per block for `kv_cache_write` and `fp8_quant`, then pick a block size for each.
2. RMSNorm with a warp-shuffle reduction.
3. Write the fused kernel.

## 2026-12-30: Block size test

**Done**

* Measured `kv_cache_write` and `fp8_quant` with 64, 128, 256 and 512 threads per block.

**Results** (NVIDIA L4)

* Almost no difference. Keeping 256 threads per block. Worth repeating on the H100.
* The `fp8_quant` v1 slowdown at 16384 tokens stays at every block size, so its cause is still unknown.

**Next steps (in order)**

1. `rmsnorm-v2`: warp-shuffle reduction.
2. Write the fused kernel.

## 2026-12-30: RMSNorm v2

**Done**

* `rmsnorm` v2: warp-shuffle reduction. 52 tests passed and 16 skipped on Colab. Tagged `rmsnorm-v2`.

**Results** (NVIDIA L4)

* Mostly no change. 128 tokens x 8192: 22.5 to 20.5 us (1.10x). 1 token and 16384 tokens: the same as v1.

**Next steps (in order)**

1. Write the fused kernel.
2. Profile the kernels with `ncu` on Colab.

## 2026-12-30: Fused kernel

**Done**

* `fused_add_rmsnorm_quant` v0. All 68 tests passed on Colab, none skipped, so every CUDA kernel is now written. Tagged `fused_add_rmsnorm_quant-v0`.
* The fused benchmark now also times my three separate kernels in a row (`mine unfused`).

**Results** (NVIDIA L4, 8192 numbers per token)

* 16384 tokens: 7450 to 3994 us (1.86x), 78.4% of peak. 512 tokens: 1.12x. 1 token: 1.18x.

**Next steps (in order)**

1. Measure the `torch.compile` baseline and the fused kernel's memory traffic with `ncu`.
2. Start the HIP port with `residual_add`.

## 2026-12-30: Fused kernel against torch.compile

**Done**

* Timed `torch.compile` on the fused chain, and counted memory traffic with `ncu`.

**Results** (NVIDIA L4, 8192 numbers per token)

* Large inputs: a tie with `torch.compile` (within 1%). 1 token: `torch.compile` is 1.57x faster (7.2 against 11.3 us). 128 tokens: 1.11x faster.
* The fused kernel moves 1.81x fewer bytes than the three separate kernels.

**Next steps (in order)**

1. Fused kernel v1: close the gap on small inputs, starting with more threads per block.
2. Start the HIP port with `residual_add`.

## 2026-12-30: Fused kernel v1

**Done**

* `fused_add_rmsnorm_quant` v1: 1024 threads per block. 68 tests passed on Colab. Tagged `fused_add_rmsnorm_quant-v1`.
* Fixed the `torch.compile` baseline in `bench/bench.py`: each shape is now compiled from a clean state.

**Results** (NVIDIA L4)

* 8192 numbers per token: 1.37x faster at 1 token, 1.40x at 16 tokens, no real change from 2048 tokens up.
* 4096 numbers per token: 1.14x faster at 1 token, but slower at 512 tokens (0.91x).

**Next steps (in order)**

1. Rerun the `torch.compile` comparison with the fixed benchmark.
2. Write the HIP version of `residual_add`.

## 2026-12-30: Fair comparison with torch.compile

**Done**

* Reran the fused benchmark with the fixed `torch.compile` baseline.

**Results** (NVIDIA L4)

* 512 tokens and up: a tie with `torch.compile` (within 5%). Up to 128 tokens: `torch.compile` is 1 to 2 us faster.
* The earlier apparent win at 8192 numbers per token came from the benchmark flaw, not from the kernel.

**Still missing for the NVIDIA resume entry**

* H100 results.
* A comparison with vLLM. It ships the same fused kernel (`fused_add_rms_norm_static_fp8_quant`) and `reshape_and_cache`.

**Next steps (in order)**

1. Add vLLM's kernels to the benchmark and try it on Colab.
2. Rent an H100 for the final NVIDIA numbers.
3. Write the HIP version of `residual_add`.

## 2026-12-30: vLLM comparison added to the benchmark

**Done**

* `bench/bench.py --vllm` also times vLLM 0.36.0's fused kernel and KV cache write (`cuda_hip_kernels/vllm_baseline.py`).
* 19 new tests check that vLLM's kernels and mine give the same results. They are skipped when vLLM is not installed.

**Results**

* None yet. The calls were only checked against vLLM's operator signatures on a CPU. Nothing has run on a GPU.

**Next steps (in order)**

1. Run the tests and the comparison on Colab.
2. Rent an H100 for the final NVIDIA numbers.
3. Write the HIP version of `residual_add`.

## 2026-12-30: Comparison with vLLM

**Done**

* Compared my fused kernel and KV cache write with vLLM 0.36.0 on Colab. 87 tests passed, 1 skipped.

**Results** (NVIDIA L4)

* Fused kernel: from 9% faster to 7% slower than vLLM, and within 2% from 2048 tokens up.
* KV cache write: 12% faster at 512 tokens, within about 1% from 2048 tokens up.
* The worst case (512 tokens x 4096) comes very likely from using 1024 threads per block for a row of only 512 groups.

**Next steps (in order)**

1. Fused kernel v2: choose the block size at launch.
2. Rent an H100 for the final NVIDIA numbers.
3. Write the HIP version of `residual_add`.

## 2026-12-30: Fused kernel v2 written

**Done**

* `fused_add_rmsnorm_quant` v2: the block size now depends on the row length. One thread per group of 8 numbers, rounded up to whole warps, 1024 at most. Rows of 4096 numbers get 512 threads instead of 1024. Rows of 8192 still get 1024.

**Results**

* None yet. Not compiled or run on a GPU.

**Next steps (in order)**

1. Test and benchmark v2 on Colab, then tag it.
2. Rent an H100 for the final NVIDIA numbers.
3. Write the HIP version of `residual_add`.

## 2026-12-30: Fused kernel v2 measured

**Done**

* Ran v2 on Colab. 87 tests passed, 1 skipped. Tagged `fused_add_rmsnorm_quant-v2`.

**Results** (NVIDIA L4)

* Mostly a null result. 512 tokens x 4096 went from 78.8 to 80.9 us (v1) to 77.8 to 78.8 us (v2). The goal was about 73.7 us, so v2 is still 4 to 7% slower than vLLM at that size.
* No size got slower beyond the variation between runs. Rows of 8192 numbers did not change, as expected.

**Problems**

* Idle threads were not the main cause of the slow spot. 256 threads per block is faster there, and the reason is not known yet.

**Next steps (in order)**

1. Rent an H100 for the final NVIDIA numbers, and compare block sizes there before changing the kernel again.
2. Write the HIP version of `residual_add`.

## 2026-12-30: README results, start of the HIP port

**Done**

* Rented an H100, but the host blocked `ncu`, so I deleted it before running any benchmark. Decided the L4 results are the final NVIDIA results.
* README now has the L4 results, with a chart drawn by `bench/plot.py` from `results.csv`.

**Next steps (in order)**

1. Write the HIP version of `residual_add`.
2. Write the other four HIP kernels, then rent an MI300X to test them.

## 2026-12-30: First HIP kernel written

**Done**

* Wrote the HIP version of `residual_add`, with the same algorithm as CUDA v1 and 256 threads per block (4 wavefronts of 64).

**Results**

* None yet. Reviewed by reading only. Not compiled or run on an AMD GPU.

**Next steps (in order)**

1. Write the HIP version of `rmsnorm`, with the shuffle changed for 64-thread wavefronts.
2. Write the other three HIP kernels, then rent an MI300X to test them all.

## 2026-12-30: HIP RMSNorm written

**Done**

* Wrote the HIP version of `rmsnorm`, based on CUDA v2. Changed for the MI300X: wavefronts of 64 threads, 6 swap steps instead of 5, a 64-bit shuffle mask, and 4 partial sums per block instead of 8.

**Results**

* None yet. Reviewed by reading only. Not compiled or run on an AMD GPU.

**Next steps (in order)**

1. Write the HIP version of `fp8_quant`, which uses a different FP8 type on the MI300X.
2. Write `kv_cache_write` and the fused kernel in HIP, then rent an MI300X to test them all.

## 2026-12-30: HIP FP8 quantize written

**Done**

* Wrote the HIP version of `fp8_quant`, with the same algorithm as CUDA v1. It uses the MI300X's own FP8 format (`float8_e4m3fnuz`, largest number 240) and rejects any other output type.

**Results**

* None yet. Reviewed by reading only. Not compiled or run on an AMD GPU.

**Next steps (in order)**

1. Write `kv_cache_write` in HIP.
2. Write the fused kernel in HIP, then rent an MI300X to test all five.

## 2026-12-30: HIP KV cache write written

**Done**

* Wrote the HIP version of `kv_cache_write`, with the same algorithm as CUDA v1. Only the type names changed, because the kernel copies numbers without doing any math.

**Results**

* None yet. Reviewed by reading only. Not compiled or run on an AMD GPU.

**Next steps (in order)**

1. Write the fused kernel in HIP.
2. Rent an MI300X to test and benchmark all five.

## 2026-12-30: All five HIP kernels written

**Done**

* Wrote the fused kernel in HIP, based on CUDA v2. Changed for the MI300X: 64-thread wavefronts, 16 partial sums, the FNUZ format, and a block size rounded up to whole wavefronts of 64 instead of warps of 32.

**Results**

* None yet. All five HIP kernels were reviewed by reading only. None has been compiled or run on an AMD GPU.

**Next steps (in order)**

1. Compile the HIP kernels, and fix any build errors.
2. Rent an MI300X to test and benchmark all five.

## 2026-12-30: H100 results

**Done**

* Tested and benchmarked all five CUDA kernels on a rented H100 SXM: v0, v1 and the latest versions, three fused block sizes, `torch.compile` and vLLM 0.36.0.
* Moved the README to the H100 results and kept the L4 results as a second section.

**Results**

* 87 tests passed, 1 skipped.
* Fused kernel at 16384 tokens and 8192 numbers per token: 315.0 us, 89.0% of peak. That is 1.96x faster than the three separate kernels, 11.9x faster than PyTorch eager, 1.03x faster than vLLM and 1.02x faster than `torch.compile`.
* `torch.compile` is faster than the fused kernel up to 2048 tokens, and faster than `rmsnorm` at every size.

**Problems**

* The host blocked `ncu`, so there are no H100 memory traffic numbers.
* `rmsnorm` with rows of 8192 numbers reaches only 70.0% of peak. Cause not known.
* The HIP kernels still have not compiled. The Colab build stopped at a missing ROCm header package (`thrust/complex.h`), before reaching the kernel code.

**Next steps (in order)**

1. Compile and test the HIP kernels, on an MI300X or on Colab (compile only).
2. Benchmark all five on the MI300X.

## 2026-12-30: HIP kernels tested on an MI300X

**Done**

* Built and tested all five HIP kernels on a rented MI300X, and ran the full benchmark three times.

**Results**

* 68 tests passed, 19 skipped (they need vLLM, which was not installed).
* Fused kernel at 16384 tokens and 8192 numbers per token: 356.9 us, 49.7% of peak. That is 1.65x faster than the three separate kernels and 7.47x faster than PyTorch eager.

**Problems**

* Every kernel is far from peak bandwidth (47 to 63% at best), and PyTorch's own add beats `residual_add` from 512 tokens up.

**Next steps (in order)**

1. Try block sizes from 64 to 1024 threads.
2. Compare with vLLM's AMD build.
3. Use the results to write v1 of the HIP kernels.

## 2026-12-30: Block sizes and vLLM on the MI300X

**Done**

* Timed all five HIP kernels with 64, 128, 256, 512 and 1024 threads per block. All tests passed at every size.
* Tested and benchmarked against vLLM 0.36.0's AMD build.
* Fixed the FP8 comparison in the tests. On AMD's FP8 format, zero is code 0 and the closest negative number is code 129, so a difference of one step was reported as 129.

**Results**

* Block size is not what holds the kernels back. It only matters for `rmsnorm` and the fused kernel, where 512 threads is best for large inputs with 8192 numbers per token.
* vLLM's fused kernel takes 3 to 14% less time than mine. The KV cache kernels are close.

**Problems**

* 86 passed, 1 failed, 1 skipped with vLLM loaded. The failure (`test_vllm_fused_matches_mine[8192-1000]`) fits the FP8 comparison mistake above, but the fixed test has not run on the MI300X yet.

**Next steps (in order)**

1. `residual_add` v1: 16 numbers per thread instead of 8.
2. Fused v1: at most 512 threads per block, and multiply by 1/rms and 1/scale instead of dividing.
3. Rerun the tests. If the changes help, use them in `fp8_quant` and `rmsnorm`.

## 2026-12-30: HIP v1 for three kernels

**Done**

* Wrote, tested and benchmarked v1 of `residual_add`, `rmsnorm` and the fused kernel on the MI300X.
* Added rows of 4104 numbers to the tests.

**Results**

* 107 tests passed, 1 skipped, including the vLLM comparison that failed before the FP8 comparison was fixed.
* At 16384 tokens and 8192 numbers per token: fused 356.9 to 317.6 us (1.12x faster than v0, 1.05x faster than vLLM), `rmsnorm` 212.0 to 178.1 us (1.19x faster).

**Problems**

* `residual_add` v1 is slower than v0: 361.8 against 243.2 us.

**Next steps (in order)**

1. `residual_add` v2: jump by the block size instead of taking neighbouring groups, and load both groups first, then add, then store. If it does not beat v0, go back to v0.
2. `fp8_quant` v1: multiply by 1/scale instead of dividing.
3. Measure the fused kernel against the best separate kernels, then add the AMD results to the README.

## 2026-12-30: HIP residual_add v2 and fp8_quant v1

**Done**

* Wrote, tested and benchmarked `residual_add` v2 and `fp8_quant` v1 on the MI300X. An agent made the last fixes to `residual_add` v2 at my request (range checks and the second group's sum).

**Results**

* 107 tests passed, 1 skipped.
* `residual_add` v2: 251.3 us at 16384 tokens and 8192 numbers per token. Faster than v1 (361.8 us), slightly slower than v0 (243.2 us).
* `fp8_quant` v1: up to 1.08x faster than v0 at medium sizes, about the same at 16384 tokens.

**Next steps (in order)**

1. `residual_add` v3: v2 with PyTorch's "nontemporal" loads. If it does not beat v0, go back to v0.
2. If it helps, use the same loads in the other HIP kernels.
3. Add the AMD results to the README.

## 2026-12-30: HIP residual_add v3

**Done**

* Wrote, tested and benchmarked `residual_add` v3 (nontemporal loads), and timed v0 with and without the new loads for comparison.

**Results**

* 107 tests passed, 1 skipped.
* `residual_add` v3 is up to 1.61x faster than v0 and ties PyTorch's own add. It stays, so there is no return to v0.

**Next steps (in order)**

1. Use the same loads in `fp8_quant`, `kv_cache_write`, `rmsnorm` and the fused kernel, only for data that is not read again soon.
2. Add the AMD results to the README and wrap up the AMD phase.

## 2026-12-30: Nontemporal loads everywhere, AMD phase done

**Done**

* Wrote, tested and benchmarked `fp8_quant` v2, `kv_cache_write` v1, `rmsnorm` v2 and `fused_add_rmsnorm_quant` v2 on the MI300X, all with nontemporal loads.
* Tried the same loads on data that is read twice (labels `rocm-ntall-run1` to `run3`). Not kept, see `docs/DECISIONS.md`.
* Added the AMD results, a chart and a "Moving from NVIDIA to AMD" section to the README.

**Results** (16384 tokens, 8192 numbers per token)

* 107 tests passed, 1 skipped.
* Fused v2: 282.1 us, 1.84x faster than the three separate kernels, 9.4x faster than PyTorch eager, 1.26x faster than `torch.compile` and 1.18x faster than vLLM 0.36.0.
* `kv_cache_write` v1: 38.3 us, 1.40x faster than vLLM 0.36.0.

**Problems**

* No hardware counters were measured on the MI300X, so there is no memory traffic number for AMD and no proof of why the new loads help.
* `rmsnorm` is still the weakest kernel, at 57.7% of peak.

**Next steps (in order)**

1. Delete the rented MI300X.
2. Start the TPU phase with `residual_add` in JAX Pallas.
