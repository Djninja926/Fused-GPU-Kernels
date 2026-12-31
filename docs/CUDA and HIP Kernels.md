# CUDA and HIP Kernels

Winter break 2026-27 plan. The CUDA and HIP kernels were due by mid-January 2027 and are done. The TPU versions are due by the end of January. On the side: one starter PR each to NVIDIA Dynamo and llm-d. The long-term plan (multi-GPU kernels in vLLM, then Dynamo, llm-d and TARDIS) is in the "Kernels for Distributed Inference" repo and comes after this.

## Why fusion helps

Take 4096 tokens with hidden size 8192 in BF16 (2 bytes). One tensor is 4096 x 8192 x 2 bytes = 64 MiB.

| Kernel | Reads | Writes |
| --- | --- | --- |
| Residual add | x, residual: 128 MiB | new residual: 64 MiB |
| RMSNorm | new residual: 64 MiB | normed BF16: 64 MiB |
| FP8 quantize | normed BF16: 64 MiB | FP8 output: 32 MiB |
| Total | 256 MiB | 160 MiB |

Run separately, that's 416 MiB. The fused kernel reads x and residual (128 MiB) and writes the new residual (64 MiB, needed by the next layer) and the FP8 output (32 MiB), 224 MiB in total. Time is roughly proportional to bytes moved, so fusing can be at most about 416 / 224 = 1.86x faster when the data has to come from memory every time. On an H100 SXM (about 3.35 TB/s), 224 MiB takes at least about 70 microseconds.

## TPU phase

| | GPU (CUDA, HIP) | TPU (Pallas) |
| --- | --- | --- |
| Who does the work | Thousands of threads in blocks | One or two cores per chip, stepping through the grid mostly in order |
| Unit of compute | A warp of 32 threads, or a wavefront of 64 | A 2D vector register, 8 x 128 values of 32 bits |
| Fast memory | Caches fill automatically; shared memory is managed by you | VMEM (128 MiB on v5e); data must be copied in from HBM before any math |
| Main way to go faster | Coalesced and vectorized access, occupancy, thread mapping | Block size, and overlapping copies with compute (pipelining) |

Example, residual add on 7 x 2056. In CUDA v0, 57 blocks of 256 threads cover the 14,392 elements and a bounds check handles the leftovers. A Pallas kernel copies 2D tiles of `x` and `residual` into VMEM, adds them and copies the result out. The last two tile dimensions must be multiples of 8 and 128, or equal the full array dimension. Neither 7 nor 2056 (16 x 128 + 8) is such a multiple, so the tile has to span the full array or the input has to be padded.

The fused kernel's 224 MiB takes at least about 287 microseconds on a TPU v5e (819 GB/s), so kernels are scored by share of each chip's own peak.

Kernels, in order:

1. `residual_add`: learn `pl.kernel`, `BlockSpec` and `emit_pipeline`. Blocking copies first, then pipelined, to measure what the overlap is worth.
2. `rmsnorm`: a row reduction over vector registers.
3. `fp8_quant`: FP8 is not in Pallas TPU's documented dtype list, so expect to build the E4M3 bits as `uint8` with integer operations. Check against JAX's own `float8_e4m3fn` conversion.
4. `fused_add_rmsnorm_quant`: the main result.
5. Stretch, `kv_cache_write`: writing single slots clashes with tile alignment and VMEM's 4 KiB access size, so it needs its own design. Write mine first, then read `ragged_kv_cache_update` in vLLM's tpu-inference.

The baseline is plain JAX under `jax.jit`. XLA already fuses chains like this one, so matching it is a realistic goal. If XLA wins, report that and explain why.

Another stretch goal is a starter PR to vLLM's TPU backend (`vllm-project/tpu-inference` or `vllm-torchtpu`). The October 2026 vllm-torchtpu announcement says contributors can apply for free TPU time.

## Measurement rules

- Warm up first and report the median of many runs.
- On GPUs, time with CUDA or HIP events and clear the cache between runs. This matters most on the MI300X with its 256 MB Infinity Cache.
- On TPUs there are no such events. Time from the host with `block_until_ready()` after a warm-up call that covers compilation, with enough repeats inside one jitted call that dispatch overhead is small. Check against an XProf trace. Its fine-grained kernel counters need TPU 7x (Ironwood) or newer, so use normal traces on v5e and v6e.
- Sweep 1 to 16384 tokens with hidden sizes 4096 and 8192.
- Record the chip and software versions (JAX and libtpu on TPU) with every result.
- Report null and negative results, and never round up a speedup.

To look at an old version: `git show rmsnorm-v1:kernels/cuda/rmsnorm.cu`.

## Still to do

- [ ] Charts of bandwidth against token count for each optimization step, on an NVIDIA GPU and the MI300X
- [ ] TPU: residual add, RMSNorm, FP8 quantize and the fused kernel, with tests and results against `jax.jit`
- [ ] TPU: write-up of what changed from the GPU designs, with a chart of share of peak across NVIDIA, AMD and Google
- [ ] Stretch: a 2-GPU all-reduce fused with RMSNorm
- [ ] Dynamo: issue picked
- [ ] Dynamo: PR opened
- [ ] llm-d: issue picked
- [ ] llm-d: PR opened

For the starter PRs: get the repo's tests running, pick a small issue labeled `good first issue` or `help wanted`, comment before starting, and follow the contributing guide and the policy on AI-assisted contributions. Ask in the project's Slack if stuck.

## Hardware notes

- vast.ai (NVIDIA): instances are Docker containers, so pick a PyTorch image with `nvcc`. Run `ncu` on a tiny kernel right after renting. `ERR_NVGPUCTRPERM` means the host has locked the counters. Event timing still works.
- MI300X: rarely on vast.ai. I used Hot Aisle; AMD Developer Cloud, RunPod and Vultr are other options.
- TPU: Colab first. The free type varies and is reportedly a single v5e; check with `pltpu.get_tpu_info()`. If that isn't enough, rent one v5e on Google Cloud (reportedly about $1.20 per chip-hour, check the pricing page).
- Peak bandwidth per chip, from Google's docs: v5e 819 GB/s (16 GB), v6e 1638 GB/s (32 GB).
- Delete rented machines when done. Stopped instances may still bill for storage.
- Clone to a path without spaces or `&`, like `~/Fused-GPU-Kernels`, and work inside `tmux`.

## References

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) and [Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- *Programming Massively Parallel Processors* (Hwu, Kirk, El Hajj), reduction and memory chapters
- [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/latest/)
- vLLM's `csrc/` (layernorm and cache kernels), read after writing my own version
- Pallas: [TPU quickstart](https://docs.jax.dev/en/latest/pallas/tpu/quickstart.html), [writing TPU kernels](https://docs.jax.dev/en/latest/pallas/tpu/details.html), [pipelining](https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html), [TPU hardware](https://docs.jax.dev/en/latest/pallas/tpu/hardware.html), [XProf kernel profiling](https://openxla.org/xprof/kernel-profiling)
