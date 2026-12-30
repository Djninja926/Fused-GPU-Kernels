# CUDA and HIP Kernels

Winter break 2026-27 project. By mid-January 2027: know how to write and optimize CUDA and HIP kernels, and have a finished, public kernel project to put on a resume for NVIDIA and AMD. By the end of January: the same kernels redesigned for Google TPUs, for a Google version of that resume. On the side, land one starter PR each in NVIDIA Dynamo and llm-d.

This is the near-term plan. The long-term plan (multi-GPU kernels inside vLLM, then Dynamo, llm-d and TARDIS) lives in the separate "Kernels for Distributed Inference" repo (`docs/PLAN.md`) and comes after this.

| | Track 1: Kernel project (main) | Track 2: Starter PRs (side) |
| --- | --- | --- |
| Goal | Learn kernel optimization; finished resume project | One merged or reviewed PR each in Dynamo and llm-d |
| Time | About 85% of the break | A few hours a week |
| Where | This repo (public) | Forks of ai-dynamo/dynamo and llm-d |
| Hardware | Rented GPUs on vast.ai (NVIDIA); an AMD MI300X provider; Colab or Google Cloud TPUs (see Hardware) | None, or whatever the issue needs |
| Languages | CUDA C++, HIP, JAX Pallas (TPU), Python for tests and benchmarks | Mostly Rust and Python (Dynamo), mostly Go (llm-d); check each repo |

---

## Track 1: LLM inference kernels, CUDA to HIP to TPU

### What gets built

Four small kernels that run between the big matmuls in every transformer layer. Together they are the single-GPU core of the two long-term kernels in "Kernels for Distributed Inference".

| Kernel | What it does | Connects to |
| --- | --- | --- |
| Residual add | `out = x + residual` | Tensor Parallelism kernel (local part) |
| RMSNorm | Normalize each token's hidden vector; needs a parallel reduction per row | Tensor Parallelism kernel (local part) |
| FP8 quantize | Convert BF16 to FP8 (E4M3) with a per-tensor scale, for the next matmul | Tensor Parallelism kernel (fused quant variant) |
| Paged KV cache write | Scatter each token's K and V into fixed-size blocks through a slot mapping, like vLLM's `reshape_and_cache` | Distributed KV Caching kernel (local part) |

Then: **fuse residual add + RMSNorm + FP8 quantize into one kernel.**

### Worked example: why fusion matters

4096 tokens, hidden size 8192, BF16 (2 bytes). One tensor is 4096 x 8192 x 2 bytes = 64 MiB.

**Unfused, three kernels:**

| Kernel | Reads | Writes |
| --- | --- | --- |
| Residual add | x, residual: 128 MiB | new residual: 64 MiB |
| RMSNorm | new residual: 64 MiB | normed BF16: 64 MiB |
| FP8 quantize | normed BF16: 64 MiB | FP8 output: 32 MiB |
| **Total** | **256 MiB** | **160 MiB** |

That's 416 MiB of memory traffic.

**Fused, one kernel:** read x and residual (128 MiB), write the new residual (64 MiB, needed by the next layer) and the FP8 output (32 MiB). That's 224 MiB total.

All of these kernels are memory-bound, so time is roughly proportional to bytes moved. Fusion can be at most about 416 / 224 = **1.86x** faster. On an H100 SXM (about 3.35 TB/s peak), 224 MiB takes at least about 70 microseconds. How close a kernel gets to that floor is the scoreboard.

### Steps

Each kernel lives in one file and is **overwritten** as it improves. Git history keeps every version: one commit per optimization step, tagged, with its benchmark result logged (see "How progress is recorded").

1. **v0 naive:** all four kernels, one thread per element, run back to back. Correctness checked against the PyTorch reference.
2. **Measure:** time each kernel, compute achieved bandwidth (bytes moved / time) and % of peak.
3. **Optimize each kernel, one change at a time, profiling with Nsight Compute:**
   - Vectorized 128-bit loads and stores
   - Better thread-to-data mapping (one block or one warp per row)
   - Warp-shuffle reductions for RMSNorm, then shared memory across warps
   - Grid size and occupancy tuning
   - For the KV cache write: coalescing writes into paged blocks
4. **Fuse** residual add + RMSNorm + FP8 quantize.
5. **Port to HIP** by hand in `kernels/rocm`, then re-tune on AMD: 64-wide wavefronts vs 32-wide warps, LDS (shared memory) differences, MI300X memory system (about 5.3 TB/s peak, plus a 256 MB Infinity Cache).
6. **Compare** against PyTorch eager, `torch.compile`, and vLLM's production kernels (`fused_add_rms_norm_static_fp8_quant`, `reshape_and_cache_flash`). Report honestly: getting within 10-20% of a production kernel is a strong result.
7. **Redesign for TPU** in JAX Pallas, once steps 1 to 6 are done. See "TPU phase" below.

### TPU phase (Google)

The TPU version is written in **Pallas**, JAX's language for custom TPU kernels. vLLM's TPU backends use Pallas for their own hand-tuned kernels (attention, MoE, quantized matmul), so it is the TPU counterpart of what this project does in CUDA.

**This is a redesign, not a translation.** PyTorch can convert the `.cu` files to HIP. Nothing converts them to TPU code, because the hardware works differently:

| | GPU (CUDA, HIP) | TPU (Pallas) |
| --- | --- | --- |
| Who does the work | Thousands of threads in blocks | One or two cores per chip, stepping through the grid mostly in order |
| Unit of compute | A warp of 32 threads, or a wavefront of 64 | A 2D vector register, 8 x 128 values of 32 bits |
| Fast memory | Caches fill automatically; shared memory is managed by you | VMEM (128 MiB on v5e); data must be copied in from HBM before any math |
| Main way to go faster | Coalesced and vectorized access, occupancy, thread mapping | Block size, and overlapping copies with compute (pipelining) |

**Worked example, residual add on 7 x 2056.** In CUDA, 57 blocks of 256 threads cover the 14,392 elements, and a bounds check handles the leftovers. A Pallas kernel instead copies 2D tiles of `x` and `residual` into VMEM, adds them, and copies the result out. The last two tile dimensions must be multiples of 8 and 128, or equal the full array dimension. Neither 7 nor 2056 (16 x 128 + 8) is such a multiple, so here the tile has to span the full array or the input has to be padded. Same math, different edge case.

**Bandwidth floor.** The fused kernel's 224 MiB takes at least about 287 microseconds on a TPU v5e (819 GB/s), against about 70 on an H100. Score by % of each chip's own peak, not by raw time.

**Kernels, in order:**

1. `residual_add`: learn `pl.kernel`, `BlockSpec`, `emit_pipeline`. First blocking copies, then pipelined, to measure what overlap is worth.
2. `rmsnorm`: a row reduction over vector registers instead of warps.
3. `fp8_quant`: FP8 is not in Pallas TPU's documented dtype list, so expect to build the E4M3 bits as `uint8` with integer operations. Check against JAX's own `float8_e4m3fn` conversion.
4. `fused_add_rmsnorm_quant`: the main result.
5. Stretch, `kv_cache_write`: writing single slots clashes with tile alignment and VMEM's 4 KiB access size, so this needs its own design. Write your own first, then read `ragged_kv_cache_update` in vLLM's tpu-inference.

**Baseline.** Plain JAX under `jax.jit`. The XLA compiler already fuses simple chains like add + norm + quantize, so matching it is a realistic goal and beating it is not guaranteed. If XLA wins, report that and explain why.

**TPU measurement rules:**

- There are no CUDA-style events. Time from the host with `block_until_ready()`, after a warm-up call that covers compilation, and run enough repeats inside one jitted call that dispatch overhead is small. Check against an XProf trace.
- Record the TPU type and the JAX and libtpu versions with every result.
- XProf's fine-grained kernel counters need TPU 7x (Ironwood) or newer. On v5e and v6e, use normal traces.

**Google stretch:** a starter PR to vLLM's TPU backend (`vllm-project/tpu-inference` or `vllm-torchtpu`). The October 2026 vllm-torchtpu announcement says contributors can apply for free TPU time.

### How progress is recorded

Because files are overwritten, the history lives in git and in the results log:

1. After each optimization step, run the tests, then the benchmark with a label, e.g. `--label rmsnorm-v2-warp-reduce`.
2. The benchmark appends one row per measurement to `results/<gpu>/results.csv`, with the git commit, label, GPU, shape, time, bandwidth and % of peak.
3. Commit the kernel change and the new results together, and tag the commit (`rmsnorm-v2`).
4. Write one or two lines in `docs/LEARNING.md` on what the change did and why.

To look at an old version: `git show rmsnorm-v1:kernels/cuda/rmsnorm.cu`. The charts at the end are drawn from the CSV, so every step stays visible.

### Measurement rules

- Warm up before timing; report the median of many runs.
- Use GPU-side timing (CUDA or HIP events), not CPU wall clock.
- Clear the GPU cache between runs (the benchmark does this), or results above the cache size will be inflated. This matters most on MI300X with its large Infinity Cache.
- Sweep realistic shapes: tokens 1 to 16384, hidden sizes 4096 and 8192.
- Record GPU model, driver, CUDA or ROCm version with every result (the benchmark does this).
- Report null and negative results plainly. Never round up a speedup.

### Deliverables

- [ ] Public repo with all kernels, tests and benchmarks; tags for every optimization step
- [ ] Charts: achieved bandwidth vs token count for each step, on an NVIDIA GPU and MI300X
- [ ] README write-up: what each optimization did and why, what transferred between NVIDIA and AMD and what didn't
- [ ] TPU: Pallas versions of residual add, RMSNorm, FP8 quantize and the fused kernel, with tests and results against `jax.jit`
- [ ] TPU: write-up of what changed between the GPU and TPU designs, with a % of peak chart across NVIDIA, AMD and Google
- [ ] Resume lines with real numbers: NVIDIA and AMD after week 4, Google after week 6

### Schedule (about 6 weeks: 4 for GPUs, 2 for TPU)

| Week | Focus |
| --- | --- |
| 1 | CUDA basics up to a working reduction kernel; v0 of all four kernels passing tests; first benchmark run |
| 2 | Optimize each kernel with Nsight Compute; log what each change did |
| 3 | Fuse add + norm + quant; finish the KV cache kernel; start the HIP port |
| 4 | Tune on AMD; final benchmarks and charts; write-up; clean up the repo |
| 5 | Pallas basics; TPU residual add and RMSNorm; TPU tests and benchmark |
| 6 | TPU FP8 quantize and fused kernel; XProf tuning; three-vendor write-up |

The GPU project is complete on its own after week 4. If weeks 1 to 4 run late, the TPU phase moves back; it does not cut into the HIP port.

**Stretch:** a 2-GPU all-reduce fused with RMSNorm. This leads straight into the long-term Tensor Parallelism kernel.

### Learning resources

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) (memory hierarchy, warps, shared memory)
- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) (coalescing, occupancy)
- *Programming Massively Parallel Processors* (Hwu, Kirk, El Hajj): reduction and memory chapters
- [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/latest/) (porting from CUDA, wavefront differences)
- vLLM's kernels in `csrc/` (layernorm and cache kernels) as real-world references, read after writing your own version
- TPU phase: [Pallas TPU quickstart](https://docs.jax.dev/en/latest/pallas/tpu/quickstart.html), [Writing TPU kernels with Pallas](https://docs.jax.dev/en/latest/pallas/tpu/details.html), [TPU pipelining](https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html), [TPU hardware reference](https://docs.jax.dev/en/latest/pallas/tpu/hardware.html), [XProf kernel profiling](https://openxla.org/xprof/kernel-profiling)

---

## Track 2: Starter PRs to Dynamo and llm-d

1. Set up each repo's dev environment and get its tests running.
2. Look for issues labeled `good first issue` or `help wanted`. Docs fixes, tests and small bug fixes all count.
3. Comment on the issue before starting so nobody duplicates the work.
4. Keep the PR small, follow the contributing guide, and follow each repo's policy on AI-assisted contributions.
5. Ask in the Dynamo and llm-d Slacks if stuck.

- [ ] Dynamo: issue picked
- [ ] Dynamo: PR opened
- [ ] llm-d: issue picked
- [ ] llm-d: PR opened

---

## Hardware

**NVIDIA: vast.ai.**
- Done 2026-12-30: the final NVIDIA numbers come from a rented H100 SXM, with the Colab L4 as the development GPU. Keep the GPU name with every result, since peak bandwidth differs a lot between cards.
- vast.ai instances are Docker containers. Pick a PyTorch image with the CUDA toolkit (`nvcc`) included.
- **Check profiling on day one.** Nsight Compute needs access to GPU performance counters, which the host controls. Run `ncu` on a tiny kernel right after renting. If it fails with `ERR_NVGPUCTRPERM`, that host has counters locked: switch hosts. Event timing still works either way.
- Stop or destroy instances when not in use; storage on stopped instances may still bill.

**AMD MI300X: likely not vast.ai.** MI300X availability on vast.ai is unreliable. Options: AMD Developer Cloud, RunPod, Hot Aisle or Vultr. Only needed from week 3, so book it then.

**Google TPU: Colab first.** Only needed from week 5.
- Colab offers TPUs for free, but the type varies and is not guaranteed. Third-party guides report a single v5e chip on the free tier; check what you get with `pltpu.get_tpu_info()`.
- Peak HBM bandwidth per chip, from Google's docs: v5e 819 GB/s (16 GB), v6e 1638 GB/s (32 GB).
- If Colab is not enough, rent one v5e chip on Google Cloud. Third-party guides list about $1.20 per chip-hour; check Google's pricing page first, and delete the TPU when done.
- Correctness can be checked without a TPU, through Pallas interpret mode on a CPU.

**On any GPU machine:** clone this repo to a path without spaces or `&` (e.g. `~/Fused-GPU-Kernels`), and run Claude Code inside `tmux`.
