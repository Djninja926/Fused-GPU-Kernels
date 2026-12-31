# Decisions

Newest at the bottom. Each entry: the decision, why, and what else was considered.

## 2026-12-21: Project setup

**Scope.** Winter break project separate from the long-term distributed inference plan (kept in the "Kernels for Distributed Inference" repo). Goal: learn to write optimized CUDA and HIP kernels and finish a public resume project for NVIDIA and AMD. Plan: `docs/CUDA and HIP Kernels.md`.

**Kernels.** Residual add, RMSNorm, FP8 quantize, paged KV cache write, then a fused add + RMSNorm + FP8 quantize. They are the single-GPU core of the two long-term kernels (Tensor Parallelism and Distributed KV Caching), so the work carries forward.

**Standalone public repo, not inside vLLM.** Easier to build, test and show; vLLM integration belongs to the long-term plan. Public from day one so the commit history shows progress.

**PyTorch C++/CUDA extension, not plain CMake.**
- Why: PyTorch gives a ground-truth reference in a few lines, GPU event timing, and tensor allocation for free. A ROCm build of PyTorch converts the same .cu sources to HIP, so the AMD port starts from working code. vLLM uses the same pattern.
- Considered: CMake with a C++ test and timing harness. More control and no Python layer, but every reference implementation, BF16/FP8 conversion check and timing loop would be hand-written, and the HIP build would need its own setup.
- Hedge: kernels use raw pointers and plain types, so they could move to a CMake harness later.

**One file per kernel, overwritten as it improves.** History lives in git: one commit and tag per optimization step, with its benchmark row (commit + label) appended to `results/<gpu>/results.csv`. Considered: a new file per version (v0, v1, ...). Rejected to keep the code clean; the CSV and tags keep the progression visible.

**Hardware.** NVIDIA GPUs rented on vast.ai: a cheaper card (RTX 4090/5090) for development, an H100 for final numbers. MI300X from another provider (vast.ai availability is unreliable), needed from week 3. Check that `ncu` can read performance counters on each new host.

**Agents.** `AGENTS.md` is the shared instruction file (Claude Code via `CLAUDE.md`, Codex and Antigravity directly). I write every kernel body and launch configuration; agents explain, review, and build everything around the kernels.

## 2026-12-27: Add a Google TPU phase after HIP

**What.** After the CUDA and HIP work, redesign the kernels for Google TPUs in JAX Pallas. Order: CUDA, HIP, TPU. Target: end of January 2027.

**Why.** It gives a resume line for Google next to the NVIDIA and AMD ones, and the same kernels on three kinds of hardware make a stronger write-up. Pallas is what vLLM's TPU backends use for their hand-tuned kernels, so the skill is used in practice.

**Why last.** CUDA teaches the memory-bound thinking that carries over, and HIP reuses the CUDA code directly. TPU reuses neither the code nor the thread model. The NVIDIA and AMD project must be finished on its own first.

**Considered.**
- Plain JAX with `jax.jit`: the XLA compiler does the optimizing, so it shows no kernel work. Used as the baseline instead.
- PyTorch on TPU: same issue, and custom kernels there are still written in Pallas.
- INT8 instead of FP8 on TPU: better supported in Pallas, but FP8 keeps results comparable across the three vendors. Reconsider if the `uint8` route turns out too slow.

**Separate `tpu/` folder.** The PyTorch CUDA/HIP extension cannot build for TPU, so the TPU kernels get their own reference, tests and benchmark. Results use the same CSV columns where they apply.

**Risk.** XLA already fuses simple element-wise chains, so the Pallas kernels may only match `jax.jit`, or lose to it. That gets reported either way.

## 2026-12-29: One folder per vendor

**What.** `kernels/cuda`, `kernels/rocm` and `kernels/tpu`, each with its own file per kernel. This replaces the 2026-12-21 idea of letting PyTorch convert the `.cu` files to HIP with `#ifdef USE_ROCM` for differences, and the 2026-12-27 plan for a top-level `tpu/` folder.

**Why.** I write the HIP versions myself, so the port teaches HIP and each file can be tuned for its own hardware (64-wide wavefronts, a different FP8 type) without `#ifdef`s.

**Cost.** Fixes to shared logic have to be made in both the CUDA and HIP files. The converted CUDA code is no longer a free starting point on AMD, though PyTorch's converter can still be run by hand to compare.

**Naming.** In the KV cache code, the cache's fixed-size chunks are called pages (vLLM calls them blocks), so "block" always means a thread block.

## 2026-12-30: Develop on the Colab L4, rent only for final numbers

**What.** Optimize on the Colab L4 instead of a rented RTX 4090. Rent an H100 on vast.ai for the final NVIDIA numbers.

**Why.** `ncu` can read the GPU counters on Colab, which was the main reason to rent. The L4 is already paid for, and its results are scored against its own peak (300 GB/s).

**Cost.** Colab sessions are temporary, so results must be saved each time. The L4 is a low-power card, so its best settings may not be the best ones on an H100. Re-check them there.

## 2026-12-30: How to compare with vLLM

**What.** Compare the fused kernel with vLLM's `fused_add_rms_norm_static_fp8_quant`, and the KV cache write with `reshape_and_cache_flash`. Load only vLLM's compiled library, installed with `pip install --no-deps vllm==0.36.0`.

**Why.** These two do the same work on the same data layout as mine. Plain `reshape_and_cache` stores the cache in a different layout, so it would not be a fair comparison. `--no-deps` keeps the installed PyTorch, so every implementation runs on the same version.

**Cost.** The vLLM version is pinned, so the numbers only describe vLLM 0.36.0. One small difference remains: vLLM rounds the normalized value to BF16 before quantizing, mine does not.

## 2026-12-30: The L4 results are the final NVIDIA results

**What.** Use the Colab L4 numbers in the README and on the resume. An H100 run is optional. This replaces the plan to rent an H100 for the final numbers.

**Why.** Every comparison (PyTorch, `torch.compile`, vLLM) ran on the same GPU, so it is fair on the L4 too. The first rented H100 host blocked `ncu`, and time is better spent on the HIP port.

**Cost.** No claims about HBM or data center GPUs. The best block sizes may differ on an H100. If I run one later, a host that blocks `ncu` is still fine for timing.

## 2026-12-30: The H100 results are the main NVIDIA results

**What.** Lead with the H100 numbers in the README and on the resume, and keep the L4 numbers as the development results. This replaces the decision above.

**Why.** The H100 run is finished, and its higher bandwidth shows differences between versions that the L4 hides. All comparisons (PyTorch, `torch.compile`, vLLM) ran on the same H100.

**Cost.** The host blocked `ncu`, so there are no memory traffic numbers for the H100. The 1.81x traffic reduction was measured on the L4 and must be labeled that way.

## 2026-12-30: Nontemporal loads only for data that is not read again

**What.** On AMD, the first pass of `rmsnorm` and the first `residual` load of the fused kernel keep normal loads. The AMD phase ends with these versions.

**Why.** Using the special loads there too makes small and medium inputs up to 1.20x faster, but the largest input 13 to 16% slower (16384 tokens, 8192 numbers per token). The large inputs are the ones the README leads with, and one simple rule is easier to explain.

**Cost.** Some speed is left behind at 512 to 8192 tokens. Choosing the load by input size could get both, but it needs more tuning on a rented GPU.
