# Decisions

Newest at the bottom.

## 2026-12-21: Project setup

This is a winter break project, separate from my long-term distributed inference plan (in the "Kernels for Distributed Inference" repo). The kernels are the single-GPU core of the two I want to write there, Tensor Parallelism and Distributed KV Caching. It's a standalone public repo because that's easier to build, test and show than a vLLM fork.

It's a PyTorch C++ extension. PyTorch gives me a reference in a few lines, GPU event timing and tensor allocation, and vLLM does it the same way. Plain CMake would mean writing every reference, conversion check and timing loop by hand. The kernels take raw pointers and plain types, so they could move to CMake later.

Each kernel is one file that gets overwritten. Old versions live in git, with a tag per optimization step and a benchmark row in `results/<gpu>/results.csv`. Files named v0, v1 and so on would clutter the code.

I write every kernel body and launch configuration. AI agents explain, review and build what's around the kernels (`AGENTS.md`). The one exception is noted under `residual_add` v2 in `LEARNING.md`.

## 2026-12-27: TPU after HIP

I'll redesign the kernels for Google TPUs in JAX Pallas once CUDA and HIP are done. HIP reuses the CUDA code, while a TPU shares neither the code nor the thread model, so it goes last. vLLM's TPU backends use Pallas for their own hand-tuned kernels.

Other options:

- Plain JAX with `jax.jit`: the XLA compiler does the optimizing, so it's the baseline instead.
- PyTorch on TPU: custom kernels there are written in Pallas anyway.
- INT8 instead of FP8: better supported in Pallas, but FP8 keeps results comparable across vendors. I'll reconsider if building the bits as `uint8` is too slow.

XLA already fuses simple chains, so my kernels may only match `jax.jit` or lose to it. I'll report that either way.

The PyTorch extension can't build for TPU, so the TPU kernels get their own reference, tests and benchmark, with the same CSV columns where they apply.

## 2026-12-29: One folder per vendor

`kernels/cuda`, `kernels/rocm` and `kernels/tpu` each have their own file per kernel. The first idea was to let PyTorch convert the `.cu` files to HIP, with `#ifdef USE_ROCM` for differences. Writing the HIP versions myself teaches me HIP, and each file can be tuned for its own hardware. The downside is that shared fixes have to be made twice.

In the KV cache code the cache's fixed-size chunks are called pages (vLLM calls them blocks), so "block" always means a thread block.

## 2026-12-30: Develop on the L4, final numbers on the H100

Colab's L4 allows `ncu`, which was the main reason to rent a card for development. It's a low-power card, so its best settings had to be checked again on an H100.

After the first H100 host blocked `ncu`, I planned to use the L4 numbers as the final ones. A later H100 run went through, and its higher bandwidth shows differences the L4 hides, so the README leads with it. Every comparison ran on the same GPU as my kernels. The H100 has no memory traffic numbers, so the 1.81x reduction has to be labeled as measured on the L4.

## 2026-12-30: Comparing with vLLM

The fused kernel is compared with `fused_add_rms_norm_static_fp8_quant` and the KV cache write with `reshape_and_cache_flash`, which do the same work on the same data layout. Plain `reshape_and_cache` stores the cache differently. Only vLLM's compiled library is loaded, and `pip install --no-deps` keeps the installed PyTorch, so everything runs on one version.

The numbers only describe vLLM 0.36.0. One small difference remains: vLLM rounds the normalized value to BF16 before quantizing, and mine doesn't.

## 2026-12-30: Nontemporal loads only for data that isn't read again

On the MI300X, the first pass of `rmsnorm` and the first `residual` load of the fused kernel keep normal loads. Using nontemporal loads there too makes small and medium inputs up to 1.20x faster but the largest one 13 to 16% slower (16384 x 8192), and the large inputs are the ones I lead with. Choosing by input size could get both, but needs more tuning on a rented GPU.
