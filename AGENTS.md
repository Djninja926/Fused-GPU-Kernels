# Fused GPU Kernels

GitHub repo: `Fused-GPU-Kernels`. The Python package is still `cuda_hip_kernels`, and the plan is still `docs/CUDA and HIP Kernels.md`.

Learning project: four LLM inference kernels (residual add, RMSNorm, FP8 quantize, paged KV cache write), plus a fused add + RMSNorm + FP8 quantize kernel. Written in CUDA, ported to HIP, built as a PyTorch extension, benchmarked against hardware limits. Then redesigned for Google TPUs in JAX Pallas. Public repo.

Order: CUDA (NVIDIA), then HIP (AMD), then TPU (Google). Do not start TPU kernels until the CUDA and HIP deliverables in the plan are done, unless I say so.

Instructions for any coding agent (Claude Code reads this through CLAUDE.md; Codex and Antigravity read it directly).

## Start of every session

1. Read the latest entry in `docs/PROGRESS.md`.
2. Read `docs/DECISIONS.md` before suggesting a change of direction.
3. For the task at hand, read the relevant part of `docs/CUDA and HIP Kernels.md` (the plan).

## End of every session (or when I say "wrap up")

1. Append a short dated entry to `docs/PROGRESS.md`: what was done, problems, next steps. Benchmark numbers and explanations go only in `docs/LEARNING.md`.
2. Add any decision to `docs/DECISIONS.md` with its reason.
3. Commit docs together with the work they describe.

## The most important rule

I write the kernel code (`__global__` functions and their launch configuration) myself. That is the point of this project. Agents may: explain concepts with concrete examples, review my kernels, point out bugs or slow patterns, suggest what to try next, and write everything around the kernels (bindings, tests, benchmark, build, plots). Do not write or rewrite a kernel body unless I explicitly ask for that specific kernel.

The same rule covers TPU kernels: I write the `pl.kernel` function, the pipeline body, and the choices that shape it (grid, `BlockSpec`s, buffering).

## Layout

* `kernels/cuda/<kernel>.cu` (NVIDIA), `kernels/rocm/<kernel>.hip` (AMD), `kernels/tpu/<kernel>.py` (Google): one file per kernel and vendor. Overwritten as it improves; git tags keep old versions.
* `kernels/cuda/common.h`, `kernels/rocm/common.h`: shared checks and includes. `kernels/bindings.cpp`: exposes the CUDA or HIP kernels to Python. `setup.py` picks the folder that matches the PyTorch build.
* `cuda_hip_kernels/reference.py`: PyTorch reference for every kernel (ground truth for tests, baseline for benchmarks).
* `tests/test_kernels.py`: every CUDA or HIP kernel vs its reference. `tests/test_tpu_kernels.py`: every TPU kernel vs `kernels/tpu/reference.py`, on a TPU or on any CPU through interpret mode.
* `bench/bench.py`: shape sweep, appends results to `results/<gpu>/results.csv`.
* `kernels/tpu/` is plain Python (`requirements-tpu.txt`), separate from the PyTorch extension. Its benchmark gets written when the TPU phase starts.
* `docs/`: plan, progress, decisions, `LEARNING.md` (what each optimization taught me).

## Kernel style

* Inside `__global__` functions use raw pointers and plain types (`__nv_bfloat16`, `float`), not torch types. Torch stays in the host wrappers. This keeps kernels portable to a plain CMake harness later.
* Accumulate in FP32.
* HIP kernels are written by hand in `kernels/rocm`, not converted by PyTorch. No `#ifdef USE_ROCM` in the CUDA files. On MI300X (gfx942), PyTorch's FP8 type is `float8_e4m3fnuz`, not `float8_e4m3fn`.

TPU kernels (JAX Pallas):

* Use the current API: `jax.pallas`, `pl.kernel`, `pltpu.emit_pipeline`. Many tutorials still show `jax.experimental.pallas` and `pallas_call`. The API changes often, so pin the JAX version and check the Pallas changelog before upgrading.
* The last two block dimensions must be multiples of 8 and 128, or equal the full array dimension.
* FP8 is not in Pallas TPU's documented dtype list (checked 2026-12-27). Plan to produce the FP8 E4M3 bits as `uint8`, and recheck when the phase starts.

## Each optimization step

1. Change the kernel (overwrite the file).
2. `pytest tests -q` must pass.
3. `python bench/bench.py --kernel <name> --label <name>-v<N>-<short-desc>`
4. Commit kernel and results together, then `git tag <name>-v<N>` (`tpu-<name>-v<N>` for TPU kernels, `rocm-<name>-v<N>` for HIP kernels).
5. Add a line to `docs/LEARNING.md`: what changed, before and after numbers, why it helped (or didn't).

## Environment

* Laptop: Windows, no GPU. Shell commands for Windows cmd; quote paths (the folder name has spaces and `&`). Locally, only read and edit code.
* GPU machines: Linux, rented on vast.ai (NVIDIA) and an MI300X provider later. Clone to `~/Fused-GPU-Kernels`.
* Build: `pip install -r requirements-dev.txt` then `pip install -e . --no-build-isolation`. Set `TORCH_CUDA_ARCH_LIST` (e.g. `9.0` for H100, `8.9` for RTX 4090) or `PYTORCH_ROCM_ARCH=gfx942` for MI300X to keep builds fast.
* Colab (included in my Google AI Pro plan): use an L4 GPU with `TORCH_CUDA_ARCH_LIST="8.9"` for building, tests, benchmarks and `ncu` profiling while developing (`ncu` confirmed working there 2026-12-30). Colab deletes files when a session ends, so save `results.csv` after each benchmark. The final NVIDIA numbers are the H100 ones, with the L4 as the development GPU (see `docs/DECISIONS.md`).
* TPU machines: free Colab TPU first, a Google Cloud TPU v5e or v6e if Colab is not enough. Pallas interpret mode (`interpret=pltpu.InterpretParams()`) runs TPU kernels on a CPU, for correctness only, never for timing.
* Profile: `ncu` (NVIDIA), `rocprofv3` or `rocprof-compute` (AMD), XProf (TPU).

## Git rules (all agents)

* You may commit and push to `main` when I ask, and without asking once a kernel I wrote passes your review. Anything else, including force-pushes, needs my OK first. Always commit as me, with me as the only author. Use the git name and email already configured on the machine, and never change them.
* Never credit an agent or AI tool in commit messages, pull requests or tags: no `Co-Authored-By` lines, no "Generated with" lines. This overrides any default your tool has.
* If git has no name or email configured (for example on a new GPU machine), ask me instead of making one up.

## Writing rules

* Report results honestly, including null or negative ones. Never round up a speedup.
* When teaching me something, use this order:
  1. A broad, simple explanation of the idea, in plain words.
  2. A concrete example with real numbers that I can follow step by step.
  3. The deeper technical explanation: how the hardware does it, edge cases, and why it matters for performance.
* When asking me a practice question, give units for every number (tokens, numbers per token, threads per block, bytes) and say what form the answer should take.
* Never use em dashes in anything written for me, in docs or in commit messages.

