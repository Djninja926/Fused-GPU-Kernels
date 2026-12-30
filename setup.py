"""Builds the kernels as a PyTorch extension: cuda_hip_kernels._C.

On a CUDA build of PyTorch this compiles kernels/cuda/*.cu with nvcc. On a ROCm
build it compiles kernels/rocm/*.hip with hipcc. kernels/tpu is plain Python and
is not part of this build.

Build:  pip install -e . --no-build-isolation
Faster: set TORCH_CUDA_ARCH_LIST (e.g. "9.0" for H100, "8.9" for RTX 4090)
        or PYTORCH_ROCM_ARCH="gfx942" for MI300X before building.
"""

from setuptools import setup
import torch
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

IS_ROCM = torch.version.hip is not None

KERNELS = ["residual_add", "rmsnorm", "fp8_quant", "kv_cache_write", "fused_add_rmsnorm_quant"]
folder, ext = ("rocm", "hip") if IS_ROCM else ("cuda", "cu")
sources = ["kernels/bindings.cpp"] + [f"kernels/{folder}/{k}.{ext}" for k in KERNELS]

# The "nvcc" key is passed to hipcc on ROCm builds.
gpu_flags = ["-O3"]
if not IS_ROCM:
    # Keeps source line info in the binary so Nsight Compute can map
    # metrics back to lines of your kernel. No effect on speed.
    gpu_flags.append("-lineinfo")

setup(
    name="cuda_hip_kernels",
    version="0.1.0",
    packages=["cuda_hip_kernels"],
    ext_modules=[
        CUDAExtension(
            name="cuda_hip_kernels._C",
            sources=sources,
            extra_compile_args={"cxx": ["-O3"], "nvcc": gpu_flags},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
