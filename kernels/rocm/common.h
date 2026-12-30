#pragma once

// Shared includes and input checks for the HIP host wrappers. NVIDIA version: ../cuda/common.h
// Kernels themselves should use raw pointers and plain types, not torch types.

#include <torch/extension.h>
// PyTorch renames its headers for ROCm but keeps its at::cuda:: and C10_CUDA_ names,
// so the wrappers still use those. Checked against the converter in PyTorch 2.14.1.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>  // __hip_bfloat16
#include <hip/hip_fp8.h>   // __hip_cvt_float_to_fp8

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be on the GPU")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_DTYPE(x, t) TORCH_CHECK((x).scalar_type() == (t), #x " has the wrong dtype")
#define CHECK_INPUT(x) \
  CHECK_CUDA(x);       \
  CHECK_CONTIGUOUS(x)

// Placeholder until the kernel is written. Tests treat this message as "not implemented".
#define NOT_IMPLEMENTED(name) TORCH_CHECK(false, name ": not implemented yet")
