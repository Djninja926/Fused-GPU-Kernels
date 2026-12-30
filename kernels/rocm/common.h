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

// Loads one group of 16 bytes and tells the cache that it will not be needed again soon
// (a "nontemporal" load). PyTorch 2.14 loads this way on the MI300X (MemoryAccess.cuh, load_vector).
// The compiler built-in does not accept uint4, so the bytes go through a plain vector type.
__device__ inline uint4 load_nontemporal(const uint4* address) {
  typedef int int4_vector __attribute__((__vector_size__(16)));
  int4_vector bytes = __builtin_nontemporal_load(reinterpret_cast<const int4_vector*>(address));
  uint4 group;
  __builtin_memcpy(&group, &bytes, sizeof(group));
  return group;
}

// Placeholder until the kernel is written. Tests treat this message as "not implemented".
#define NOT_IMPLEMENTED(name) TORCH_CHECK(false, name ": not implemented yet")
