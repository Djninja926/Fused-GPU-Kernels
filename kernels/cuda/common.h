#pragma once

// Shared includes and input checks for the CUDA host wrappers. AMD version: ../rocm/common.h
// Kernels themselves should use raw pointers and plain types, not torch types.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>  // __nv_bfloat16
#include <cuda_fp8.h>   // __nv_cvt_float_to_fp8

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be on the GPU")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_DTYPE(x, t) TORCH_CHECK((x).scalar_type() == (t), #x " has the wrong dtype")
#define CHECK_INPUT(x) \
  CHECK_CUDA(x);       \
  CHECK_CONTIGUOUS(x)

// Placeholder until the kernel is written. Tests treat this message as "not implemented".
#define NOT_IMPLEMENTED(name) TORCH_CHECK(false, name ": not implemented yet")
