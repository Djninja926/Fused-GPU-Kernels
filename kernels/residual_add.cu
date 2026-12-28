#include "common.h"

// Contract
//   out[i] = x[i] + residual[i]       for every element
//   x, residual: BF16, same shape [num_tokens, hidden], contiguous
//   out:         BF16, same shape, preallocated by the wrapper
//
// Your kernel goes here (you write it):
//   __global__ void residual_add_kernel(...)

__global__ void residual_add_kernel(__nv_bfloat16* out, const __nv_bfloat16* x, const __nv_bfloat16* residual, int size) { // out arr, x arr, residual arr, size of arrays
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size) {
    float x_value = __bfloat162float(x[i]); // unpack float for x
    float residual_value = __bfloat162float(residual[i]); // unpack float for residual
    float result = x_value + residual_value;
    out[i] = __float2bfloat16(result); // repack the result
  }
}


torch::Tensor residual_add(const torch::Tensor& x, const torch::Tensor& residual) { // This is the CPU/Launch code
  CHECK_INPUT(x);
  CHECK_INPUT(residual);
  CHECK_DTYPE(x, at::kBFloat16);
  CHECK_DTYPE(residual, at::kBFloat16);
  TORCH_CHECK(x.sizes() == residual.sizes(), "x and residual must have the same shape");

  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto out = torch::empty_like(x);

  // Pointers for your kernel:
  //   reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>())
  //   reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>())
  // Launch on `stream`, then check errors with C10_CUDA_KERNEL_LAUNCH_CHECK().
  int size = x.numel();
  int threads_per_block = 256;
  int num_blocks = (size + threads_per_block - 1) / threads_per_block;
  residual_add_kernel<<<num_blocks, threads_per_block, 0, stream>>>(reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()), reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>()), size);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return out;
}
