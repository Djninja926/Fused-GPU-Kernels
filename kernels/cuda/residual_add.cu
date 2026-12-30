#include "common.h"

// Contract
//   out[i] = x[i] + residual[i]       for every element
//   x, residual: BF16, same shape [num_tokens, hidden], contiguous
//   out:         BF16, same shape, preallocated by the wrapper
//   Loads and stores groups of 8 BF16 numbers (16 bytes), so the number of elements must be a multiple of 8.

__global__ void residual_add_kernel(__nv_bfloat16* out, const __nv_bfloat16* x, const __nv_bfloat16* residual, int num_groups) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; // group index, one group per thread
  uint4* out_groups = reinterpret_cast<uint4*>(out);
  const uint4* x_groups = reinterpret_cast<const uint4*>(x);
  const uint4* residual_groups = reinterpret_cast<const uint4*>(residual);
  if (i < num_groups) {
    uint4 out_group;
    uint4 x_group = x_groups[i];
    uint4 residual_group = residual_groups[i];

    __nv_bfloat16* out_nums = reinterpret_cast<__nv_bfloat16*>(&out_group);
    __nv_bfloat16* x_nums = reinterpret_cast<__nv_bfloat16*>(&x_group);
    __nv_bfloat16* residual_nums = reinterpret_cast<__nv_bfloat16*>(&residual_group);

    for (int k = 0; k < 8; k++) {
      float result = __bfloat162float(x_nums[k]) + __bfloat162float(residual_nums[k]); // x_value + residual_value
      out_nums[k] = __float2bfloat16(result); // repack the result
    }
    out_groups[i] = out_group;
  }
}

torch::Tensor residual_add(const torch::Tensor& x, const torch::Tensor& residual) { // This is the CPU/Launch code
  CHECK_INPUT(x);
  CHECK_INPUT(residual);
  CHECK_DTYPE(x, at::kBFloat16);
  CHECK_DTYPE(residual, at::kBFloat16);
  TORCH_CHECK(x.numel() % 8 == 0, "the number of elements must be a multiple of 8");
  TORCH_CHECK(x.sizes() == residual.sizes(), "x and residual must have the same shape");

  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto out = torch::empty_like(x);

  // Kernel Launch
  int num_groups = x.numel() / 8; // groups of 8 numbers
  int threads_per_block = 256; // 32 threads per warp -> 8 warps per block
  int num_blocks = (num_groups + threads_per_block - 1) / threads_per_block;
  residual_add_kernel<<<num_blocks, threads_per_block, 0, stream>>>(reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()), reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>()), num_groups);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return out;
}
