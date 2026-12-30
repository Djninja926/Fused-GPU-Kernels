#include "common.h"

// Contract
//   out[i] = x[i] + residual[i]       for every element
//   x, residual: BF16, same shape [num_tokens, hidden], contiguous
//   out:         BF16, same shape, preallocated by the wrapper
//   Loads and stores groups of 8 BF16 numbers (16 bytes), so the number of elements must be a multiple of 8.

__global__ void residual_add_kernel(__hip_bfloat16* out, const __hip_bfloat16* x, const __hip_bfloat16* residual, int num_groups) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; // thread index: this thread handles groups 2i and 2i + 1
  uint4* out_groups = reinterpret_cast<uint4*>(out);
  const uint4* x_groups = reinterpret_cast<const uint4*>(x);
  const uint4* residual_groups = reinterpret_cast<const uint4*>(residual);
  for (int j = 2 * i; j <= 2 * i + 1 && j < num_groups; j++) { // j is a group index
    uint4 out_group;
    uint4 x_group = x_groups[j];
    uint4 residual_group = residual_groups[j];

    __hip_bfloat16* out_nums = reinterpret_cast<__hip_bfloat16*>(&out_group);
    __hip_bfloat16* x_nums = reinterpret_cast<__hip_bfloat16*>(&x_group);
    __hip_bfloat16* residual_nums = reinterpret_cast<__hip_bfloat16*>(&residual_group);

    for (int k = 0; k < 8; k++) {
      float result = __bfloat162float(x_nums[k]) + __bfloat162float(residual_nums[k]); // x_value + residual_value
      out_nums[k] = __float2bfloat16(result); // repack the result
    }
    out_groups[j] = out_group;
  }
}

torch::Tensor residual_add(const torch::Tensor& x, const torch::Tensor& residual) {
  CHECK_INPUT(x);
  CHECK_INPUT(residual);
  CHECK_DTYPE(x, at::kBFloat16);
  CHECK_DTYPE(residual, at::kBFloat16);
  TORCH_CHECK(x.numel() % 8 == 0, "the number of elements must be a multiple of 8");
  TORCH_CHECK(x.sizes() == residual.sizes(), "x and residual must have the same shape");

  const at::cuda::OptionalCUDAGuard guard(x.device());
  hipStream_t stream = at::cuda::getCurrentCUDAStream();
  auto out = torch::empty_like(x);

  // Kernel Launch
  int num_groups = x.numel() / 8; // groups of 8 numbers
  int threads_per_block = 256; // 64 threads per wavefront -> 4 wavefronts per block
  int num_blocks = (num_groups + 2 * threads_per_block - 1) / (2 * threads_per_block); // 2 groups per thread
  residual_add_kernel<<<num_blocks, threads_per_block, 0, stream>>>(reinterpret_cast<__hip_bfloat16*>(out.data_ptr<at::BFloat16>()), reinterpret_cast<const __hip_bfloat16*>(x.data_ptr<at::BFloat16>()), reinterpret_cast<const __hip_bfloat16*>(residual.data_ptr<at::BFloat16>()), num_groups);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return out;
}
