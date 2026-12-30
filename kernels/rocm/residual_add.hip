#include "common.h"

// Contract
//   out[i] = x[i] + residual[i]       for every element
//   x, residual: BF16, same shape [num_tokens, hidden], contiguous
//   out:         BF16, same shape, preallocated by the wrapper
//   Loads and stores groups of 8 BF16 numbers (16 bytes), so the number of elements must be a multiple of 8.

__global__ void residual_add_kernel(__hip_bfloat16* out, const __hip_bfloat16* x, const __hip_bfloat16* residual, int num_groups) {
  // each thread handles two groups, one block size apart, so neighbouring threads read neighbouring groups
  int first = blockIdx.x * 2 * blockDim.x + threadIdx.x;
  int second = first + blockDim.x;
  uint4* out_groups = reinterpret_cast<uint4*>(out);
  const uint4* x_groups = reinterpret_cast<const uint4*>(x);
  const uint4* residual_groups = reinterpret_cast<const uint4*>(residual);

  if (first < num_groups) {
    // load both groups before storing anything, so the thread does not wait for memory twice in a row
    uint4 out_group1;
    uint4 x_group1 = load_nontemporal(&x_groups[first]);
    uint4 residual_group1 = load_nontemporal(&residual_groups[first]);

    uint4 out_group2;
    uint4 x_group2 = {0, 0, 0, 0};
    uint4 residual_group2 = {0, 0, 0, 0};
    if (second < num_groups) { // in the last block, the second group may not exist
      x_group2 = load_nontemporal(&x_groups[second]);
      residual_group2 = load_nontemporal(&residual_groups[second]);
    }

    __hip_bfloat16* out_nums1 = reinterpret_cast<__hip_bfloat16*>(&out_group1);
    __hip_bfloat16* x_nums1 = reinterpret_cast<__hip_bfloat16*>(&x_group1);
    __hip_bfloat16* residual_nums1 = reinterpret_cast<__hip_bfloat16*>(&residual_group1);

    __hip_bfloat16* out_nums2 = reinterpret_cast<__hip_bfloat16*>(&out_group2);
    __hip_bfloat16* x_nums2 = reinterpret_cast<__hip_bfloat16*>(&x_group2);
    __hip_bfloat16* residual_nums2 = reinterpret_cast<__hip_bfloat16*>(&residual_group2);

    for (int k = 0; k < 8; k++) {
      float result1 = __bfloat162float(x_nums1[k]) + __bfloat162float(residual_nums1[k]); // x_value + residual_value
      float result2 = __bfloat162float(x_nums2[k]) + __bfloat162float(residual_nums2[k]);
      out_nums1[k] = __float2bfloat16(result1); // repack the result
      out_nums2[k] = __float2bfloat16(result2);
    }
    out_groups[first] = out_group1;
    if (second < num_groups) out_groups[second] = out_group2;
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
