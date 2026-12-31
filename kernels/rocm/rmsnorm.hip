#include "common.h"

// Contract (per row t, hidden size H)
//   rms        = sqrt( (1/H) * sum_j x[t][j]^2  + eps )
//   out[t][j]  = (x[t][j] / rms) * weight[j]
//   x:      BF16 [num_tokens, H], contiguous
//   weight: BF16 [H]
//   out:    BF16 [num_tokens, H], preallocated by the wrapper
//   Accumulate the sum of squares in FP32.
//   Loads and stores groups of 8 BF16 numbers (16 bytes), so H must be a multiple of 8.
__global__ void rmsnorm_kernel(__hip_bfloat16* out, const __hip_bfloat16* x, const __hip_bfloat16* weight, int hidden, float eps) {
  const int wavefront_size = 64;
  __shared__ float partial_sums[8]; // one slot per wavefront: 512 threads per block / 64
  int num_groups = hidden / 8;
  int row_start = blockIdx.x * num_groups;
  const uint4* x_groups = reinterpret_cast<const uint4*>(x);
  const uint4* weight_groups = reinterpret_cast<const uint4*>(weight);
  uint4* out_groups = reinterpret_cast<uint4*>(out);

  float partial = 0;
  for (int j = threadIdx.x; j < num_groups; j += blockDim.x) { // j is a group index: start at the thread index, jump by the block size
    uint4 x_group = x_groups[row_start + j];
    const __hip_bfloat16* x_nums = reinterpret_cast<const __hip_bfloat16*>(&x_group);
    for (int k = 0; k < 8; k++) {
      float value = __bfloat162float(x_nums[k]);
      partial += (value * value);
    }
  }

  // swap and add in pairs: afterwards all 64 threads hold their wavefront's sum
  for (int offset = wavefront_size / 2; offset > 0; offset /= 2) {
    partial += __shfl_xor_sync(0xffffffffffffffffULL, partial, offset);
  }

  // the first thread of each wavefront saves the wavefront's sum
  if (threadIdx.x % wavefront_size == 0) {
    partial_sums[threadIdx.x / wavefront_size] = partial;
  }
  __syncthreads();

  // thread 0 adds the wavefront sums and computes 1 / rms, so the loop below can multiply instead of divide
  __shared__ float inverse_rms;
  if (threadIdx.x == 0) {
    float total_sum = 0;
    for (int i = 0; i < blockDim.x / wavefront_size; i++) total_sum += partial_sums[i];
    inverse_rms = 1.0f / sqrtf(total_sum / hidden + eps);
  }
  __syncthreads(); // wait till inverse_rms is fully calculated

  for (int j = threadIdx.x; j < num_groups; j += blockDim.x) { // j is a group index: start at the thread index, jump by the block size
    uint4 out_group;
    uint4 x_group = load_nontemporal(&x_groups[row_start + j]);
    uint4 weight_group = weight_groups[j];
    __hip_bfloat16* out_nums = reinterpret_cast<__hip_bfloat16*>(&out_group);
    __hip_bfloat16* x_nums = reinterpret_cast<__hip_bfloat16*>(&x_group);
    __hip_bfloat16* weight_nums = reinterpret_cast<__hip_bfloat16*>(&weight_group);

    for (int k = 0; k < 8; k++) {
      out_nums[k] = __float2bfloat16((__bfloat162float(x_nums[k]) * inverse_rms) * __bfloat162float(weight_nums[k]));
    }
    out_groups[row_start + j] = out_group;
  }
}

torch::Tensor rmsnorm(const torch::Tensor& x, const torch::Tensor& weight, double eps) {
  CHECK_INPUT(x);
  CHECK_INPUT(weight);
  CHECK_DTYPE(x, at::kBFloat16);
  CHECK_DTYPE(weight, at::kBFloat16);
  TORCH_CHECK(x.dim() == 2, "x must be [num_tokens, hidden]");
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == x.size(1), "weight must be [hidden]");

  const at::cuda::OptionalCUDAGuard guard(x.device());
  hipStream_t stream = at::cuda::getCurrentCUDAStream();
  auto out = torch::empty_like(x);

  // Kernel Launch
  const int64_t num_tokens = x.size(0);
  const int64_t hidden = x.size(1);
  int threads_per_block = 512;

  TORCH_CHECK(hidden % 8 == 0, "hidden must be a multiple of 8");
  rmsnorm_kernel<<<num_tokens, threads_per_block, 0, stream>>>(reinterpret_cast<__hip_bfloat16*>(out.data_ptr<at::BFloat16>()), reinterpret_cast<const __hip_bfloat16*>(x.data_ptr<at::BFloat16>()), reinterpret_cast<const __hip_bfloat16*>(weight.data_ptr<at::BFloat16>()), hidden, eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return out;
}
