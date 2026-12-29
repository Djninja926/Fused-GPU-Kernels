#include "common.h"

// Contract (per row t, hidden size H)
//   rms        = sqrt( (1/H) * sum_j x[t][j]^2  + eps )
//   out[t][j]  = (x[t][j] / rms) * weight[j]
//   x:      BF16 [num_tokens, H], contiguous
//   weight: BF16 [H]
//   out:    BF16 [num_tokens, H], preallocated by the wrapper
//   Accumulate the sum of squares in FP32.
//
__global__ void rmsnorm_kernel(__nv_bfloat16* out, const __nv_bfloat16* x, const __nv_bfloat16* weight, int hidden, float eps) {
  __shared__ float partial_sums[256];
  int row_start = blockIdx.x * hidden;

  float partial = 0;
  for (int j = threadIdx.x; j < hidden; j += blockDim.x) { // starts at thread index and jumps/shifts by block size until out of range of array
    float x_input = __bfloat162float(x[row_start + j]);
    partial += (x_input * x_input);
  }

  partial_sums[threadIdx.x] = partial;
  __syncthreads();

  // if thread 0 sum up the results
  __shared__ float rms;
  if (threadIdx.x == 0) {
    float total_sum = 0;
    for (int i = 0; i < blockDim.x; i++) total_sum += partial_sums[i];
    rms = sqrtf(total_sum / hidden + eps);
  }
  __syncthreads(); // wait till rms is fully calculated

  for (int j = threadIdx.x; j < hidden; j += blockDim.x) { // starts at thread index and jumps/shifts by block size until out of range of array
    out[row_start + j] = __float2bfloat16( (__bfloat162float(x[row_start + j]) / rms) * __bfloat162float(weight[j]));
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
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto out = torch::empty_like(x);

  // Kernel Launch
  const int64_t num_tokens = x.size(0);
  const int64_t hidden = x.size(1);
  int threads_per_block = 256;
  rmsnorm_kernel<<<num_tokens, threads_per_block, 0, stream>>>(reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()), reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()), hidden, eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return out;
}
