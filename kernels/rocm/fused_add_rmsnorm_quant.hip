#include "common.h"

// Contract (one kernel doing what residual_add -> rmsnorm -> fp8_quant do in three)
//   residual[t][j] = x[t][j] + residual[t][j]           (written back in place)
//   rms            = sqrt( (1/H) * sum_j residual[t][j]^2 + eps )
//   out[t][j]      = fp8( clamp( residual[t][j] / rms * weight[j] / scale, -FP8_MAX, FP8_MAX ) )
//   x:        BF16 [num_tokens, H]
//   residual: BF16 [num_tokens, H], updated in place (the next layer needs it)
//   weight:   BF16 [H]
//   scale:    FP32, one element
//   out:      FP8 E4M3 FNUZ [num_tokens, H], FP8_MAX = 240, as in fp8_quant.hip
//
//   Rounding note: the sum should be rounded to BF16 before the norm, exactly
//   like the unfused chain, so results match the reference.
//   Loads and stores groups of 8 numbers, so H must be a multiple of 8.

__global__ void fused_add_rmsnorm_quant_kernel(uint8_t* out, const __hip_bfloat16* x, __hip_bfloat16* residual, const __hip_bfloat16* weight, const float* scale, int hidden, float eps) {
  const int wavefront_size = 64;
  __shared__ float partial_sums[16]; // one slot per wavefront, more than enough for the largest block (512 threads = 8 wavefronts)
  int num_groups = hidden / 8;
  int row_start = blockIdx.x * num_groups;
  float inverse_scale = 1.0f / scale[0];

  uint2* out_groups = reinterpret_cast<uint2*>(out);
  const uint4* x_groups = reinterpret_cast<const uint4*>(x);
  uint4* residual_groups = reinterpret_cast<uint4*>(residual);
  const uint4* weight_groups = reinterpret_cast<const uint4*>(weight);

  // add x to the residual, save it, and add up its squares
  float partial = 0;
  for (int j = threadIdx.x; j < num_groups; j += blockDim.x) { // j is a group index: start at the thread index, jump by the block size
    uint4 x_group = load_nontemporal(&x_groups[row_start + j]);
    uint4 residual_group = residual_groups[row_start + j];
    const __hip_bfloat16* x_nums = reinterpret_cast<const __hip_bfloat16*>(&x_group);
    __hip_bfloat16* residual_nums = reinterpret_cast<__hip_bfloat16*>(&residual_group);
    for (int k = 0; k < 8; k++) {
      __hip_bfloat16 value = x_nums[k] + residual_nums[k];
      residual_nums[k] = value;
      partial += __bfloat162float(value) * __bfloat162float(value);
    }
    residual_groups[row_start + j] = residual_group;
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

  // normalize the new residual and convert it to FP8
  for (int j = threadIdx.x; j < num_groups; j += blockDim.x) { // j is a group index: start at the thread index, jump by the block size
    uint2 out_group;
    uint4 residual_group = load_nontemporal(&residual_groups[row_start + j]);
    uint4 weight_group = weight_groups[j];
    uint8_t* out_nums = reinterpret_cast<uint8_t*>(&out_group);
    __hip_bfloat16* residual_nums = reinterpret_cast<__hip_bfloat16*>(&residual_group);
    __hip_bfloat16* weight_nums = reinterpret_cast<__hip_bfloat16*>(&weight_group);

    for (int k = 0; k < 8; k++) {
      out_nums[k] = __hip_cvt_float_to_fp8((__bfloat162float(residual_nums[k]) * inverse_rms) * __bfloat162float(weight_nums[k]) * inverse_scale, __HIP_SATFINITE, __HIP_E4M3_FNUZ);
    }
    out_groups[row_start + j] = out_group;
  }
}

torch::Tensor fused_add_rmsnorm_quant(const torch::Tensor& x, torch::Tensor& residual, const torch::Tensor& weight, const torch::Tensor& scale, double eps, at::ScalarType out_dtype) {
  CHECK_INPUT(x);
  CHECK_INPUT(residual);
  CHECK_INPUT(weight);
  CHECK_INPUT(scale);
  CHECK_DTYPE(x, at::kBFloat16);
  CHECK_DTYPE(residual, at::kBFloat16);
  CHECK_DTYPE(weight, at::kBFloat16);
  CHECK_DTYPE(scale, at::kFloat);
  TORCH_CHECK(x.dim() == 2 && x.sizes() == residual.sizes(), "x and residual must be [num_tokens, hidden]");
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == x.size(1), "weight must be [hidden]");
  TORCH_CHECK(scale.numel() == 1, "scale must have one element");
  TORCH_CHECK(out_dtype == at::kFloat8_e4m3fnuz, "out_dtype must be float8_e4m3fnuz");

  const at::cuda::OptionalCUDAGuard guard(x.device());
  hipStream_t stream = at::cuda::getCurrentCUDAStream();
  auto out = torch::empty(x.sizes(), x.options().dtype(out_dtype));

  // Kernel Launch
  const int64_t num_tokens = x.size(0);
  const int64_t hidden = x.size(1);
  int threads_per_block = std::min<int64_t>((hidden / 8 + 63) / 64 * 64, 512); // one thread per group, in whole wavefronts

  TORCH_CHECK(hidden % 8 == 0, "hidden must be a multiple of 8");
  fused_add_rmsnorm_quant_kernel<<<num_tokens, threads_per_block, 0, stream>>>(reinterpret_cast<uint8_t*>(out.data_ptr()), reinterpret_cast<const __hip_bfloat16*>(x.data_ptr<at::BFloat16>()), reinterpret_cast<__hip_bfloat16*>(residual.data_ptr<at::BFloat16>()), reinterpret_cast<const __hip_bfloat16*>(weight.data_ptr<at::BFloat16>()), scale.data_ptr<float>(), hidden, eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return out;
}
