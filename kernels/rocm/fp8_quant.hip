#include "common.h"

// Contract (static per-tensor scale)
//   out[i] = fp8( clamp( x[i] / scale, -FP8_MAX, FP8_MAX ) )
//   x:     BF16 [num_tokens, hidden], contiguous
//   scale: FP32 tensor with one element
//   out:   FP8 E4M3 FNUZ (torch.float8_e4m3fnuz), same shape, FP8_MAX = 240
//   Round to nearest. For MI300X (gfx942) only: newer AMD GPUs use float8_e4m3fn (FP8_MAX = 448) instead.
//   Loads 8 BF16 numbers (16 bytes) and stores 8 FP8 numbers (8 bytes) at a time, so the number of elements must be a multiple of 8.

__global__ void fp8_quant_kernel(uint8_t* out, const __hip_bfloat16* x, const float* scale, int num_groups) {
  float inverse_scale = 1.0f / scale[0];
  int i = blockIdx.x * blockDim.x + threadIdx.x; // group index, one group per thread
  uint2* out_groups = reinterpret_cast<uint2*>(out);
  const uint4* x_groups = reinterpret_cast<const uint4*>(x);

  if (i < num_groups) {
    uint2 out_group;
    uint4 x_group = load_nontemporal(&x_groups[i]);

    uint8_t* out_nums = reinterpret_cast<uint8_t*>(&out_group);
    __hip_bfloat16* x_nums = reinterpret_cast<__hip_bfloat16*>(&x_group);

    for (int k = 0; k < 8; k++) {
      out_nums[k] = __hip_cvt_float_to_fp8(__bfloat162float(x_nums[k]) * inverse_scale, __HIP_SATFINITE, __HIP_E4M3_FNUZ);
    }
    out_groups[i] = out_group;
  }
}

torch::Tensor fp8_quant(const torch::Tensor& x, const torch::Tensor& scale, at::ScalarType out_dtype) {
  CHECK_INPUT(x);
  CHECK_INPUT(scale);
  CHECK_DTYPE(x, at::kBFloat16);
  CHECK_DTYPE(scale, at::kFloat);
  TORCH_CHECK(x.numel() % 8 == 0, "the number of elements must be a multiple of 8");
  TORCH_CHECK(scale.numel() == 1, "scale must have one element");
  TORCH_CHECK(out_dtype == at::kFloat8_e4m3fnuz, "out_dtype must be float8_e4m3fnuz");

  const at::cuda::OptionalCUDAGuard guard(x.device());
  hipStream_t stream = at::cuda::getCurrentCUDAStream();
  auto out = torch::empty(x.sizes(), x.options().dtype(out_dtype));

  // Kernel Launch
  int num_groups = x.numel() / 8; // groups of 8 numbers
  int threads_per_block = 256;
  int num_blocks = (num_groups + threads_per_block - 1) / threads_per_block;
  fp8_quant_kernel<<<num_blocks, threads_per_block, 0, stream>>>(reinterpret_cast<uint8_t*>(out.data_ptr()), reinterpret_cast<__hip_bfloat16*>(x.data_ptr<at::BFloat16>()), scale.data_ptr<float>(), num_groups);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return out;
}
