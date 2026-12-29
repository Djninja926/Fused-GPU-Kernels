#include "common.h"

// Contract (static per-tensor scale)
//   out[i] = fp8( clamp( x[i] / scale, -FP8_MAX, FP8_MAX ) )
//   x:     BF16 [num_tokens, hidden], contiguous
//   scale: FP32 tensor with one element
//   out:   FP8 E4M3, same shape. The dtype comes from the caller:
//            NVIDIA (and MI350+): torch.float8_e4m3fn,   FP8_MAX = 448
//            MI300X (gfx942):     torch.float8_e4m3fnuz, FP8_MAX = 240
//   Round to nearest. Keep the ROCm differences behind #ifdef USE_ROCM.

__global__ void fp8_quant_kernel(uint8_t* out, const __nv_bfloat16* x, const float* scale, int size) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size) {
    out[i] = __nv_cvt_float_to_fp8(__bfloat162float(x[i]) / scale[0], __NV_SATFINITE, __NV_E4M3);
  }
}

torch::Tensor fp8_quant(const torch::Tensor& x, const torch::Tensor& scale, at::ScalarType out_dtype) {
  CHECK_INPUT(x);
  CHECK_INPUT(scale);
  CHECK_DTYPE(x, at::kBFloat16);
  CHECK_DTYPE(scale, at::kFloat);
  TORCH_CHECK(scale.numel() == 1, "scale must have one element");
  TORCH_CHECK(out_dtype == at::kFloat8_e4m3fn || out_dtype == at::kFloat8_e4m3fnuz, "out_dtype must be float8_e4m3fn or float8_e4m3fnuz");

  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto out = torch::empty(x.sizes(), x.options().dtype(out_dtype));

  // FP8 output pointer as raw bytes: reinterpret_cast<uint8_t*>(out.data_ptr())

  // Kernel Launch
  int size = x.numel();
  int threads_per_block = 256;
  int num_blocks = (size + threads_per_block - 1) / threads_per_block;
  fp8_quant_kernel<<<num_blocks, threads_per_block, 0, stream>>>(reinterpret_cast<uint8_t*>(out.data_ptr()), reinterpret_cast<__nv_bfloat16*>(x.data_ptr<at::BFloat16>()), scale.data_ptr<float>(), size);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return out;
}
