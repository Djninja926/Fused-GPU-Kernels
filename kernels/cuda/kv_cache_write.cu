#include "common.h"

// Contract (paged KV cache write, like vLLM's reshape_and_cache, simple NHD layout)
//   For each token t with slot = slot_mapping[t]:
//     if slot < 0: skip (padding token)
//     page   = slot / page_size
//     offset = slot % page_size
//     key_cache[page][offset][h][d]   = key[t][h][d]
//     value_cache[page][offset][h][d] = value[t][h][d]
//   key, value:             BF16 [num_tokens, num_kv_heads, head_size], contiguous
//   key_cache, value_cache: BF16 [num_pages, page_size, num_kv_heads, head_size], written in place
//   slot_mapping:           INT64 [num_tokens]
__global__ void kv_cache_write_kernel(__nv_bfloat16* key_cache, __nv_bfloat16* value_cache, const __nv_bfloat16* key, const __nv_bfloat16* value, const int64_t* slot_mapping, int num_per_token) {
  int64_t blockIndx = blockIdx.x;
  int64_t row_start = blockIndx * num_per_token;
  for (int i = threadIdx.x; i < num_per_token; i += blockDim.x) {
    int64_t mapping = slot_mapping[blockIndx];
    if (mapping >= 0) {
      key_cache[mapping * num_per_token + i] = key[row_start + i];
      value_cache[mapping * num_per_token + i] = value[row_start + i];
    }
  }
}

void kv_cache_write(const torch::Tensor& key, const torch::Tensor& value, torch::Tensor& key_cache, torch::Tensor& value_cache, const torch::Tensor& slot_mapping) {
  CHECK_INPUT(key);
  CHECK_INPUT(value);
  CHECK_INPUT(key_cache);
  CHECK_INPUT(value_cache);
  CHECK_INPUT(slot_mapping);
  CHECK_DTYPE(key, at::kBFloat16);
  CHECK_DTYPE(value, at::kBFloat16);
  CHECK_DTYPE(key_cache, at::kBFloat16);
  CHECK_DTYPE(value_cache, at::kBFloat16);
  CHECK_DTYPE(slot_mapping, at::kLong);
  TORCH_CHECK(key.dim() == 3 && key.sizes() == value.sizes(), "key and value must be [num_tokens, num_kv_heads, head_size]");
  TORCH_CHECK(key_cache.dim() == 4 && key_cache.sizes() == value_cache.sizes(), "caches must be [num_pages, page_size, num_kv_heads, head_size]");
  TORCH_CHECK(key_cache.size(2) == key.size(1) && key_cache.size(3) == key.size(2), "cache heads and head_size must match key");
  TORCH_CHECK(slot_mapping.dim() == 1 && slot_mapping.size(0) == key.size(0), "slot_mapping must be [num_tokens]");

  const at::cuda::OptionalCUDAGuard guard(key.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  // Kernel Launch
  const int num_tokens = key.size(0);
  const int threads_per_block = 256;
  const int num_per_token = key.size(1) * key.size(2);
  kv_cache_write_kernel<<<num_tokens, threads_per_block, 0, stream>>>(reinterpret_cast<__nv_bfloat16*>(key_cache.data_ptr<at::BFloat16>()), reinterpret_cast<__nv_bfloat16*>(value_cache.data_ptr<at::BFloat16>()), reinterpret_cast<const __nv_bfloat16*>(key.data_ptr<at::BFloat16>()), reinterpret_cast<const __nv_bfloat16*>(value.data_ptr<at::BFloat16>()), slot_mapping.data_ptr<int64_t>(), num_per_token);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
