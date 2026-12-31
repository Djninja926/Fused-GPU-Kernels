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
//   Copies groups of 8 BF16 numbers (16 bytes), so num_kv_heads * head_size must be a multiple of 8.

__global__ void kv_cache_write_kernel(__hip_bfloat16* key_cache, __hip_bfloat16* value_cache, const __hip_bfloat16* key, const __hip_bfloat16* value, const int64_t* slot_mapping, int groups_per_token) {
  int64_t token = blockIdx.x; // one block per token
  int64_t row_start = token * groups_per_token;

  uint4* key_cache_groups = reinterpret_cast<uint4*>(key_cache);
  uint4* value_cache_groups = reinterpret_cast<uint4*>(value_cache);

  const uint4* key_groups = reinterpret_cast<const uint4*>(key);
  const uint4* value_groups = reinterpret_cast<const uint4*>(value);

  for (int i = threadIdx.x; i < groups_per_token; i += blockDim.x) { // i is a group index within the token
    int64_t slot = slot_mapping[token];
    if (slot >= 0) {
      key_cache_groups[slot * groups_per_token + i] = load_nontemporal(&key_groups[row_start + i]);
      value_cache_groups[slot * groups_per_token + i] = load_nontemporal(&value_groups[row_start + i]);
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
  hipStream_t stream = at::cuda::getCurrentCUDAStream();

  // Kernel Launch
  const int num_tokens = key.size(0);
  const int threads_per_block = 256;
  const int num_per_token = key.size(1) * key.size(2);
  TORCH_CHECK(num_per_token % 8 == 0, "numbers per token must be a multiple of 8");
  const int groups_per_token = num_per_token / 8;
  kv_cache_write_kernel<<<num_tokens, threads_per_block, 0, stream>>>(reinterpret_cast<__hip_bfloat16*>(key_cache.data_ptr<at::BFloat16>()), reinterpret_cast<__hip_bfloat16*>(value_cache.data_ptr<at::BFloat16>()), reinterpret_cast<const __hip_bfloat16*>(key.data_ptr<at::BFloat16>()), reinterpret_cast<const __hip_bfloat16*>(value.data_ptr<at::BFloat16>()), slot_mapping.data_ptr<int64_t>(), groups_per_token);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
