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
//
// Your kernel goes here (you write it):
//   __global__ void kv_cache_write_kernel(...)

void kv_cache_write(const torch::Tensor& key, const torch::Tensor& value,
                    torch::Tensor& key_cache, torch::Tensor& value_cache,
                    const torch::Tensor& slot_mapping) {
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
  TORCH_CHECK(key.dim() == 3 && key.sizes() == value.sizes(),
              "key and value must be [num_tokens, num_kv_heads, head_size]");
  TORCH_CHECK(key_cache.dim() == 4 && key_cache.sizes() == value_cache.sizes(),
              "caches must be [num_pages, page_size, num_kv_heads, head_size]");
  TORCH_CHECK(key_cache.size(2) == key.size(1) && key_cache.size(3) == key.size(2),
              "cache heads and head_size must match key");
  TORCH_CHECK(slot_mapping.dim() == 1 && slot_mapping.size(0) == key.size(0),
              "slot_mapping must be [num_tokens]");

  const at::cuda::OptionalCUDAGuard guard(key.device());
  hipStream_t stream = at::cuda::getCurrentCUDAStream();

  const int64_t page_size = key_cache.size(1);
  (void)stream; (void)page_size;
  NOT_IMPLEMENTED("kv_cache_write");
}
