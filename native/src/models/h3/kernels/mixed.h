#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace tela::model::mixed {

inline constexpr int k_samples = 128;

void sample(const __nv_bfloat16* qkv, const __nv_bfloat16* k_norm, int begin, int blocks, int width, int scale,
            __nv_bfloat16* output, cudaStream_t stream);

struct Views {
  int rows = 0, begin = 0, blocks = 0, fine_rows = 0;
  const int* offsets = nullptr;  // [blocks+1] absolute packed rows, deltas 1 or 4
  const __nv_bfloat16* fine_rope = nullptr;
  const __nv_bfloat16* coarse_rope = nullptr;
  const float* affine = nullptr;  // [k_up,v_up,k_down,v_down][gain,bias][heads*head_dim]
};

std::size_t workspace_bytes(int rows, int blocks, int fine_rows);

void attend(const Views& view, const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
            __nv_bfloat16* out, void* workspace, std::size_t bytes, cudaStream_t stream);

}
