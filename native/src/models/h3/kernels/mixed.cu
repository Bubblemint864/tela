#include "models/h3/kernels/mixed.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/attn/rows.cuh"
#include "kernels/flash/flash.h"
#include "models/h3/config.h"

#include <algorithm>
#include <limits>

namespace tela::model::mixed {
namespace {

constexpr int k_inner = heads * head_dim;
constexpr int k_warps = 4;
static_assert(head_dim == attn::head_dim);

struct Shape {
  int queries, keys;

  std::size_t per_head() const {
    return queries ? 2 * (std::size_t(queries) + keys) * head_dim * sizeof(__nv_bfloat16) : 0;
  }
};

struct Plan {
  Shape fine, coarse;
  int group;
  std::size_t bytes;
};

Plan make_plan(int rows, int blocks, int fine_rows) {
  TELA_CHECK(blocks > 0 && fine_rows >= 0 && fine_rows % 4 == 0 && fine_rows / 4 <= blocks,
             "mixed attention: invalid block counts");
  const auto context = 1LL * rows - blocks - 3LL * (fine_rows / 4);
  TELA_CHECK(context >= 0 && context + 4LL * blocks <= std::numeric_limits<int>::max() - 64,
             "mixed attention: invalid row count");
  const Shape fine{fine_rows, int(context) + 4 * blocks};
  const Shape coarse{rows - fine_rows, int(context) + blocks};
  const std::size_t per_head = std::max(fine.per_head(), coarse.per_head());
  constexpr std::size_t budget = 400ULL << 20;
  const int group = std::clamp(int(budget / per_head), 1, heads / 4);
  return {fine, coarse, group, per_head * group};
}

enum class Map { none, up, down };

struct Row {
  int packed, query;
  Map map = Map::none;
};

__device__ __forceinline__ Row locate(const Views& view, bool fine, int key) {
  if (key < view.begin) return {key, fine ? -1 : key};
  const int index = key - view.begin;
  const int block = fine ? index / 4 : index;
  if (block >= view.blocks) {
    const int packed = view.offsets[view.blocks] + (index - view.blocks * (fine ? 4 : 1));
    return {packed, fine ? -1 : packed - view.fine_rows};
  }
  const int start = view.offsets[block];
  const bool selected = view.offsets[block + 1] - start == 4;
  const int prior = 4 * ((start - view.begin - block) / 3);  // packed = blocks + 3 * selected
  if (fine) return selected ? Row{start + index % 4, prior + index % 4} : Row{start, -1, Map::up};
  return selected ? Row{start, -1, Map::down} : Row{start, start - prior};
}

__device__ __forceinline__ void transform(float (&x)[4], const float* gain) {
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = x[i] * gain[i] + gain[k_inner + i];
}

__device__ __forceinline__ void load_key(const __nv_bfloat16* src, const __nv_bfloat16* norm, int lane, float (&x)[4]) {
  attn::unpack_bf16x4(*reinterpret_cast<const uint2*>(src + k_inner), x);
  attn::apply_norm_rope<attn::RowTransform::norm>(x, norm, nullptr, eps, 0, lane);
}

__global__ void sample_kernel(const __nv_bfloat16* qkv, const __nv_bfloat16* k_norm, int begin, int blocks,
                              int width, int scale, __nv_bfloat16* output) {
  const int h = blockIdx.y * k_warps + threadIdx.x / 32;
  if (h >= heads) return;
  const int lane = threadIdx.x % 32, col = h * head_dim + 4 * lane;
  const int slot = blockIdx.x, n = scale * scale;
  const int block = int((2LL * (slot / n) + 1) * blocks / (2 * k_samples));
  const int y = block / width * scale + slot % n / scale, x = block % width * scale + slot % scale;
  const auto* src = qkv + std::size_t(begin + y * (width * scale) + x) * (3 * k_inner) + col;
  auto* dst = output + slot * (2 * k_inner) + col;
  float k[4];
  load_key(src, k_norm, lane, k);
  *reinterpret_cast<uint2*>(dst) = attn::pack_bf16x4(k);
  *reinterpret_cast<uint2*>(dst + k_inner) = *reinterpret_cast<const uint2*>(src + 2 * k_inner);
}

__global__ void prepare(Views view, bool fine, int first, const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm,
                        const __nv_bfloat16* k_norm, flash::Args a) {
  const int h = blockIdx.y * k_warps + threadIdx.x / 32;
  if (h >= a.q_heads) return;
  const int lane = threadIdx.x % 32, key = blockIdx.x;
  const int local = h * head_dim + 4 * lane, col = first * head_dim + local;
  const Row row = locate(view, fine, key);
  const auto* src = qkv + std::size_t(row.packed) * (3 * k_inner) + col;
  const auto* rope = fine ? view.fine_rope : view.coarse_rope;
  if (row.query >= 0) {
    float q[4];
    attn::unpack_bf16x4(*reinterpret_cast<const uint2*>(src), q);
    attn::apply_norm_rope(q, q_norm, rope, eps, key, lane);
    *reinterpret_cast<uint2*>(a.q + row.query * a.row_stride + local) = attn::pack_bf16x4(q);
  }

  float k[4]{}, v[4]{};
  const bool down = row.map == Map::down;
#pragma unroll 1
  for (int child = 0; child < (down ? 4 : 1); ++child) {
    const auto* base = src + child * (3 * k_inner);
    float x[4], y[4];
    load_key(base, k_norm, lane, x);
    attn::unpack_bf16x4(*reinterpret_cast<const uint2*>(base + 2 * k_inner), y);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      k[i] += x[i];
      v[i] += y[i];
    }
  }
  if (down) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      k[i] *= 0.25f;
      v[i] *= 0.25f;
    }
  }
  if (view.affine && row.map != Map::none) {
    const float* gain = view.affine + col + (down ? 4 * k_inner : 0);
    transform(k, gain);
    transform(v, gain + 2 * k_inner);
  }
  attn::apply_norm_rope<attn::RowTransform::rope>(k, nullptr, rope, 0.f, key, lane);
  const auto offset = key * a.row_stride + local;
  *reinterpret_cast<uint2*>(a.k + offset) = attn::pack_bf16x4(k);
  *reinterpret_cast<uint2*>(a.k + a.kv_rows * a.row_stride + offset) = attn::pack_bf16x4(v);
}

__global__ void scatter(Views view, bool fine, int first, int width, const __nv_bfloat16* src, __nv_bfloat16* out) {
  const Row row = locate(view, fine, blockIdx.x);
  if (row.query < 0) return;
  src += std::size_t(row.query) * width;
  out += std::size_t(row.packed) * k_inner + first * head_dim;
  for (int i = threadIdx.x; i < width / 8; i += blockDim.x)
    reinterpret_cast<uint4*>(out)[i] = reinterpret_cast<const uint4*>(src)[i];
}

}

void sample(const __nv_bfloat16* qkv, const __nv_bfloat16* k_norm, int begin, int blocks, int width, int scale,
            __nv_bfloat16* output, cudaStream_t stream) {
  TELA_CHECK(qkv && k_norm && output && begin >= 0 && blocks > 0 && width > 0 && blocks % width == 0 &&
                 (scale == 1 || scale == 2) && blocks <= (std::numeric_limits<int>::max() - begin) / (scale * scale),
             "mixed attention: invalid sample shape");
  const dim3 grid(k_samples * scale * scale, div_up(heads, k_warps));
  sample_kernel<<<grid, k_warps * 32, 0, stream>>>(qkv, k_norm, begin, blocks, width, scale, output);
  CUDA_CHECK(cudaGetLastError());
}

std::size_t workspace_bytes(int rows, int blocks, int fine_rows) {
  return make_plan(rows, blocks, fine_rows).bytes;
}

void attend(const Views& view, const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
            __nv_bfloat16* out, void* workspace, std::size_t bytes, cudaStream_t stream) {
  const Plan p = make_plan(view.rows, view.blocks, view.fine_rows);
  TELA_CHECK(view.begin >= 0 && view.begin <= p.coarse.keys - view.blocks && view.offsets && qkv && q_norm &&
                 k_norm && out && (!p.fine.queries || view.fine_rope) && (!p.coarse.queries || view.coarse_rope),
             "mixed attention: invalid views or tensors");
  TELA_CHECK(workspace && bytes >= p.bytes, "mixed attention: insufficient workspace");
  for (bool fine : {true, false}) {
    const Shape shape = fine ? p.fine : p.coarse;
    if (!shape.queries) continue;
    for (int first = 0; first < heads; first += p.group) {
      const int count = std::min(p.group, heads - first), width = count * head_dim;
      const std::size_t nq = std::size_t(shape.queries) * width, nk = std::size_t(shape.keys) * width;
      auto* q = static_cast<__nv_bfloat16*>(workspace);
      flash::Args a{.q = q, .k = q + nq, .v = q + nq + nk, .row_stride = width, .head_stride = head_dim,
                    .rows = shape.queries, .q_heads = count, .kv_heads = count, .head_dim = head_dim,
                    .mask = flash::Mask::full, .out = q + nq + 2 * nk, .kv_rows = shape.keys};
      const dim3 grid(shape.keys, div_up(count, k_warps));
      prepare<<<grid, k_warps * 32, 0, stream>>>(view, fine, first, qkv, q_norm, k_norm, a);
      CUDA_CHECK(cudaGetLastError());
      flash::attend(a, stream);
      scatter<<<shape.keys, 128, 0, stream>>>(view, fine, first, width, a.out, out);
      CUDA_CHECK(cudaGetLastError());
    }
  }
}

}
