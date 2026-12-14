#include "check.h"
#include "models/h3/config.h"
#include "models/h3/kernels/mixed.h"
#include "test_gpu_utils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

using namespace tela::model;
using test_gpu::DeviceBuf;
using Vec = std::array<double, head_dim>;
constexpr int k_inner = heads * head_dim, k_rows = 14;

enum class Role { query, context, up, down };
struct Key {
  int source;
  Role role = Role::query;
};

const std::vector<Key> fine{{0, Role::context}, {1, Role::context},
                            {2, Role::up}, {2, Role::up}, {2, Role::up}, {2, Role::up}, {3}, {4}, {5}, {6},
                            {7, Role::up}, {7, Role::up}, {7, Role::up}, {7, Role::up}, {8}, {9}, {10}, {11},
                            {12, Role::context}, {13, Role::context}};
const std::vector<Key> coarse{{0}, {1}, {2}, {3, Role::down}, {7}, {8, Role::down}, {12}, {13}};

std::vector<__nv_bfloat16> phases(std::size_t keys, double scale) {
  std::vector<float> out;
  for (std::size_t i = 0; i < keys; ++i) {
    for (int j = 0; j < 48; ++j) {
      const double a = scale * double(i + 1) * (j + 1);
      const float c = float(std::cos(a)), s = float(std::sin(a));
      out.insert(out.end(), {c, -s, s, c});
    }
  }
  return test_gpu::to_bf16(out);
}

void rotate(Vec& x, const __nv_bfloat16* t) {
  for (int i = 0; i < 48; ++i) {
    const double a = x[i], b = x[i + 48];
    x[i] = a * float(t[4 * i]) + b * float(t[4 * i + 1]);
    x[i + 48] = a * float(t[4 * i + 2]) + b * float(t[4 * i + 3]);
  }
}

Vec project(const __nv_bfloat16* x, const __nv_bfloat16* norm) {
  Vec y;
  for (int i = 0; i < head_dim; ++i) y[i] = float(x[i]);
  if (norm) {
    const double rms = std::sqrt(std::inner_product(y.begin(), y.end(), y.begin(), 0.0) / head_dim + eps);
    for (int i = 0; i < head_dim; ++i) y[i] *= float(norm[i]) / rms;
  }
  return y;
}

void check_samples(const DeviceBuf<__nv_bfloat16>& x, const DeviceBuf<__nv_bfloat16>& k,
                   const __nv_bfloat16* qkv, const __nv_bfloat16* kw) {
  for (int scale : {1, 2}) {
    const int children = scale * scale;
    DeviceBuf<__nv_bfloat16> samples(mixed::k_samples * children * 2 * k_inner);
    samples.poison_nan();
    mixed::sample(x.ptr, k.ptr, 2, 3, 3, scale, samples.ptr, 0);
    const auto got = samples.download();
    for (int s = 0; s < mixed::k_samples; ++s) {
      const int block = int((s + 0.5) * 3 / mixed::k_samples);
      for (int i = 0; i < children; ++i) {
        const int row = 2 + (scale == 1 ? block : 2 * block + (i / 2) * 6 + i % 2);
        const auto* src = qkv + row * 3 * k_inner;
        const auto* dst = got.data() + (s * children + i) * 2 * k_inner;
        check::require(std::memcmp(src + 2 * k_inner, dst + k_inner, k_inner * sizeof(*dst)) == 0,
                       "mixed sample changed values or child order");
        for (int h = 0; h < heads; ++h) {
          const auto key = project(src + k_inner + h * head_dim, kw);
          const double error = test_gpu::rel_l2(dst + h * head_dim, key.data(), head_dim);
          check::require(error < 0.004, "mixed sample differs from pre-RoPE RMS key");
        }
      }
    }
  }
}

void reference(const std::vector<Key>& keys, const __nv_bfloat16* rope, const __nv_bfloat16* qkv,
               const __nv_bfloat16* qw, const __nv_bfloat16* kw, const float* affine, int h, double* output) {
  std::vector<Vec> k(keys.size()), v(keys.size());
  for (std::size_t j = 0; j < keys.size(); ++j) {
    const auto [row, role] = keys[j];
    const int samples = role == Role::down ? 4 : 1;
    for (int c = 0; c < samples; ++c) {
      const auto* src = qkv + (row + c) * 3 * k_inner + h * head_dim;
      const Vec key = project(src + k_inner, kw), value = project(src + 2 * k_inner, nullptr);
      for (int d = 0; d < head_dim; ++d) {
        k[j][d] += key[d] / samples;
        v[j][d] += value[d] / samples;
      }
    }
    if (affine && (role == Role::up || role == Role::down)) {
      const auto* gain = affine + (role == Role::up ? 0 : 4 * k_inner) + h * head_dim;
      for (int d = 0; d < head_dim; ++d) {
        k[j][d] = k[j][d] * gain[d] + gain[k_inner + d];
        v[j][d] = v[j][d] * gain[2 * k_inner + d] + gain[3 * k_inner + d];
      }
    }
    rotate(k[j], rope + j * 192);
  }
  for (std::size_t i = 0; i < keys.size(); ++i) {
    const auto [row, role] = keys[i];
    if (role != Role::query) continue;
    Vec q = project(qkv + row * 3 * k_inner + h * head_dim, qw);
    rotate(q, rope + i * 192);
    std::vector<double> p;
    for (const Vec& key : k)
      p.push_back(std::inner_product(q.begin(), q.end(), key.begin(), 0.0) / std::sqrt(double(head_dim)));
    const double top = *std::max_element(p.begin(), p.end());
    for (double& x : p) x = std::exp(x - top);
    const double sum = std::accumulate(p.begin(), p.end(), 0.0);
    for (std::size_t j = 0; j < keys.size(); ++j)
      for (int d = 0; d < head_dim; ++d) output[(row * heads + h) * head_dim + d] += p[j] * v[j][d] / sum;
  }
}

void run() {
  test_gpu::Rng rng(48);
  const auto qkv = test_gpu::rand_bf16(rng, 3 * k_rows * k_inner);
  const auto qw = test_gpu::rand_bf16(rng, head_dim, 0.15, 0.7);
  const auto kw = test_gpu::rand_bf16(rng, head_dim, 0.25, 0.8);
  const auto hr = phases(fine.size(), 0.037), lr = phases(coarse.size(), 0.081);
  auto affine = test_gpu::rand_f32(rng, 8 * k_inner, 0.3);
  for (int i = 0; i < 8 * k_inner; ++i)
    if (i / k_inner % 2 == 0) affine[i] += 1.f;
  const DeviceBuf<float> maps(affine);
  const DeviceBuf<int> offsets(std::vector<int>{2, 3, 7, 8, 12});
  const DeviceBuf<__nv_bfloat16> x(qkv), q(qw), k(kw), f(hr), c(lr);
  check_samples(x, k, qkv.data(), kw.data());
  DeviceBuf<__nv_bfloat16> out(k_rows * k_inner);
  mixed::Views view{k_rows, 2, 4, 8, offsets.ptr, f.ptr, c.ptr};
  DeviceBuf<std::byte> ws(mixed::workspace_bytes(view.rows, view.blocks, view.fine_rows));
  auto launch = [&](std::size_t bytes) { mixed::attend(view, x.ptr, q.ptr, k.ptr, out.ptr, ws.ptr, bytes, 0); };
  check::require(check::error_of([&] { launch(ws.bytes() - 1); }).find("insufficient") != std::string::npos,
                 "mixed attention accepted undersized scratch");
  for (bool mapped : {false, true}) {
    view.affine = mapped ? maps.ptr : nullptr;
    out.poison_nan();
    launch(ws.bytes());
    const auto result = out.download();
    std::vector<double> expected(out.count);
    const auto* weights = mapped ? affine.data() : nullptr;
    for (int h = 0; h < heads; ++h) {
      reference(fine, hr.data(), qkv.data(), qw.data(), kw.data(), weights, h, expected.data());
      reference(coarse, lr.data(), qkv.data(), qw.data(), kw.data(), weights, h, expected.data());
    }
    double worst = 0;
    for (std::size_t i = 0; i < result.size(); i += head_dim)
      worst = std::max(worst, test_gpu::rel_l2(result.data() + i, expected.data() + i, head_dim, true));
    std::printf("mixed attention %s max row/head rel_l2 %.5g\n", mapped ? "affine" : "average/copy", worst);
    check::require(worst < 0.012, "mixed attention differs from FP64");
  }
}

}

int main() { return test_gpu::run("h3_mixed", run); }
