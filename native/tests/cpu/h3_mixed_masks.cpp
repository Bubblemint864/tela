#include "check.h"
#include "models/h3/config.h"
#include "models/h3/dit.h"
#include "models/h3/mixed.h"
#include "plan/plan.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>

using namespace tela::model;
using check::require;

namespace {

using tela::layout::Kind;
using tela::layout::Segment;

struct Scene {
  Request request;
  mixed::Switch source;
};

Scene scene() {
  const Segment segments[] = {
      {0, 3, Kind::text}, {3, 5, Kind::cond, 1, 1, 2}, {5, 7, Kind::cond_audio}, {7, 9, Kind::ref_img, 1, 1, 2},
      {9, 11, Kind::ref_audio}, {11, 15, Kind::ref_img, 2, 1, 2}, {15, 19, Kind::audio}, {19, 67, Kind::video, 2, 4, 6}};
  const std::uint8_t tags[] = {1, 0, 1};
  std::vector<double> positions(3 * 67);
  std::iota(positions.begin(), positions.end(), 0.25);
  Scene s;
  auto& r = s.request;
  r.layout = tela::layout::regroup(segments, positions, tags);
  r.video_t = 2;
  r.video_h = 8;
  r.video_w = 12;
  r.audio_t = 2;
  auto ramp = [](int size, float start) {
    std::vector<float> data(size);
    std::iota(data.begin(), data.end(), start);
    return data;
  };
  r.audio = ramp(4 * audio_in, 1.f);
  r.cond_audio = ramp(4 * audio_in, 2.f);
  r.cond_video = ramp(8 * video_in, 3.f);
  r.video = ramp(48 * video_in, 10000.f);
  r.clean_video = ramp(48 * video_in, 20000.f);
  r.noise_video = ramp(48 * video_in, 30000.f);
  r.step_noise_video = {ramp(48 * video_in, 40000.f), ramp(48 * video_in, 50000.f)};
  s.source.coarse = ramp(12 * video_in, -10000.f);
  s.source.noisy = ramp(12 * video_in, -20000.f);
  s.source.positions.resize(3 * 12);
  std::iota(s.source.positions.begin(), s.source.positions.end(), 1000.25);
  return s;
}

void unchanged(const Request& r, const Request& original) {
  require(r.video == original.video && r.clean_video == original.clean_video && r.noise_video == original.noise_video &&
              r.step_noise_video == original.step_noise_video, "dense video or sampler state was modified");
  require(r.layout.rows == original.layout.rows && r.layout.positions == original.layout.positions &&
              r.layout.engine_row == original.layout.engine_row && r.layout.plan.engine_row == original.layout.plan.engine_row &&
              r.layout.segments.size() == original.layout.segments.size() &&
              r.layout.segments.back().end == original.layout.segments.back().end, "dense layout was modified");
  require(!r.mixed.active() && r.mixed.fine_positions.empty() && r.mixed.coarse_positions.empty() &&
              r.mixed.affine.empty(), "partial mixed state was committed");
}

struct Slot {
  bool fine;
  int token;
};

void verify_pixels(const Scene& s, const Request& r, std::span<const Slot> slots) {
  const auto size = slots.size() * video_in;
  require(r.video.size() == size && r.clean_video.size() == size && r.noise_video.size() == size &&
              r.step_noise_video.size() == 2 && r.step_noise_video[0].size() == size &&
              r.step_noise_video[1].size() == size, "packed latent sizes");
  std::size_t dst = 0;
  for (int c = 0; c < latent_channels; ++c) {
    for (const auto [fine, token] : slots) {
      const int width = fine ? 12 : 6, height = fine ? 8 : 4;
      for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx, ++dst) {
          const int y = c * 2 * height + 2 * (token / (width / 2)) + dy;
          const int x = 2 * (token % (width / 2)) + dx;
          const int src = y * width + x;
          require(r.video[dst] == (fine ? s.request.video : s.source.noisy)[src], "noisy switch value");
          require(r.clean_video[dst] == (fine ? s.request.clean_video : s.source.coarse)[src], "clean switch value");
          auto noise = [&](const std::vector<float>& input) {
            if (fine) return double(input[src]);
            double sum = 0;
            for (int i = 0; i < 2; ++i)
              for (int j = 0; j < 2; ++j) sum += input[(2 * y + i) * 12 + 2 * x + j];
            return sum / 2;
          };
          require(r.noise_video[dst] == noise(s.request.noise_video), "initial noise");
          for (int step = 0; step < 2; ++step)
            require(r.step_noise_video[step][dst] == noise(s.request.step_noise_video[step]), "step noise");
        }
      }
    }
  }
}

void save_mask(const mixed::Experiment& exp, std::string_view mask, int h = 2, int w = 3) {
  const auto bytes = std::as_bytes(std::span(mask));
  const std::pair<std::string, tela::TensorView> tensors[] = {
      {"mask", {tela::Dtype::u8, {2, h, w}, bytes.data(), bytes.size()}}};
  tela::write_safetensors(exp.mask, tensors);
}

void verify_pack(const Scene& s, const mixed::Experiment& exp, std::string_view mask) {
  save_mask(exp, mask);
  Request r = s.request;
  auto selection = mixed::prepare(exp, r.video_t, r.video_h, r.video_w);
  const auto dropped = selection.dropped_rows();
  mixed::pack(r, std::move(selection), s.source);
  require(std::size_t(r.layout.rows) + dropped == std::size_t(s.request.layout.rows) &&
              r.video.size() + dropped * video_in == s.request.video.size(), "window estimate disagrees with packing");
  require(r.audio == s.request.audio && r.cond_audio == s.request.cond_audio && r.cond_video == s.request.cond_video &&
              r.layout.tags == s.request.layout.tags, "packing changed context");
  if (mask.find(char(0)) == std::string_view::npos) {
    unchanged(r, s.request);
    return;
  }
  constexpr int order[] = {0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11, 12, 13, 18, 19, 14, 15, 20, 21, 16, 17, 22, 23};
  constexpr int context[] = {0, 1, 2, 15, 16, 17, 18, 3, 4, 5, 6, 11, 12, 13, 14, 7, 8, 9, 10};
  std::vector<Slot> slots;
  std::vector<int> offsets{7};
  std::vector<double> packed, low, high;
  auto triple = [](auto& dst, double x) { dst.insert(dst.end(), {x, x + 1, x + 2}); };
  auto context_rows = [&](int begin, int end) {
    for (int i = begin; i < end; ++i) {
      require(r.layout.engine_row.at(context[i]) == i + int(slots.size()), "context row permutation");
      for (auto* view : {&packed, &low, &high}) triple(*view, 0.25 + 3 * context[i]);
    }
  };
  context_rows(0, 7);
  for (int block = 0; block < 12; ++block) {
    const int frame = 24 * (block / 6), first = 4 * (block % 6);
    triple(low, 1000.25 + 3 * block);
    if (!mask[block]) {
      slots.push_back({false, block});
      const double center = 19 + frame + (order[first] + order[first + 3]) / 2.0;
      triple(packed, exp.packed ? 0.25 + 3 * center : 1000.25 + 3 * block);
    }
    for (int j = 0; j < 4; ++j) {
      const int token = frame + order[first + j];
      triple(high, 0.25 + 3 * (19 + token));
      if (mask[block]) {
        slots.push_back({true, token});
        triple(packed, 0.25 + 3 * (19 + token));
      }
    }
    offsets.push_back(7 + int(slots.size()));
  }
  context_rows(7, 19);
  require(r.mixed.grid.fine_rows() == 4 * std::count(mask.begin(), mask.end(), char(1)), "fine row count");
  require(r.mixed.grid.offsets == offsets && r.layout.positions == packed, "packed offsets or query positions");
  if (exp.packed)
    require(!r.mixed.dual() && r.mixed.coarse_positions.empty(), "shared positions retained dual tables");
  else
    require(r.mixed.fine_positions == high && r.mixed.coarse_positions == low, "cross-resolution position tables");
  const int count = int(slots.size());
  if (exp.packed) {
    const auto order = tela::plan::spark::order(r.layout.plan);
    require(order.sparse_rows == count + 4, "Spark should include the multi-frame reference and packed video");
    for (int i = 0; i < count; ++i)
      require(r.layout.plan.engine_row.at(order.rows.at(4 + i)) == 7 + i, "Spark packed video permutation");
    auto sorted = order.rows;
    std::sort(sorted.begin(), sorted.end());
    require(int(sorted.size()) == r.layout.rows, "Spark lost context rows");
    for (int i = 0; i < r.layout.rows; ++i) require(sorted[i] == i, "Spark omitted or duplicated a row");
  }
  for (int i = 0; i < count; ++i) require(r.layout.engine_row.at(19 + i) == 7 + i, "target row permutation");
  const auto shape = r.storage();
  require(shape.t == count && shape.h == patch && shape.w == patch && r.layout.rows == 19 + count &&
              r.layout.plan.rows == r.layout.rows && r.layout.plan.engine_row == r.layout.engine_row &&
              r.layout.ref_video_begin == 11 + count && r.layout.ref_video_end == 17 + count &&
              r.layout.reusable_begin == 15 + count && r.layout.plan.reusable_begin == 15 + count, "packed ranges");
  verify_pixels(s, r, slots);
}

void test_pack() {
  check::ScratchDir tmp("h3-mixed");
  require(mixed::Selection{}.dropped_rows() == 0, "dense estimate changed without a mask");
  mixed::Experiment exp;
  exp.mask = tmp.dir / "mask.safetensors";
  const Scene s = scene();
  verify_pack(s, exp, std::string(12, 1));
  verify_pack(s, exp, std::string(12, 0));
  std::string mask(12, 0);
  for (int i : {0, 2, 4, 7, 11}) mask[i] = 1;
  verify_pack(s, exp, mask);
  exp.packed = true;
  verify_pack(s, exp, mask);
  exp.packed = false;
  auto prepare = [&] { return mixed::prepare(exp, s.request.video_t, s.request.video_h, s.request.video_w); };
  auto reject = [&](auto damage, const char* message) {
    auto invalid = s;
    damage(invalid);
    const Request before = invalid.request;
    require(!check::error_of([&] { mixed::pack(invalid.request, prepare(), invalid.source); }).empty(), message);
    unchanged(invalid.request, before);
  };
  reject([](Scene& v) { v.request.video_w -= 2; }, "partial target block accepted");
  reject([](Scene& v) { std::swap(v.request.video_w, v.request.video_h); }, "changed grid accepted after preflight");
  reject([](Scene& v) { v.request.mask_video.push_back(1); }, "masked target accepted");
  reject([](Scene& v) { v.request.layout_uncond = v.request.layout; }, "CFG layout accepted");
  reject([](Scene& v) { v.request.layout_no_kf = v.request.layout; }, "dynamic layout accepted");
  reject([](Scene& v) { v.request.control_latent.push_back(1); }, "control input accepted");
  reject([](Scene& v) { v.source.positions.pop_back(); }, "short switch positions accepted");
  reject([](Scene& v) { v.source.noisy.pop_back(); }, "short switch video accepted");
  reject([](Scene& v) { v.source.coarse.pop_back(); }, "short clean video accepted");
  reject([](Scene& v) { v.request.step_noise_video.back().pop_back(); }, "short step noise accepted");
  require(!check::error_of([&] { mixed::prepare(exp, 1, 8, 12); }).empty(), "wrong frame count accepted");
  check::write_text(exp.mask, mask.substr(1));
  require(!check::error_of(prepare).empty(), "short mask file accepted");
  save_mask(exp, mask, 3, 2);
  require(!check::error_of(prepare).empty(), "transposed grid accepted");
  save_mask(exp, std::string(12, 2));
  require(!check::error_of(prepare).empty(), "nonbinary mask file accepted");
  save_mask(exp, mask);
  exp.key = tmp.dir / "key.safetensors";
  std::vector<float> affine(std::size_t(block_count) * 8 * heads * head_dim, 1.f);
  affine.back() = std::numeric_limits<float>::quiet_NaN();
  const auto bytes = std::as_bytes(std::span(affine));
  const std::pair<std::string, tela::TensorView> tensors[] = {
      {"affine", {tela::Dtype::f32, {block_count, 4, 2, heads * head_dim}, bytes.data(), bytes.size()}}};
  tela::write_safetensors(exp.key, tensors);
  require(!check::error_of(prepare).empty(), "nonfinite affine map accepted");
  affine.back() = 0.5f;
  tela::write_safetensors(exp.key, tensors);
  auto selection = prepare();
  save_mask(exp, std::string(12, 1));
  require(!check::error_of(prepare).empty(), "key on all-fine mask accepted");
  check::write_text(exp.key, "replaced");
  Request r = s.request;
  mixed::pack(r, std::move(selection), s.source);
  require(r.mixed.grid.rows() == 27 && r.mixed.affine == affine, "packing did not use the validated mask and key");
}

void probe() {
  std::array<int, 3> shape{};
  while (std::cin.peek() != EOF) {
    require(std::fread(shape.data(), sizeof(int), 3, stdin) == 3, "missing probe shape");
    const auto [t, h, w] = shape;
    require(std::min({t, h, w}) > 0 && (1 << 24) / t / h >= w, "invalid probe shape");
    std::vector<std::uint8_t> mask(std::size_t(t) * h * w);
    require(std::fread(mask.data(), 1, mask.size(), stdin) == mask.size(), "truncated probe mask");
    const auto grid = mixed::plan(t, h, w, mask);
    std::vector<int> result = grid.offsets;
    for (int i = 0; i < grid.blocks(); ++i)
      if (grid.fine(i))
        for (int j = 0; j < 4; ++j) result.push_back(grid.child(i, j));
    require(std::fwrite(result.data(), sizeof(int), result.size(), stdout) == result.size(), "probe output");
  }
}

void verify(int t, int h, int w, int pattern) {
  std::vector<std::uint8_t> mask(std::size_t(t) * h * w);
  for (int i = 0; i < int(mask.size()); ++i) mask[i] = pattern < 2 ? pattern : (i + pattern) % 2;
  const auto grid = mixed::plan(t, h, w, mask, 19);
  require(grid.rows() == grid.blocks() + 3 * std::count(mask.begin(), mask.end(), 1), "packed rows");
  std::vector<float> coarse(mask.size() * video_in), fine(coarse.size() * 4);
  std::iota(coarse.begin(), coarse.end(), 1.f);
  std::iota(fine.begin(), fine.end(), float(coarse.size() + 1));
  const auto noise = mixed::pool(grid, fine);
  const auto packed = mixed::gather(grid, coarse, fine);
  std::vector<float> lo(coarse.size(), -1.f), hi(fine.size(), -1.f);
  mixed::scatter(grid, packed, false, lo);
  mixed::scatter(grid, packed, true, hi);
  for (std::size_t i = 0; i < coarse.size(); ++i) {
    const auto row = i / (2 * w), col = i % (2 * w);
    const bool high = mask[((row / 2) * w + col / 2) % mask.size()] != 0;
    require(lo[i] == (high ? -1.f : coarse[i]), "coarse scatter");
    double total = 0;
    for (int j = 0; j < 4; ++j) {
      const auto k = (2 * row + j / 2) * 4 * w + col * 2 + j % 2;
      total += fine[k];
      require(hi[k] == (high ? fine[k] : -1.f), "fine scatter");
    }
    require(noise[i] == total * 0.5, "2x2 noise variance");
  }
}

}

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--probe") {
    probe();
    return 0;
  }
  return check::run("h3_mixed_masks", [] {
    test_pack();
    for (int pattern = 0; pattern < 4; ++pattern) {
      verify(1, 1, 1, pattern);
      verify(3, 5, 6, pattern);
      verify(7, 41, 23, pattern);
    }
    const std::uint8_t invalid[] = {2};
    require(!check::error_of([&] { mixed::plan(1, 1, 1, invalid); }).empty(), "non-binary mask accepted");
    require(!check::error_of([] { mixed::plan(1, 1, 1, {}); }).empty(), "truncated mask accepted");
    require(!check::error_of([] { mixed::plan(1 << 20, 1 << 20, 1 << 20, {}); }).empty(), "overflow accepted");
  });
}
