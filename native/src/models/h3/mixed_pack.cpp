#include "models/h3/mixed.h"

#include "core/log.h"
#include "core/safetensors.h"
#include "models/h3/dit.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>
#include <utility>

namespace tela::model::mixed {
namespace {

layout::Layout regroup(const layout::Layout& layout, State& state, std::span<const double> coarse, bool packed) {
  const auto& g = state.grid;
  auto segments = layout.segments;
  auto& video = segments.back();
  const int begin = g.offsets.front();
  if (video.kind != layout::Kind::video || video.end - video.begin != 4 * g.blocks() ||
      coarse.size() != 3 * std::size_t(g.blocks()))
    throw std::invalid_argument("mixed-mask: incompatible switch geometry");
  auto& fine = state.fine_positions;
  fine = layout.positions;
  auto& low = state.coarse_positions;
  low.assign(fine.begin(), fine.begin() + 3LL * begin);
  low.insert(low.end(), coarse.begin(), coarse.end());
  low.insert(low.end(), fine.begin() + 3LL * (begin + 4 * g.blocks()), fine.end());

  std::vector<double> pos(std::size_t(video.begin + g.rows()) * 3);
  for (int i = 0; i < video.begin; ++i)
    std::copy_n(layout.positions.data() + 3LL * layout.engine_row[i], 3, pos.data() + 3LL * i);
  for (int i = 0; i < g.blocks(); ++i) {
    for (int j = 0; j < 4; ++j)
      std::copy_n(layout.positions.data() + 3LL * (begin + g.child(i, j)), 3, fine.data() + 3LL * (begin + 4 * i + j));
    auto* out = pos.data() + 3LL * (video.begin + g.offsets[i] - begin);
    if (g.fine(i)) std::copy_n(fine.data() + 3LL * (begin + 4 * i), 12, out);
    else if (packed) {
      // Packed layout uses each fine group's centroid for the parent.
      const auto* child = fine.data() + 3LL * (begin + 4 * i);
      for (int d = 0; d < 3; ++d)
        out[d] = 0.25 * (child[d] + child[3 + d] + child[6 + d] + child[9 + d]);
    } else std::copy_n(coarse.data() + 3LL * i, 3, out);
  }
  video.end = video.begin + g.rows();
  video.t = g.rows();
  video.h = video.w = 1;
  auto next = layout::regroup(segments, pos, layout.tags);
  if (next.engine_row[video.begin] != begin) throw std::logic_error("mixed: video offset changed during regroup");
  if (packed) {
    fine.clear();
    low.clear();
  }
  return next;
}

}

Selection prepare(const Experiment& experiment, int video_t, int video_h, int video_w) {
  if (video_h % 4 || video_w % 4)
    throw std::invalid_argument("mixed-mask: requires a target grid in 64-pixel blocks");
  const Safetensors file(experiment.mask);
  const auto& tensor = expect_tensor(file, "mask", Dtype::u8, {video_t, video_h / 4, video_w / 4});
  const std::span mask(reinterpret_cast<const std::uint8_t*>(file.slice(tensor).ptr()), tensor.bytes);
  Selection selection{plan(video_t, video_h / 4, video_w / 4, mask), {}, experiment.packed};
  if (!experiment.key.empty()) {
    if (selection.grid.rows() == selection.grid.blocks() || selection.dropped_rows() == 0)
      throw std::invalid_argument("mixed-key requires both fine and coarse blocks");
    const Safetensors key(experiment.key);
    expect_tensor(key, "affine", Dtype::f32, {block_count, 4, 2, heads * head_dim});
    auto& a = selection.affine;
    a.resize(std::size_t(block_count) * 8 * heads * head_dim);
    read_into(key, "affine", a.data(), a.size());
    if (!std::all_of(a.begin(), a.end(), [](float x) { return std::isfinite(x); }))
      throw std::invalid_argument("mixed-key: non-finite coefficient");
  }
  return selection;
}

void pack(Request& r, Selection selection, const Switch& source) {
  auto& g = selection.grid;
  if (g.offsets.empty() || g.offsets.front() != 0 || g.t != r.video_t || 4 * g.h != r.video_h || 4 * g.w != r.video_w ||
      r.layout.segments.empty() || !r.mask_video.empty() || r.mixed.active() || r.layout_no_kf.rows ||
      r.layout_uncond.rows || !r.control_latent.empty())
    throw std::invalid_argument("mixed-mask: requires a single full target grid in 64-pixel blocks");
  const int begin = r.layout.engine_row.at(r.layout.segments.back().begin);
  if (begin < 0 || begin > r.layout.rows - 4 * g.blocks())
    throw std::invalid_argument("mixed-mask: invalid video range");
  log("mixed", std::format("fine_blocks={}/{} target_rows={}/{} context_rows={} key={}",
                           (g.rows() - g.blocks()) / 3, g.blocks(), g.rows(), 4 * g.blocks(), r.layout.rows - 4 * g.blocks(),
                           selection.packed ? "packed" : selection.affine.empty() ? "average_copy" : "affine"));
  if (selection.dropped_rows() == 0) return;
  for (int& offset : g.offsets) offset += begin;
  auto video = gather(g, source.noisy, r.video);
  auto clean = gather(g, source.coarse, r.clean_video);
  auto noise = gather(g, pool(g, r.noise_video), r.noise_video);
  std::vector<std::vector<float>> steps;
  steps.reserve(r.step_noise_video.size());
  for (const auto& step : r.step_noise_video) steps.push_back(gather(g, pool(g, step), step));
  State next;
  next.grid = std::move(g);
  next.affine = std::move(selection.affine);
  auto layout = regroup(r.layout, next, source.positions, selection.packed);
  r.layout = std::move(layout);
  r.video = std::move(video);
  r.clean_video = std::move(clean);
  r.noise_video = std::move(noise);
  r.step_noise_video = std::move(steps);
  r.mixed = std::move(next);
}

}
