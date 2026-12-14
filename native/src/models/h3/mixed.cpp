#include "models/h3/mixed.h"

#include "core/os.h"
#include "models/h3/config.h"

#include <algorithm>
#include <atomic>
#include <format>
#include <limits>
#include <stdexcept>

namespace tela::model::mixed {

CaptureFiles::CaptureFiles(const std::filesystem::path& output)
    : output_(output.filename().empty() ? output.parent_path() : output), pending_(output_) {
  static std::atomic<std::uint64_t> sequence{0};
  pending_ += std::format(".partial.{}.{}", os::process_id(), ++sequence);
  if (output_.empty() || std::filesystem::exists(output_) || !std::filesystem::create_directory(pending_))
    throw std::invalid_argument("mixed-capture requires a fresh directory");
}

CaptureFiles::~CaptureFiles() {
  if (pending_.empty()) return;
  std::error_code ec;
  std::filesystem::remove_all(pending_, ec);
}

void CaptureFiles::publish() {
  if (std::filesystem::exists(output_) || !std::filesystem::is_regular_file(coarse()) ||
      !std::filesystem::is_regular_file(fine()))
    throw std::runtime_error("mixed-capture: incomplete pair or output directory already exists");
  os::atomic_replace(pending_, output_);
  pending_.clear();
}

Grid plan(int t, int h, int w, std::span<const std::uint8_t> mask, int begin) {
  if (std::min({t, h, w}) <= 0 || begin < 0 || (std::numeric_limits<int>::max() - begin) / 4 / t / h < w ||
      mask.size() != std::size_t(t) * h * w)
    throw std::invalid_argument("mixed-mask: expected one byte per coarse video token");
  Grid grid{t, h, w, {}};
  grid.offsets.reserve(mask.size() + 1);
  grid.offsets.push_back(begin);
  for (const auto value : mask) {
    if (value > 1) throw std::invalid_argument("mixed-mask: expected binary values 0 or 1");
    grid.offsets.push_back(grid.offsets.back() + (value ? 4 : 1));
  }
  return grid;
}

namespace {

std::size_t pixel(int token, int width) {
  return std::size_t(token / width) * 4 * width + 2 * (token % width);
}

template <class F>
void visit(const Grid& grid, F&& fn) {
  const int begin = grid.offsets.front();
  for (int c = 0; c < latent_channels; ++c) {
    for (int i = 0; i < grid.blocks(); ++i) {
      const bool fine = grid.fine(i);
      const int width = grid.w * (fine ? 2 : 1);
      const std::size_t base = std::size_t(c) * grid.blocks() * (fine ? 16 : 4);
      const auto slot = std::size_t(c) * grid.rows() + (grid.offsets[i] - begin);
      for (int j = 0; j < (fine ? 4 : 1); ++j) {
        const auto start = base + pixel(fine ? grid.child(i, j) : i, width);
        for (int k = 0; k < 4; ++k)
          fn(fine, (slot + j) * 4 + k, start + (k / 2) * (2 * width) + k % 2);
      }
    }
  }
}

}

std::vector<float> pool(const Grid& grid, std::span<const float> noise) {
  if (std::min({grid.t, grid.h, grid.w}) <= 0 ||
      std::numeric_limits<int>::max() / 4 / grid.t / grid.h < grid.w)
    throw std::invalid_argument("mixed: invalid noise grid");
  const std::size_t count = std::size_t(grid.t) * grid.h * grid.w * video_in;
  if (noise.size() != 4 * count) throw std::invalid_argument("mixed: invalid noise shape");
  std::vector<float> out(count);
  const int width = grid.w * 2;
  for (std::size_t i = 0; i < count; ++i) {
    const auto a = 4 * (i / width) * width + 2 * (i % width);
    const auto b = a + 2 * width;
    out[i] = 0.5f * (noise[a] + noise[a + 1] + noise[b] + noise[b + 1]);
  }
  return out;
}

std::vector<float> gather(const Grid& grid, std::span<const float> coarse, std::span<const float> fine) {
  if (coarse.size() != std::size_t(grid.blocks()) * video_in || fine.size() != 4 * coarse.size())
    throw std::invalid_argument("mixed: invalid coarse or fine latent shape");
  std::vector<float> out(std::size_t(grid.rows()) * video_in);
  visit(grid, [&](bool high, std::size_t dst, std::size_t src) { out[dst] = high ? fine[src] : coarse[src]; });
  return out;
}

void scatter(const Grid& grid, std::span<const float> packed, bool fine, std::span<float> out) {
  if (out.size() != std::size_t(grid.blocks()) * video_in * (fine ? 4 : 1) ||
      packed.size() != std::size_t(grid.rows()) * video_in)
    throw std::invalid_argument("mixed: invalid scatter shape");
  visit(grid, [&](bool high, std::size_t src, std::size_t dst) {
    if (fine == high) out[dst] = packed[src];
  });
}

}
