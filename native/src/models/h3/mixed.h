#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace tela::model {
struct Request;

namespace mixed {

struct Grid {
  int t = 0, h = 0, w = 0;
  std::vector<int> offsets;
  int blocks() const noexcept { return int(offsets.size()) - 1; }
  int rows() const noexcept { return offsets.back() - offsets.front(); }
  int fine_rows() const noexcept { return 4 * ((rows() - blocks()) / 3); }
  bool fine(int i) const noexcept { return offsets[i + 1] - offsets[i] == 4; }
  int child(int i, int j) const noexcept {
    return ((i / w) * 2 + j / 2) * (2 * w) + 2 * (i % w) + j % 2;
  }
};

Grid plan(int t, int h, int w, std::span<const std::uint8_t> mask, int begin = 0);

struct State {
  Grid grid;
  std::vector<double> fine_positions, coarse_positions;
  std::vector<float> affine;
  bool active() const noexcept { return !grid.offsets.empty(); }
  bool dual() const noexcept { return !fine_positions.empty(); }
};

struct Experiment {
  std::filesystem::path mask, key, capture;
  bool packed = false;
  bool reuse_switch = false;
  bool enabled() const noexcept { return !mask.empty() || !capture.empty(); }
};

struct Selection {
  Grid grid;
  std::vector<float> affine;
  bool packed = false;
  std::size_t dropped_rows() const noexcept { return grid.offsets.empty() ? 0 : 4 * grid.blocks() - grid.rows(); }
};

struct Switch {
  std::vector<float> coarse, noisy;
  std::vector<double> positions;
};

struct Capture {
  std::filesystem::path output;
  int step = -1, scale = 1;
  bool active() const noexcept { return step >= 0; }
};

class CaptureFiles {
 public:
  explicit CaptureFiles(const std::filesystem::path& output);
  ~CaptureFiles();
  CaptureFiles(const CaptureFiles&) = delete;
  CaptureFiles& operator=(const CaptureFiles&) = delete;
  std::filesystem::path coarse() const { return pending_ / "coarse.bf16"; }
  std::filesystem::path fine() const { return pending_ / "fine.bf16"; }
  void publish();

 private:
  std::filesystem::path output_, pending_;
};

std::vector<float> pool(const Grid& grid, std::span<const float> noise);
std::vector<float> gather(const Grid& grid, std::span<const float> coarse, std::span<const float> fine);
void scatter(const Grid& grid, std::span<const float> packed, bool fine, std::span<float> out);
Selection prepare(const Experiment& experiment, int video_t, int video_h, int video_w);
void pack(Request& request, Selection selection, const Switch& source);

}
}
