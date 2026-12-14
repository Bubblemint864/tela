#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

namespace tela::tae {

struct VideoResult {
  const std::uint8_t* rgb = nullptr;
  int frame_count = 0;
  int width = 0;
  int height = 0;
  float fps = 0.f;
};

class Decoder {
 public:
  static bool is_taeh3_file(const std::filesystem::path& path);
  static std::unique_ptr<Decoder> load(const std::filesystem::path& checkpoint, int device = 0);

  ~Decoder();
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;

  std::size_t scratch_bytes(int h_lat, int w_lat) const noexcept;
  void release_gpu() noexcept;

  void decode_frame(const float* denoised, bool is_device, int video_t, int h_lat, int w_lat, int target_t,
                    std::uint8_t* rgb_out, cudaStream_t stream);

  VideoResult decode_video(const float* denoised, bool is_device, int video_t, int h_lat, int w_lat, float target_fps,
                           cudaStream_t stream);

 private:
  struct Impl;
  explicit Decoder(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

}
