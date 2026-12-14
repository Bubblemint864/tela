#include "test_gpu_utils.h"
#include "engine/media.h"
#include "models/h3/stages.h"

#include <limits>
#include <stdexcept>

using namespace tela;

int main() {
  return test_gpu::run("audio_vae_prep", [] {
    const auto guide = check::data("r5-opsd05-viz/guide-crush-3s.mp4");
    const auto clip = engine::read_clip(guide);
    tela_inputs in{};
    in.guide = clip.frames.data();
    in.guide_frames = clip.count;
    in.guide_width = clip.width;
    in.guide_height = clip.height;
    in.guide_fps = float(clip.fps);
    in.audio = clip.audio.data();
    in.audio_samples = clip.audio_samples;
    in.audio_rate = clip.audio_rate;
    in.audio_channels = 2;
    const auto g = engine::geometry(in, {});
    check::require(g.has_any_vae_audio(), "fixture has no audio");
    engine::CodecPaths paths{};
    paths.audio_vae = check::model("vae/minimax_h3_audio_vae_fp32.safetensors");
    paths.is_preload_codecs = false;
    engine::Codecs codecs(paths);
    codecs.start_prep(in, g, false, false);
    codecs.clear_prep();
    check::require(!codecs.residency_status().aux_resident, "sound cache hit loaded the encoder");

    codecs.start_prep(in, g, false, true);
    codecs.clear_prep();
    check::require(codecs.residency_status().host_resident_bytes > 0, "audio prep left weights on the critical path");

    Arena arena;
    const auto eager = codecs.encode_sound(in, g, arena, nullptr);
    codecs.start_prep(in, g, false, true);
    const auto prepared = codecs.encode_sound(in, g, arena, nullptr);
    check::require(!eager.target.empty() && eager.target.latent == prepared.target.latent, "target crop changed");
    const auto& ref = eager.guide_refs.at(0);
    check::require(!ref.empty() && ref.latent == prepared.guide_refs.at(0).latent, "reference crop changed");
    codecs.finish_encode();

    codecs.configure(0, false, std::numeric_limits<std::size_t>::max());
    codecs.start_prep(in, g, false, true);
    codecs.clear_prep();
    check::require(!codecs.residency_status().aux_resident, "tight host budget retained the encoder");

    paths.audio_vae = guide;
    engine::Codecs broken(paths);
    broken.start_prep(in, g, false, true);
    bool rejected = false;
    try {
      (void)broken.encode_sound(in, g, arena, nullptr);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    broken.finish_encode();
    check::require(rejected && !broken.residency_status().aux_resident, "bad weights published an encoder");
  });
}
