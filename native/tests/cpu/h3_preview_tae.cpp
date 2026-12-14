#include "check.h"
#include "models/h3/options.h"
#include "models/h3/tae.h"
#include "synth_safetensors.h"
#include "tela/engine.h"

#include <algorithm>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using namespace tela;
using check::require;

namespace {

fs::path temp_dir(const char* tag) {
  const fs::path p = fs::temp_directory_path() / ("tela_test_" + std::string(tag));
  fs::remove_all(p);
  fs::create_directories(p);
  return p;
}

void write_minimal_taeh3_header(const fs::path& file) {
  test_synth::StBuilder b;
  b.add_zeros("decoder.1.weight", Dtype::f16, {256, 24, 3, 3});
  b.add_zeros("decoder.13.conv.weight", Dtype::f16, {256, 128, 1, 1});
  b.add_zeros("decoder.22.weight", Dtype::f16, {12, 64, 3, 3});
  b.write(file);
}

void write_non_taeh3(const fs::path& file) {
  test_synth::StBuilder b;
  b.add_zeros("1.weight", Dtype::f32, {96, 24, 3, 3});
  b.add_zeros("23.weight", Dtype::f32, {3, 64, 3, 3});
  b.write(file);
}

model::Options parse_opts(std::vector<std::string_view> pairs, model::Options base = {}) {
  return model::parse(pairs, base);
}

}

int main() {
  return check::run("h3_preview_tae", [] {
    {
      const model::Options def{};
      require(def.preview_tae == "auto", "default preview_tae must be auto");
      require(!def.has_explicit_preview_tae, "default preview_tae must not be explicit");
      require(def.preview_fps == 0.f, "default preview_fps must be 0 (auto)");

      const model::Options off = parse_opts({"preview-tae=off"});
      require(off.preview_tae.empty(), "preview-tae=off clears path");
      require(off.has_explicit_preview_tae, "preview-tae=off sets explicit flag");

      const model::Options none = parse_opts({"preview_tae=none"});
      require(none.preview_tae.empty(), "preview-tae=none clears path");

      const model::Options auto_fps = parse_opts({"preview-tae=auto:fps=12"});
      require(auto_fps.preview_tae == "auto", "preview-tae=auto:fps=12 keeps auto");
      require(!auto_fps.has_explicit_preview_tae, "auto:fps=12 stays non-explicit");
      require(auto_fps.preview_fps == 12.f, "auto:fps=12 sets fps=12");

      const model::Options auto_full = parse_opts({"preview-tae=auto:fps=full"});
      require(auto_full.preview_tae == "auto" && auto_full.preview_fps == 0.f, "auto:fps=full resets fps to 0");

      const model::Options custom = parse_opts({"preview-tae=custom_taeh3.safetensors:fps=6"});
      require(custom.preview_tae == "custom_taeh3.safetensors", "explicit preview-tae filename strips :fps");
      require(custom.has_explicit_preview_tae, "explicit preview-tae sets flag");
      require(custom.preview_fps == 6.f, "explicit preview-tae :fps=6");

      const model::Options win_path = parse_opts({"preview-tae=C:\\models\\taeh3.safetensors:fps=24"});
      require(win_path.preview_tae == "C:\\models\\taeh3.safetensors", "windows drive colon preserved");
      require(win_path.preview_fps == 24.f, "windows drive path :fps=24");

      require(!check::error_of([] { (void)parse_opts({"preview-tae=auto:fps=0"}); }).empty(), ":fps=0 rejected");
      require(!check::error_of([] { (void)parse_opts({"preview-tae=auto:fps=30"}); }).empty(), ":fps=30 rejected");
      require(!check::error_of([] { (void)parse_opts({"preview-fps=12"}); }).empty(), "standalone preview-fps removed");

      const model::Options preview_off = parse_opts({"preview=off"});
      require(preview_off.preview == engine::PreviewMode::off, "preview=off parsed");

      const auto defs = model::option_defs();
      const auto it = std::find_if(defs.begin(), defs.end(), [](const engine::OptionDef& d) {
        return std::string_view(d.key) == "preview-tae";
      });
      require(it != defs.end() && it->http == engine::HttpPolicy::deny, "preview-tae is HttpPolicy::deny");
    }

    {
      const std::uint8_t* rgb = nullptr;
      int n = -1, w = -1, h = -1;
      float fps = -1.f;
      require(tela_get_preview_frames(nullptr, &rgb, &n, &w, &h, &fps) == 1,
              "tela_get_preview_frames rejects null engine");
      require(tela_error(nullptr) && std::string_view(tela_error(nullptr)).find("NULL") != std::string_view::npos,
              "null engine populates tela_error(NULL)");
    }

    {
      const fs::path root = temp_dir("h3_preview_tae");
      fs::create_directories(root / "vae_approx");
      fs::create_directories(root / "vae");

      const fs::path valid_file = root / "vae_approx" / "taeh3.safetensors";
      const fs::path wrong_file = root / "vae" / "taeh3_2d.safetensors";
      write_minimal_taeh3_header(valid_file);
      write_non_taeh3(wrong_file);

      require(tae::Decoder::is_taeh3_file(valid_file), "valid taeh3 header accepted");
      require(!tae::Decoder::is_taeh3_file(wrong_file), "non-taeh3 2d header rejected");
      require(!tae::Decoder::is_taeh3_file(root / "missing.safetensors"), "missing file rejected");

      require(model::find_default_preview_tae(root) == valid_file, "prefers vae_approx/taeh3.safetensors");

      // Header-only file passes is_taeh3_file probe but fails full load (simulating corrupt/truncated auto TAE).
      require(!check::error_of([&] { (void)tae::Decoder::load(valid_file); }).empty(),
              "truncated taeh3 file throws on load so auto path can catch and fall back");

      fs::remove(valid_file);
      const fs::path fallback_vae = root / "vae" / "taeh3.safetensors";
      write_minimal_taeh3_header(fallback_vae);
      require(model::find_default_preview_tae(root) == fallback_vae, "falls back to vae/taeh3.safetensors");

      require(!check::error_of([&] { (void)tae::Decoder::load(wrong_file); }).empty(),
              "loading invalid taeh3 file throws");

      fs::remove_all(root);
    }
  });
}
