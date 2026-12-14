#include "check.h"
#include "models/h3/options.h"
#include "models/h3/tae.h"
#include "synth_safetensors.h"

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

      const model::Options off = parse_opts({"preview-tae=off"});
      require(off.preview_tae.empty(), "preview-tae=off clears path");
      require(off.has_explicit_preview_tae, "preview-tae=off sets explicit flag");

      const model::Options none = parse_opts({"preview_tae=none"});
      require(none.preview_tae.empty(), "preview_tae=none clears path");

      const model::Options custom = parse_opts({"preview-tae=custom_taeh3.safetensors"});
      require(custom.preview_tae == "custom_taeh3.safetensors", "explicit preview-tae filename");
      require(custom.has_explicit_preview_tae, "explicit preview-tae sets flag");

      require(def.preview_fps == 0.f, "default preview_fps must be 0 (auto)");
      require(parse_opts({"preview-fps=12"}).preview_fps == 12.f, "preview-fps=12");
      require(parse_opts({"preview-fps=24"}).preview_fps == 24.f, "preview-fps=24");
      require(parse_opts({"preview-fps=auto"}).preview_fps == 0.f, "preview-fps=auto");
      require(parse_opts({"preview-fps=full"}).preview_fps == 0.f, "preview-fps=full");
      require(!check::error_of([] { (void)parse_opts({"preview-fps=0"}); }).empty(), "preview-fps=0 rejected");
      require(!check::error_of([] { (void)parse_opts({"preview-fps=30"}); }).empty(), "preview-fps=30 rejected");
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

      fs::remove(valid_file);
      const fs::path fallback_vae = root / "vae" / "taeh3.safetensors";
      write_minimal_taeh3_header(fallback_vae);
      require(model::find_default_preview_tae(root) == fallback_vae, "falls back to vae/taeh3.safetensors");

      bool threw = false;
      try {
        (void)tae::Decoder::load(wrong_file);
      } catch (const std::exception&) {
        threw = true;
      }
      require(threw, "loading invalid taeh3 file throws");

      fs::remove_all(root);
    }
  });
}
