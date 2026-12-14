#include "models/h3/pipeline/internal.h"

#include "core/log.h"
#include "core/perf.h"
#include "engine/inpaint.h"
#include "models/common/sampler.h"
#include "models/common/vram.h"
#include "models/h3/dit_graph.h"
#include "models/h3/latent_upscaler.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tela::models::h3 {
namespace {

int round_to_32(double v) noexcept { return std::max(32, int(std::nearbyint(v / 32.0)) * 32); }

bool has_explicit_knot_list(const model::Options& opts) noexcept {
  return opts.has_explicit_knots && opts.pack.knots.size() >= 2;
}

std::vector<float> build_split_full_schedule(const model::Options& opts, const model::StepHead& head, int total) {
  if (has_explicit_knot_list(opts)) {
    if (int(opts.pack.knots.size()) - 1 != total) {
      throw engine::ValidationError(
          std::format("latent-upscaler: explicit --knots has {} steps, expected {}+{}={}",
                      int(opts.pack.knots.size()) - 1, opts.latent_upscaler.stage1_steps,
                      opts.latent_upscaler.stage2_steps, total),
          "latent-upscaler");
    }
    return opts.pack.knots;
  }
  if (opts.steps > 0 && opts.steps != total) {
    throw engine::ValidationError(std::format("latent-upscaler: --steps {} does not match {}+{}={}", opts.steps,
                                              opts.latent_upscaler.stage1_steps, opts.latent_upscaler.stage2_steps,
                                              total),
                                  "latent-upscaler");
  }
  if (total == 6 && head.kind == model::HeadKind::plain && opts.steps == 0 &&
      opts.pack.sampler != model::Sampler::piflow) {
    return {1.0f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.0f};
  }
  const float final_scale =
      (head.kind == model::HeadKind::horizon_basis) ? head.default_final_step_scale : 0.5f;
  return model::shifted_schedule(total, opts.pack.shift_video, 1.0f, final_scale);
}

std::vector<float> unscale_audio_latent(std::span<const float> audio, float audio_scale) {
  std::vector<float> out(audio.begin(), audio.end());
  if (audio_scale != 1.0f && audio_scale != 0.0f) {
    const float inv = 1.0f / audio_scale;
    for (float& v : out) v *= inv;
  }
  return out;
}

}

std::pair<int, int> resolve_upscale_target_size(const model::LatentUpscalerSpec& spec, int src_w, int src_h) {
  if (spec.width > 0 && spec.height > 0) return {spec.width, spec.height};
  return {round_to_32(double(src_w) * spec.scale), round_to_32(double(src_h) * spec.scale)};
}

void check_latent_upscaler_guards(const model::Options& parsed, const engine::Options& common) {
  const auto& lu = parsed.latent_upscaler;
  if (parsed.mixed.reuse_switch && !parsed.mixed.packed)
    throw engine::ValidationError("reusing the switch requires packed attention", "mixed-switch");
  if (parsed.mixed.packed && (parsed.mixed.mask.empty() || !parsed.mixed.key.empty()))
    throw engine::ValidationError("packed attention requires a mask and cannot use a K/V key", "mixed-attention");
  if (!parsed.mixed.key.empty() && parsed.mixed.mask.empty())
    throw engine::ValidationError("mixed-key requires mixed-mask", "mixed-key");
  if (parsed.mixed.enabled()) {
    if (!parsed.mixed.capture.empty() && !parsed.mixed.mask.empty())
      throw engine::ValidationError("use dense calibration or a mixed mask separately", "mixed-capture");
    if (!lu.active() || lu.mode != model::LatentUpscaleMode::split || lu.stage2_steps < 1 ||
        lu.split_sigma > 0 || lu.width || lu.scale != 2.f || parsed.pack.sampler != model::Sampler::lcm)
      throw engine::ValidationError("mixed resolution requires LCM and --latent-upscaler <name>:N+M:x2 with M >= 1",
                                    "latent-upscaler");
    if (parsed.window_frames > 0 || !parsed.controlnet.path.empty() || !parsed.dwd_adapter.empty() ||
        !parsed.canvas.empty() || parsed.pack.keyframe_until > 0 || !parsed.capture_hessians.empty() ||
        parsed.cfg_scale > 1.f || !parsed.pack.guidance.is_default() || common.preview == engine::PreviewMode::on)
      throw engine::ValidationError("mixed resolution requires one window, CFG 1, no control, DWD, edit or preview",
                                    "mixed-mask");
  }
  if (lu.active() && common.upscaler.has_value())
    throw engine::ValidationError("latent-upscaler: cannot be combined with pixel --upscaler", "latent-upscaler");
  if (parsed.stop_after_step > 0 && common.upscaler.has_value())
    throw engine::ValidationError("stop-after-step: cannot be combined with pixel --upscaler", "stop-after-step");
  if (lu.active() && lu.mode == model::LatentUpscaleMode::upscale_only && !parsed.dwd_adapter.empty())
    throw engine::ValidationError(
        "latent-upscaler: upscale-only mode cannot be combined with --dwd-adapter (add :<S1>+<S2> or :denoise=<d>)",
        "latent-upscaler");
  if (lu.active() && (parsed.stop_after_step > 0 || parsed.pack.resume_step > 0))
    throw engine::ValidationError("latent-upscaler: cannot be combined with --stop-after-step or --resume-step",
                                  "latent-upscaler");
  if (lu.active() && (parsed.pack.is_remake || parsed.pack.has_audio_window()))
    throw engine::ValidationError("latent-upscaler: cannot be combined with --remake or --audio START-END window",
                                  "latent-upscaler");
  const bool has_knots = has_explicit_knot_list(parsed);
  if (lu.active() && lu.mode == model::LatentUpscaleMode::split) {
    if (parsed.pack.denoise < 1.f - 1e-6f)
      throw engine::ValidationError("latent-upscaler: :<S1>+<S2> split mode cannot be combined with --denoise < 1.0",
                                    "latent-upscaler");
    const int total = lu.stage1_steps + lu.stage2_steps;
    if (!has_knots && parsed.steps > 0 && parsed.steps != total)
      throw engine::ValidationError(std::format("latent-upscaler: --steps {} does not match {}+{}={}", parsed.steps,
                                                lu.stage1_steps, lu.stage2_steps, total),
                                    "latent-upscaler");
    if (has_knots && int(parsed.pack.knots.size()) - 1 != total)
      throw engine::ValidationError(std::format("latent-upscaler: --knots has {} steps, expected {}+{}={}",
                                                int(parsed.pack.knots.size()) - 1, lu.stage1_steps, lu.stage2_steps,
                                                total),
                                    "latent-upscaler");
    if (lu.split_sigma > 0.f && has_knots &&
        !(lu.split_sigma < parsed.pack.knots[std::size_t(lu.stage1_steps - 1)]))
      throw engine::ValidationError("latent-upscaler: :split sigma must be < stage1 final sigma", "latent-upscaler");
  }
  const int known_steps = has_knots ? int(parsed.pack.knots.size()) - 1 : (parsed.steps > 0 ? parsed.steps : 0);
  if (parsed.stop_after_step > 0 && known_steps > 0 && parsed.stop_after_step >= known_steps)
    throw engine::ValidationError(
        std::format("stop-after-step={} must be < total steps ({})", parsed.stop_after_step, known_steps),
        "stop-after-step");
  if (parsed.pack.resume_step > 0) {
    if (parsed.canvas.empty() || !is_latent_canvas_path(parsed.canvas))
      throw engine::ValidationError("resume-step: requires a latent --canvas <file.safetensors>", "resume-step");
    if (parsed.pack.denoise < 1.f - 1e-6f)
      throw engine::ValidationError("resume-step: cannot be combined with --denoise < 1.0", "resume-step");
    if (known_steps > 0 && parsed.pack.resume_step >= known_steps)
      throw engine::ValidationError(
          std::format("resume-step={} must be < total steps ({})", parsed.pack.resume_step, known_steps),
          "resume-step");
  }
}

TwoStagePlan plan_two_stage_schedule(const model::Options& opts, const model::StepHead& head,
                                     const plan::Settings& attention) {
  const model::LatentUpscalerSpec& spec = opts.latent_upscaler;
  TwoStagePlan p{};
  if (!spec.active()) return p;
  p.active = true;

  if (spec.mode == model::LatentUpscaleMode::upscale_only) {
    p.stage1_knots = opts.pack.knots;
    return p;
  }
  p.stage2_attention = attention;
  p.stage2_attention.warmup = spec.spark_warmup.value_or(attention.warmup);
  if (spec.mode == model::LatentUpscaleMode::refine) {
    p.stage1_knots = opts.pack.knots;
    p.stage2_knots = engine::inpaint::denoise_sigmas(opts.pack.knots, spec.denoise, opts.pack.shift_video);
    p.split_sigma = p.stage2_knots.front();
    return p;
  }

  const int s1 = spec.stage1_steps;
  const int s2 = spec.stage2_steps;
  const std::vector<float> full = build_split_full_schedule(opts, head, s1 + s2);
  const float default_split = full[std::size_t(s1)];
  const float sigma_split = (spec.split_sigma > 0.f) ? spec.split_sigma : default_split;
  if (spec.split_sigma > 0.f && !(sigma_split > 0.f && sigma_split < full[std::size_t(s1 - 1)])) {
    throw engine::ValidationError(std::format("latent-upscaler: split={:g} must be in (0, {:.4f})", sigma_split,
                                              full[std::size_t(s1 - 1)]),
                                  "latent-upscaler");
  }

  p.stage1_stop_after_step = s1;
  p.split_sigma = sigma_split;
  if (spec.split_sigma > 0.f) {
    p.stage1_knots.assign(full.begin(), full.begin() + s1);
    p.stage1_knots.push_back(sigma_split);
    p.stage1_knots.push_back(0.f);
    if (s2 == 1) {
      p.stage2_knots = {sigma_split, 0.f};
    } else {
      const float final_scale =
          (head.kind == model::HeadKind::horizon_basis) ? head.default_final_step_scale : 0.5f;
      p.stage2_knots = model::shifted_schedule(s2, opts.pack.shift_video,
                                               model::shift_sigma(sigma_split, opts.pack.shift_video, 1.0f),
                                               final_scale);
      p.stage2_knots.front() = sigma_split;
    }
  } else {
    p.stage1_knots = full;
    p.stage2_knots.assign(full.begin() + s1, full.end());
  }
  if (opts.mixed.enabled()) {
    if (p.stage2_knots.empty() || p.stage2_knots.back() != 0.f)
      throw engine::ValidationError("mixed resolution requires a schedule ending at zero", "knots");
    if (!opts.mixed.reuse_switch) ++p.stage1_stop_after_step;
  }
  return p;
}

void check_two_stage_upfront(const model::Options& opts, const model::Model& model, RenderState& s) {
  if (std::any_of(opts.guide_clips.begin(), opts.guide_clips.end(), [](const engine::GuideClipSpec& gc) {
        return gc.mode == engine::AnchorMode::mask;
      }))
    throw engine::ValidationError("--extend cannot be combined with --latent-upscaler (use --extend <clip>:soft)",
                                  "extend");
  s.two_stage = plan_two_stage_schedule(opts, model.weights.head, s.eff_attn);
  if (opts.mixed.enabled()) {
    if (s.eff_pack.sampler != model::Sampler::lcm || !s.eff_pack.guidance.is_default() || s.eff.cfg_scale > 1.f)
      throw engine::ValidationError("mixed resolution requires explicit LCM without guidance", "sampler");
    if (!opts.mixed.capture.empty()) s.capture.emplace(opts.mixed.capture);
    const auto mode = opts.mixed.packed ? "packed" : opts.mixed.capture.empty() ? "dual" : "capture";
    perf::state().set_field(
        "mixed_resolution",
        std::format("attention={},switch={},qkv_chunk={},graph=off,spark_requested={},spark_policy={},cache=off",
                    mode, opts.mixed.reuse_switch ? "reuse" : "predict", s.eff_attn.qkv_chunk,
                    opts.attention.variant == plan::Variant::spark ? "on" : "off",
                    s.eff_attn.variant == plan::Variant::spark ? "on" : "off"));
  }
  const auto [w2, h2] = resolve_upscale_target_size(opts.latent_upscaler, s.geometry.width, s.geometry.height);
  s.two_stage.target_width = w2;
  s.two_stage.target_height = h2;
  s.eff_pack.knots = s.two_stage.stage1_knots;

  if (opts.latent_upscaler.mode == model::LatentUpscaleMode::upscale_only) return;

  tela_inputs eff2 = s.eff;
  eff2.width = w2;
  eff2.height = h2;
  engine::PackSettings pack2 = s.eff_pack;
  pack2.knots = s.two_stage.stage2_knots;
  pack2.denoise = 1.0f;
  pack2.resume_step = 0;
  if (!pack2.sheet_megapixels) {
    pack2.sheet_megapixels = double(s.geometry.width) * double(s.geometry.height) / (1024.0 * 1024.0);
  }
  if (opts.latent_upscaler.mode == model::LatentUpscaleMode::refine && pack2.audio_mode == engine::AudioMode::generate)
    pack2.audio_mode = engine::AudioMode::locked_latent;
  const bool drop_kf = pack2.keyframe_until > 0.f && pack2.knots.front() < pack2.keyframe_until;
  if (drop_kf) {
    pack2.pins.clear();
    pack2.keyframe_until = 0.f;
  }
  const engine::Geometry g2 = engine::geometry(eff2, pack2, (drop_kf || s.keyframes.empty()) ? nullptr : &s.keyframes);
  if (!opts.mixed.mask.empty())
    s.two_stage.selection = model::mixed::prepare(opts.mixed, g2.video_t, g2.height / 16, g2.width / 16);
  const int steps2 = std::max(1, int(pack2.knots.size()) - 1);
  const engine::WindowPlan wplan2 = plan_h3_windows(opts, model, g2, s.refmod_blocks, s.two_stage.stage2_attention,
                                                    steps2, eff2.cfg_scale, !opts.dwd_adapter.empty(),
                                                    s.two_stage.selection.dropped_rows());
  engine::check_render_compat(
      g2, wplan2,
      {.has_dwd_adapter = !opts.dwd_adapter.empty(),
       .cfg_scale = eff2.cfg_scale,
       .keyframe_until = pack2.keyframe_until,
       .ref_tokens_mode = opts.codec_opsd.mode,
       .has_ref_mask = !opts.codec_opsd.ref_mask.empty(),
       .audio_mode = pack2.audio_mode,
       .audio_window = pack2.audio_window,
       .sampler = pack2.sampler,
       .window_blend = opts.window_blend,
       .steps = steps2,
       .guide_clips = opts.guide_clips});
}

std::vector<float> enlarge(const model::Options& opts, model::Model& model, RenderState& s,
                           const std::vector<float>& coarse, int t, int h1, int w1, cudaStream_t stream) {
  const int h2 = s.two_stage.target_height / 16;
  const int w2 = s.two_stage.target_width / 16;
  model.arena.release();
  if (model.graph_cache) model.graph_cache->clear();

  const std::size_t mapped = model.heap.mapped() + model.branch_heap.mapped();
  const std::size_t avail_no_evict =
      vram::usable_bytes_or_fallback(opts.device, mapped + model.arena.capacity(), opts.vram_budget_bytes, mapped);
  const std::size_t avail_after_park =
      vram::usable_bytes_or_fallback(opts.device, mapped + model.arena.capacity(), opts.vram_budget_bytes, 0);

  model::UpscaleExecOpts exec{};
  exec.device = opts.device;
  exec.arena = &model.arena;
  exec.avail_no_evict_bytes = avail_no_evict;
  exec.avail_after_park_bytes = avail_after_park;
  exec.vram_budget_bytes = opts.vram_budget_bytes;
  exec.cancel_flag = s.relay.cancel;
  exec.on_release_peer_pins = [&] { release_dit_host_pins(model, stream); };
  exec.on_need_park = [&](std::size_t need) {
    ensure_vram(model, opts.device, opts.vram_budget_bytes, stream, need, std::size_t(256) << 20, "latent_upscaler");
  };

  const auto up_t0 = Clock::now();
  std::vector<float> video_up;
  {
    perf::Range nvtx_up("latent_upscale");
    video_up = model::LatentUpscaler::upscale(opts.latent_upscaler.checkpoint, coarse, t, h1, w1, h2, w2,
                                              exec, stream);
  }
  const double elapsed = since_ms(up_t0);
  s.upscale_ms += elapsed;
  s.dit_peak_bytes = std::max({s.dit_peak_bytes, model.heap.mapped() + model.branch_heap.mapped() + model.arena.capacity(),
                               engine::current_vram_used_bytes(opts.device)});
  log("latent_upscaler", std::format("src={}x{} dst={}x{} t={} ms={:.1f}", w1 * 16, h1 * 16, w2 * 16, h2 * 16, t,
                                     elapsed));

  model.arena.release();
  if (model.graph_cache) model.graph_cache->clear();

  return video_up;
}

void finish_mixed(const model::Options& opts, model::Model& model, RenderState& s, model::Result& result,
                  cudaStream_t stream) {
  const auto& g = s.request.mixed.grid;
  model::mixed::scatter(g, result.video, false, s.mixed.coarse);
  auto fine = enlarge(opts, model, s, s.mixed.coarse, g.t, g.h * model::patch, g.w * model::patch, stream);
  model::mixed::scatter(g, result.video, true, fine);
  result.video = std::move(fine);
}

bool run_latent_upscale_handoff(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                                model::Result& stage1_res, cudaStream_t stream, RenderState& s,
                                engine::RenderResult& out) {
  if (!s.two_stage.active) return false;

  const int t = s.request.video_t;
  const int h1 = s.request.video_h;
  const int w1 = s.request.video_w;
  const int h2 = s.two_stage.target_height / 16;
  const int w2 = s.two_stage.target_width / 16;

  auto video_up = enlarge(opts, model, s, stage1_res.video, t, h1, w1, stream);
  if (opts.latent_upscaler.mode == model::LatentUpscaleMode::upscale_only) {
    stage1_res.video = std::move(video_up);
    s.request.video_h = h2;
    s.request.video_w = w2;
    s.geometry.width = w2 * 16;
    s.geometry.height = h2 * 16;
    return false;
  }

  std::vector<float> audio_vae;
  if (!stage1_res.audio.empty() && s.request.audio_t > 0) {
    audio_vae = unscale_audio_latent(stage1_res.audio, s.request.audio_scale);
  }

  if (!s.eff_pack.sheet_megapixels) {
    s.eff_pack.sheet_megapixels = double(s.geometry.width) * double(s.geometry.height) / (1024.0 * 1024.0);
  }
  s.eff.width = s.two_stage.target_width;
  s.eff.height = s.two_stage.target_height;
  s.eff.seed += 1;
  s.eff_pack.knots = s.two_stage.stage2_knots;
  s.eff_attn = s.two_stage.stage2_attention;
  if (opts.latent_upscaler.spark_warmup)
    perf::state().set_field("latent_refine", std::format("spark_requested={},warmup={:g}",
                            opts.attention.variant == plan::Variant::spark ? "on" : "off", s.eff_attn.warmup));
  s.eff_pack.denoise = 1.0f;
  s.eff_pack.resume_step = 0;
  if (opts.latent_upscaler.mode == model::LatentUpscaleMode::refine &&
      s.eff_pack.audio_mode == engine::AudioMode::generate && !audio_vae.empty()) {
    s.eff_pack.audio_mode = engine::AudioMode::locked_latent;
  }

  s.canvas = {};
  s.canvas.active = true;
  s.canvas.frames = s.geometry.frames;
  s.canvas.width = s.eff.width;
  s.canvas.height = s.eff.height;
  s.canvas.encoded.latent = std::move(video_up);
  s.canvas.encoded.t = t;
  s.canvas.encoded.h = h2;
  s.canvas.encoded.w = w2;
  if ((s.eff_pack.audio_mode == engine::AudioMode::generate ||
       s.eff_pack.audio_mode == engine::AudioMode::locked_latent) &&
      !audio_vae.empty()) {
    s.canvas.encoded.audio_latent = std::move(audio_vae);
    s.canvas.encoded.audio_t = s.request.audio_t;
  }

  if (!opts.mixed.mask.empty()) {
    s.mixed.coarse = std::move(stage1_res.video);
    s.mixed.noisy = std::move(stage1_res.switch_video);
    const auto& layout = s.request.layout;
    const auto first = layout.positions.begin() + 3LL * layout.engine_row[layout.segments.back().begin];
    s.mixed.positions.assign(first, first + 3LL * (layout.segments.back().end - layout.segments.back().begin));
  }
  engine::Encoded enc2 = std::move(*s.stage2_encoded);
  s.stage2_encoded.reset();
  const bool drop_kf = s.eff_pack.keyframe_until > 0.f && s.eff_pack.knots.front() < s.eff_pack.keyframe_until;
  if (drop_kf) {
    enc2.keyframes.clear();
    s.guide_clip_keyframes.clear();
    s.keyframes = {};
    s.eff_pack.pins.clear();
    s.eff_pack.keyframe_until = 0.f;
  }
  s.geometry = engine::geometry(s.eff, s.eff_pack, s.keyframes.empty() ? nullptr : &s.keyframes);
  {
    ScopeGuard fin_enc{[&] { codecs.finish_encode(); }};
    if (!drop_kf && !s.keyframes.empty()) {
      const std::size_t kf_need = codecs.encode_scratch_bytes(s.geometry, false, false, false, false, true);
      ensure_vram(model, opts.device, opts.vram_budget_bytes, stream, kf_need, std::size_t(256) << 20,
                  "stage2_keyframes");
      const auto kf_t0 = Clock::now();
      enc2.keyframes = codecs.encode_keyframes(s.keyframes, s.geometry, model.arena, stream);
      out.encode_ms += since_ms(kf_t0);
    }
    if (!drop_kf && !opts.guide_clips.empty())
      encode_guide_clips(opts, model, codecs, s, stream, out);
  }

  const int steps2 = std::max(1, int(s.eff_pack.knots.size()) - 1);
  s.wplan = plan_h3_windows(opts, model, s.geometry, s.refmod_blocks, s.eff_attn, steps2, s.eff.cfg_scale,
                            !opts.dwd_adapter.empty(), s.two_stage.selection.dropped_rows());
  const std::size_t eff_budget = effective_budget_bytes(model, opts.device, opts.vram_budget_bytes);
  pack_request_from_encoded(opts, model, codecs, enc2, s.stage2_has_guide, s.stage2_is_pcrg,
                            s.stage2_gazes ? &*s.stage2_gazes : nullptr, s.stage2_gaze_ms, eff_budget, stream, s, out);
  s.request.mixed_experiment = opts.mixed.enabled();
  if (s.capture) s.request.capture = {s.capture->fine(), 0, 2};
  if (opts.mixed.reuse_switch) engine::renoise_switch(s.request, s.mixed);
  if (!opts.mixed.mask.empty()) model::mixed::pack(s.request, std::move(s.two_stage.selection), s.mixed);
  if (!s.wplan.is_windowed()) {
    s.request.dwd_adapter = opts.dwd_adapter;
    s.request.stop_after_step = 0;
  } else {
    s.wpacked.base_request.dwd_adapter = opts.dwd_adapter;
    s.wpacked.base_request.stop_after_step = 0;
  }
  return true;
}

}
