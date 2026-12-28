// h3_input_pack.h -- the clean conditioning pack consumed by the DiT phase.
//
// Written by the encode phase after the Qwen tower and the VAE encoders have
// run, and read by RealCase in "input pack" mode.  The pack carries the text
// stream, the clean reference latents/audio rows, target geometry and the
// sampling parameters.  The packed layout, the sigma schedules and the initial
// (condition + target) noise are built natively in RealCase, not stored here.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "h3_layout.h"

namespace h3 {

struct InputPackRef {
    enum class Kind { Image = 0, Video = 1, Audio = 2 };
    Kind kind = Kind::Image;
    int latent_t = 0, latent_h = 0, latent_w = 0;   // image/video
    std::vector<float> latent;                      // [24][T][H][W]
    int audio_t = 0;                                // per-channel latent frames
    std::vector<float> audio_rows;                  // [2*audio_t][32]
    int frame_index = 0;                            // keyframes: 0 first, -1 last
};

struct InputPack {
    std::string task;
    int text_tokens = 0;
    std::vector<int32_t> text_token_tags;   // [text_tokens]
    std::vector<float> prompt_embeds;       // [text_tokens][text_dim]
    int target_frames = 0, target_fps = 24, target_height = 0, target_width = 0;
    double target_duration = 0.0;
    int target_latent_t = 0, target_latent_h = 0, target_latent_w = 0;
    int target_audio_t = 0;
    std::vector<InputPackRef> keyframes;   // fl2va first/last anchors, packed order
    std::vector<InputPackRef> refs;
    int seed = 42;
    int num_inference_steps = 50;
    double flow_shift = 12.0;
    double audio_flow_shift = 3.0;
    double imgvid_cond_noise_aug = 0.999;
    double audio_cond_noise_aug = 1.0;
};

bool load_input_pack(const std::string &dir, InputPack &pack, std::string &err);
bool write_input_pack(const std::string &dir, const InputPack &pack, std::string &err);

// Shared by the DiT phase and the offline pack tests.
bool build_layout_from_pack(const InputPack &pack, Layout &layout, std::string &err);
// Normalizes --noise-policy: "auto" (task default), "diffusers" (shared
// diffusers order) or "sglang" (SGLang canonical independent generators).
bool normalize_noise_policy(const std::string &value, std::string &normalized);
// Draws condition noise, target video noise and target audio noise.  With
// policy "auto", t2va/fl2va use the SGLang independent-generator policy and
// ref2va uses the diffusers shared condition -> video -> audio order.
bool build_initial_noise(const InputPack &pack, const Layout &layout, int patch_t, int patch_h,
                         int patch_w, int video_row_width, std::vector<float> &x_video,
                         std::vector<float> &a_audio, std::string &err,
                         const std::string &noise_policy = "auto");

}  // namespace h3
