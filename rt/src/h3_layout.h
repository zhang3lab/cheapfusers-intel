// h3_layout.h -- MiniMax-H3 ref2va packed layout, sigma schedule and noise math.
//
// Native counterparts of:
//   * diffusers MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence
//     (and SGLang minimax_h3_packed_sequence_ref2va_blocks)
//   * MiniMaxH3Scheduler.set_timesteps / minimax_h3_time_shift_sigmas
//   * patchify_video_latents and the CPU condition-noise mix
//
// Layout order: [text | keyframe conditions | reference blocks in request order |
// target audio | target video].  A video-bearing block packs its own audio rows
// immediately before its video rows.  The video/audio modality order used by the
// transformer (and by x_video/a_audio) puts condition rows first and target rows
// last.  Keyframe rows are a fl2va first/last-frame anchor on the target
// timeline: they sit immediately after text, use the target frame grid, and do
// not advance the shared audio/video rotary clock.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace h3 {

struct LayoutBlock {
    enum class Kind { Image, Audio, Video, Keyframe };
    Kind kind = Kind::Image;
    int latent_t = 0, latent_h = 0, latent_w = 0;   // image/video/keyframe (latent geometry)
    int audio_t = 0;                                // audio rows = 2*audio_t (0 = none)
    int frame_index = 0;                            // keyframe anchor: 0 = first, -1 = last
};

struct LayoutRun {
    int lo = 0, hi = 0;   // packed full-sequence rows [lo,hi)
    int row = 0;          // first modality row
};

struct LayoutInput {
    int text_len = 0;
    const int32_t *text_token_tags = nullptr;   // [text_len], 0/1
    int target_latent_t = 0, target_latent_h = 0, target_latent_w = 0;
    int target_audio_t = 0;
    int audio_channels = 2;
    int patch_t = 1, patch_h = 2, patch_w = 2;
    std::vector<LayoutBlock> keyframes;   // packed keyframe order (0 / -1 anchors)
    std::vector<LayoutBlock> blocks;      // request / packed reference order
};

struct Layout {
    int S_real = 0;
    std::vector<int32_t> tags;          // [S_real] 0 video, 1 text, 2 audio
    std::vector<double> positions;      // [S_real][3], fp64
    int n_cond_video = 0;               // reference visual rows (leading video rows)
    int n_cond_audio = 0;               // reference audio rows (leading audio rows)
    int target_video_start = 0;         // full packed row
    int target_audio_start = 0;         // full packed row
    int target_video_rows = 0;
    int target_audio_rows = 0;
    int n_video = 0, n_audio = 0;
    std::vector<int32_t> video_of, audio_of;   // [S_real] -> modality row, -1
    std::vector<int32_t> video_indices, audio_indices;   // modality order, full rows
    std::vector<LayoutRun> video_runs, audio_runs;
};

bool build_layout(const LayoutInput &in, Layout &out, std::string &err);

// MiniMaxH3Scheduler's shifted sigma grid: num_steps model evaluations ->
// num_steps+1 sigmas (or fewer if the fp32 shift collapses neighbours) and
// num_steps timesteps.  `shift` is the video/audio flow shift (12/3 defaults).
void generate_schedule(int num_steps, double shift, std::vector<float> &sigmas,
                       std::vector<float> &timesteps);

// Patchify a [channels][T][H][W] latent into transformer rows [N][C*pt*ph*pw]
// in frame-major, then h/w merge-block order.  Row elements are C, pt, ph, pw.
bool patchify_video_latent(const float *latent, int channels, int t, int h, int w,
                           int patch_t, int patch_h, int patch_w,
                           std::vector<float> &rows, std::string &err);

// Torch scale_noise(clean, t, noise) = t*clean + (1-t)*noise.  The H3 pipeline
// passes t as a float32 tensor, so (1-t) is a float32 subtraction and the two
// products are kept separate (no fused multiply-add).
struct NoiseMix {
    float t = 0.0f, omt = 0.0f;
    explicit NoiseMix(double timestep) : t(float(timestep)), omt(1.0f - float(timestep)) {}
    float apply(float clean, float noise) const {
        // Keep the two products separate: torch performs two multiply kernels and
        // an add, not a fused multiply-add.
        volatile float a = t * clean;
        volatile float b = omt * noise;
        return a + b;
    }
};

}  // namespace h3
