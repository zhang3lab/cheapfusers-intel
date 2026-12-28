// vae_encode.h -- native MiniMax-H3 video VAE encoder (FP32, oneDNN Conv3d).
//
// The encoder is the released causal 3D CNN (`encoder.*` + `quant_conv.*`):
// causal temporal padding (kernel_t - 1 zero frames), reflected spatial padding,
// per-frame GroupNorm + SiLU, ResnetBlock3d/Downsample3d, and the official
// `clip_length=17`, `token_drop=3`, 256 px / 64 px tiled encode.  It is the
// conditioning path used for reference images and videos.
//
// P0 scope: fixed FP32, fixed architecture, single reference video/image at a
// time.  The input pixels are expected to be ImageNet-normalized f32 NCHW
// `(3, frames, height, width)`, i.e. the tensor the diffusers reference passes
// to `vae.encode`.  The output is the normalized posterior sample (or posterior
// mean), layout `(24, latent_frames, height/16, width/16)`, matching the packed
// conditioning rows in the fixtures.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "l0.h"

namespace vae {

enum class PosteriorMode {
    Sample = 0,  // official conditioning path: sample seed 42
    Mean = 1,    // deterministic posterior mean (debug / comparator only)
};

struct EncoderOptions {
    int cards = 1;                    // cards used for the official (clip, tile) units
    uint64_t seed = 42;               // posterior sample seed
    PosteriorMode posterior = PosteriorMode::Sample;
    bool round_to_f16 = true;         // official path rounds the sample to fp16
    bool normalize = true;            // apply latents_mean / latents_std
    bool use_tiling = true;           // official default: enabled
    int tile_size = 256;              // pixels, multiple of 16
    int tile_overlap = 64;            // pixels, multiple of 16
    std::string kernels = "build/kernels/vae_enc_dg2.bin";
    bool keep_moments = false;        // fill EncoderOutput::moments (pre-posterior)
};

struct EncoderStats {
    double weights_s = 0;             // checkpoint loader
    double init_s = 0;                // per-card engine/kernel/norm setup
    double encode_s = 0;              // tile units (includes weights/prim packing)
    double stitch_s = 0;              // host tiling blend
    double post_s = 0;                // posterior + normalization
    int cards = 0;                    // cards actually used
    int tiles = 0;                    // total official tile units scheduled
    int chunks = 0;                   // temporal clips
    int latent_frames = 0;            // after token_drop
};

struct EncoderOutput {
    // (24, latent_frames, height/16, width/16), C order.  Normalized when
    // EncoderOptions::normalize is true.
    std::vector<float> latents;
    // Optional raw (48, latent_frames, height/16, width/16) moments, filled when
    // the caller wants the pre-posterior tensor for a numerical comparison.
    std::vector<float> moments;
    int channels = 0;
    int latent_frames = 0;
    int height = 0;
    int width = 0;
};

// Encode one reference video / image.
//
// `pixels_nchw` is f32 `(3, frames, height, width)` in the VAE's ImageNet-
// normalized space.  A single frame takes the spatial-only path; multi-frame
// input is padded to a multiple of 17 by repeating the last frame, encoded in
// independent 17-frame clips, then trailing `token_drop=3` latent frames are
// removed.  The official tiling geometry is used by default.
//
// The caller keeps `ze` alive.  On failure `err` is populated; the function
// never falls back to a different geometry.
bool encode_video(Ze &ze, const std::string &vae_dir,
                  const float *pixels_nchw, int frames, int height, int width,
                  const EncoderOptions &opt, EncoderOutput &out, EncoderStats &st,
                  std::string &err);

}  // namespace vae
