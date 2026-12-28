// audio_encode.h -- native MiniMax-H3 audio VAE encoder (P0-3).
//
// Released architecture: FP32 DAC-lineage Conv1d trunk + Snake1d + dilated
// residual units + stride downsample, followed by the causal-attention `pre_block`
// and the posterior `mean_proj` head.  Audio is mono per batch item; stereo is
// passed as batch=2 at 32 kHz.  The waveform is right-padded to a multiple of
// hop_length=800, matching AutoencoderKLMiniMaxH3Audio.encode.  MiniMax-H3 always
// consumes the posterior *mean* (logs_proj is not evaluated by the reference
// pipeline), so this encoder returns that mean and the normalized channel-major
// rows used by the packed layout.
#pragma once

#include <string>
#include <vector>

#include "l0.h"

namespace audio {

struct EncoderOptions {
    int card = 0;                     // audio encoder is single-card (or CPU pre_block)
    bool normalize_rows = true;       // apply latents_mean/std to rows
    bool keep_trunk = false;          // expose pre_block input for diagnostics
    std::string kernels = "build/kernels/audio_dg2.bin";
};

struct EncoderStats {
    double weights_s = 0;
    double init_s = 0;
    double conv_s = 0;
    double pre_s = 0;
    int samples = 0;
    int padded_samples = 0;
};

struct EncoderOutput {
    // Model-space posterior mean, layout [batch][32][latent_frames].
    std::vector<float> mean;
    // Normalized channel-major rows, layout [batch*latent_frames][32].  Empty
    // when EncoderOptions::normalize_rows is false.
    std::vector<float> rows;
    // Optional pre-block trunk, layout [batch][2048][latent_frames].
    std::vector<float> trunk;
    int batch = 0;
    int channels = 32;
    int latent_frames = 0;
};

// Encode a 32 kHz waveform.  `waveform` is f32 [batch][samples], batch=2 for
// stereo; no resampling or media decoding is done here.  Returns false with a
// concrete error for bad geometry or unsupported inputs.
bool encode_audio(Ze &ze, const std::string &audio_dir, const float *waveform,
                  int batch, int samples, const EncoderOptions &opt,
                  EncoderOutput &out, EncoderStats &st, std::string &err);

}  // namespace audio
