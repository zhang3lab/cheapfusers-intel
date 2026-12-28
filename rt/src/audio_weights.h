// audio_weights.h -- f32 weights of the MiniMax-H3 audio VAE decoder, laid out for
// im2col + oneDNN GEMM.
//
// Only the decode path is loaded (`dec_in_proj` + `decoder`): `pre_block`, the
// encoder and the 1x1 `mean_proj` / `logs_proj` heads are not used (the reference
// `decode()` is dec_in_proj -> BigVGAN, see RESEARCH_vae_decode §3.4).
//
// Every `weight_norm` pair (weight_g / weight_v) is folded once in f32:
//   w[o] = g[o] * v[o] / ||v[o]||_2      (norm over all dims but the first)
// and the convolution weights are transposed to the GEMM layout:
//   conv1d  [co][ci][k]  -> [ci*k + j][co]      A[t][ci*k+j] = x[ci][t + j*dil - pad]
//   convT   [ci][co][k]  -> per output phase: [ci*kp + j'][co], taps reversed
// A ConvTranspose1d is `stride` plain convolutions (one per phase), each writing
// the output columns j = joff + stride*t.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace audio {

constexpr int kStages = 7;
constexpr int kBlocksPerStage = 3;
constexpr int kBlocks = kStages * kBlocksPerStage;
constexpr int kResTaps[3] = {3, 7, 11};          // resblock_kernel_sizes
constexpr int kDil[3] = {1, 3, 5};               // resblock_dilation_sizes
constexpr int kLatCh = 32, kLatFrames = 320;     // 8 s default at 40 latents/s; decoder buffers scale with lat_frames
constexpr int kAudioCh = 2, kAudioLen = 256000;  // stereo, 32 kHz
constexpr int kFilterTaps = 12;                  // alias-free resampler taps

struct Conv {
    int ci = 0, co = 0, k = 0, dil = 1, pad = 0;
    int jstep = 1, joff = 0;      // out column j = joff + jstep * t
    int rows_pb = 0;              // convT phases: output positions per batch (t range)
    size_t woff = 0;              // arena offset of [ci*k][co]
    size_t boff = SIZE_MAX;       // arena offset of [co], or SIZE_MAX for no bias
    int K() const { return ci * k; }
};

struct ConvT {                    // one Conv per output phase
    int ci = 0, co = 0, k = 0, stride = 1, pad = 0;
    std::vector<Conv> phase;      // phase[p]: kp taps, joff = p - pad + stride*t0
};

struct Snake {                    // alias-free SnakeBeta with its two 12-tap filters
    int C = 0;
    size_t aoff = 0, boff = 0;    // exp(alpha), exp(beta), each [C]
    size_t upoff = 0, dnoff = 0;  // [kFilterTaps]
};

struct Block {                    // BigVGAN AMPBlock1: 3 dilations, each Snake-conv-Snake-conv
    Conv conv1[3], conv2[3];
    Snake act[6];                 // act[2d] before conv1[d], act[2d+1] before conv2[d]
};

struct Weights {
    std::vector<float> arena;     // every conv matrix / bias / snake param, flat f32
    Conv dec_in, pre, post;
    ConvT ups[kStages];
    Block blocks[kBlocks];
    Snake act_post;
    int C0 = 1024;                // decoder_dim
    int lat_frames = kLatFrames;  // generated latent frames (runtime geometry)
    int audio_len = kAudioLen;    // decoder output samples for those latents
    bool load(const std::string &audio_dir, std::string &err, int lat_frames_ = kLatFrames);
    float *at(size_t off) { return arena.data() + off; }
    const float *at(size_t off) const { return arena.data() + off; }
};

// audio_vae/config.json's latents_mean / latents_std, i.e. the normalisation the
// packed `a_x_out_48` rows use.
extern const float kLatMean[kLatCh], kLatStd[kLatCh];

// Packed audio rows [640][32] (channel-major: 2 stereo channels x 320 frames)
// -> the decoder's [2][32][320] input, denormalised.
void latents_from_rows(const float *rows, float *lat, int lat_frames = kLatFrames);

// The alias-free resampler paddings, from `ratio` and `ksize`:
//   upsample:   replicate pad `pad` both sides, cut [pad_left : -pad_right]
//   downsample: replicate pad (pad_left, ksize-1-pad_left), stride = ratio
void alias_free_geom(int ratio, int ksize, int &pad, int &pad_left, int &pad_right, int &dn_left);

}  // namespace audio
