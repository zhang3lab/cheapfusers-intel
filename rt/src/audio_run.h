// audio_run.h -- MiniMax-H3 audio VAE decoder in rt (M4-C).
//
// The decode path only (RESEARCH_vae_decode §3.4): `dec_in_proj` -> BigVGAN
// decoder -> clamp.  No attention (the causal-attention `pre_block` is on the
// *encode* side).  Everything is f32: fp16 decodes at 46 dB SNR and the Xe fp16
// depthwise conv is broken on long sequences (§5.2).
//
// One stereo clip is 2 x 320 latents -> 2 x 256000 samples at 32 kHz (8 s).
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "audio_weights.h"
#include "gemm.h"
#include "l0.h"

namespace audio {

struct Runner {
    Ze *ze = nullptr;
    Card *card = nullptr;
    Gemm *gemm = nullptr;
    Weights W;
    Module mod;
    Buf wdev;                  // the whole arena on the device
    Buf A, C, up;              // im2col chunk, GEMM output, 2x-length alias-free scratch
    Buf b[7];                  // stage buffers [nb][C][L] (see kBufFloats)
    Kernel k_im2col, k_store, k_snake, k_ups, k_dn, k_add, k_scale, k_copy;
    int nb = kAudioCh;         // stereo clips are decoded as 2 independent mono signals
    // debug: called with (tag, device pointer, channels, length) after each stage
    std::function<void(const char *, const float *, int, int)> on_stage;
    double acc_conv = 0, acc_af = 0, acc_misc = 0;   // ms, per-op-class totals
    double acc_up = 0, acc_snake = 0, acc_dn = 0;

    // max [nb][C][L] over the stages is 2 x 8 x 256000; the alias-free scratch is
    // twice that (the resampler runs at 2x the stage length)
    static constexpr int kBufFloats = 2 * 8 * 256000;
    static constexpr int kUpFloats = 2 * kBufFloats;
    bool init(Ze &z, Card &c, Gemm &g, const std::string &audio_dir, const char *bins,
              std::string &err, int lat_frames = kLatFrames);
    // lat: host [2][32][lat_frames] (denormalised), out: host [2][lat_frames*800]
    void decode(const float *lat, float *out);
    // D2H one stage buffer (debug helper for the test)
    void read(const float *dev, int C, int L, std::vector<float> &out);

  private:
    // one conv: C[t][co] = im2col(x)[t][ci*k] * W + bias, then out[co][joff+jstep*t]
    void conv(const Conv &c, const float *x, float *y, int L_in, int rows_pb, int out_len, bool add,
              float scale, bool clamp);
    void alias_free(const Snake &S, const char *tag, const float *x, float *y, int C, int L);
    void snake(const Snake &S, float *x, int C, int L);
    void add(float *a, const float *bb, size_t n, float scale);
    void scale(float *a, size_t n, float s);
    void copy(float *a, const float *bb, size_t n);
    float *wa(size_t off) { return static_cast<float *>(wdev.p) + off; }
};

}  // namespace audio
