// vae_run.h -- the VAE decode pipeline shared by M3/M4.
//
// Owns the two weight images (host build -> device, chunked), the kernels and the
// activation buffers, and runs one 36-block tile clip:
//
//   set_z()        un-patchified latent slice -> proj_in (post_quant_conv folded)
//                  + register/cls suffix
//   block(b)       one transformer block  (36 of them)
//   norm_out_proj()  norm_out -> proj_out  [rows][3072] f32, bias included
//   tile_blend()   one clip's 28 frames -> the tile's 192-frame buffer, with the
//                  reference `_decode`'s 5-frame temporal cross-fade
//
// A "clip" is 7 latent frames (5 + token_overlap 2) and decodes to 28 pixel
// frames; the reference keeps frames [3,20) as the clip's 17 new frames and
// [23,28) as the overlap blended into the next clip (see RESEARCH_vae_decode §3.3).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gemm.h"
#include "l0.h"
#include "vae_attn.h"
#include "vae_weights.h"

namespace vae {

// Per-stage timers for VAE_PROF=1 (nanoseconds accumulate in block()).
extern double g_prof[8];

// Latent normalisation of the released checkpoint (`vae/config.json`); the packed
// x_out rows are in this normalised space.
extern const float kLatMean[kLatent], kLatStd[kLatent];

constexpr int kClipLatents = 7;                          // 5 + token_overlap(2)
constexpr int kClipFrames = 28;                          // 7 latents * temporal 4
constexpr int kFramePrePad = 3;                          // (-17) % 4
constexpr int kChunkFrames = 20;                         // tokens_chunk_size(5) * 4
constexpr int kFrameOverlap = 5;                         // 2*4 - 3
constexpr int kNewFrames = kChunkFrames - kFramePrePad;  // 17 frames per clip
constexpr int kClips = 11;                               // 57 latents / 5
constexpr int kTileFrames = kClips * kNewFrames + kFrameOverlap;   // 192
// Per-clip row block: 1792 tokens + 5 suffix rows, then 27 zero rows so that the
// last key tile (57 tiles x 32 keys = 1824 keys) is exact.  `kClipRows` is the row
// stride of one clip inside the activation buffers; a pass runs `kClipsPerPass`
// clips through the same block GEMMs (M = 2 x 1824 = 3648) so the 128 MiB of
// block weights is amortised over twice the tokens (RESEARCH §17.7).  Measured:
// 4 clips (M=7296) gives no further gain - the GEMM is weight-bound only up to 2.
constexpr int kRowsPerClip = 1797;
constexpr int kClipRows = 1824;
constexpr int kClipsPerPass = 2;
constexpr int kMaxRows = kClipsPerPass * kClipRows;
constexpr int kTilePx = 256;                             // one 256 px tile side
constexpr int kTilePixels = kTilePx * kTilePx;
constexpr int kTileLat = 16;                             // 16x16 latent cells
constexpr int kRatio = 16;                               // spatial compression
constexpr int kLatFrames = 57;                           // 57 latents -> 192 frames
constexpr int kLatH = 48, kLatW = 84;                    // this case: 768x1344 px

// Packed rows [skip_first+lat_frames][(H/2)(W/2) patches][96] ->
// z [24][lat_frames][H][W] (denormalised).  `latent_h/latent_w` default to the
// 768x1344 case; the decoder passes the target's own latent geometry.
// `skip_first` drops a leading conditioning frame (a legacy fixture layout).
void unpatchify(const float *rows96, float *z, int lat_frames = kLatFrames,
                int skip_first = 1, int latent_h = kLatH, int latent_w = kLatW);

// Device copy of a host image, split into chunks: a single zeMemAllocDevice of
// the 4.84 GB f16 image fails on A750 (the per-allocation limit is ~3.5 GiB).
struct DevImage {
    std::vector<Buf> bufs;
    size_t chunk = 128ull << 20;   // == the layout's block size, so nothing straddles
    void upload(Ze &ze, Card &c, const void *src, size_t total);
    void *ptr(size_t off) const {
        return reinterpret_cast<char *>(bufs[off / chunk].p) + (off % chunk);
    }
    uint16_t *w16(size_t off) const { return reinterpret_cast<uint16_t *>(ptr(off)); }
    float *f32(size_t off) const { return reinterpret_cast<float *>(ptr(off)); }
};

struct Runner {
    static constexpr int kFrames = kClipLatents, kTH = kTileLat, kTW = kTileLat;
    static constexpr int kTokens = kFrames * kTH * kTW;   // 1792
    static constexpr int kSuffix = 5;
    static constexpr int kD = 2048, kHeads = 32, kDH = 64, kRope = 48, kFF = 16384, kFFDown = 8192;

    Ze *ze = nullptr;
    Card *card = nullptr;
    Gemm *gemm = nullptr;
    VaeWeights own;              // only filled by the `vae_dir` convenience ctor
    const VaeWeights *vw = nullptr;
    DevImage wimg;
    Buf wf32, bff1b;
    Module mod;
    Kernel k_norm, k_qk, k_cast, k_attn, k_silu, k_res, k_ln;
    Kernel k_qk_pad, k_v_pad, k_blend, k_res_rms, k_res_ln;
    Kernel k_norm_seq, k_res_rms_seq;   // diagnostic (VAE_NORM_SEQ)
    Kernel k_norm_v, k_res_rms_v;       // default: 16 B coalesced store (VAE_NORM_VEC=0 reverts)
    Kernel k_copy16;                    // diagnostic (VAE_JIT_CONFIRM)
    int nclips = kClipsPerPass;   // clips per pass (1 for the odd tail clip)
    // the w2 GEMM's output (ff2) is a *pending* residual: the next block's or
    // norm_out's fused kernel applies it (RESEARCH §17.12)
    bool res_pending = false;
    int res_b = 0;
    // debug (test/vae_det_test.cpp): stop block() after stage `dbg_stop` (0-based,
    // -1 = run the whole block) so a nondeterminism can be bisected to one stage
    int dbg_stop = -1;
    // debug: skip stages by bit (0 norm1, 1 qkv, 3 pad+attn, 4 o, 5 res1,
    // 6 w1, 7 silu, 8 w2)
    int dbg_skip = 0;
    int rows = kMaxRows;          // nclips * kClipRows

    Buf h, norm, q, k, v, qh, kh, vh, attn, o, ff1, sw, ff2, proj, cosb, sinb, hcos, hsin, ha, qkv;
    Buf ncopy;   // diagnostic (VAE_JIT_CONFIRM): compute-kernel copy target
    Buf tile, ov[2];    // 192 x 256 x 256 x 3 f32, two 5-frame overlap buffers
    int ov_cur = 0;
    ProdAttn prod;
    bool use_prod = false;   // attention on the denoiser kernel (else the naive f16 one)

    float *wf(size_t off) { return static_cast<float *>(wf32.p) + off / 4; }
    // Build the f16/f32 images, then init (M1/M3 style one-shot tests).
    bool init(Ze &z, Card &c, Gemm &g, const std::string &vae_dir, const char *bins, int nthreads,
              std::string &err);
    // Use images built once by the caller (the M4 driver uploads the same host
    // images to every card instead of rebuilding 4.84 GB per runner).
    bool init(Ze &z, Card &c, Gemm &g, const VaeWeights &weights, const char *bins, std::string &err);
    // `z` = the whole denormalised latent video [24][lat_frames][latent_h][latent_w]
    // (see unpatchify); the tile is latent rows th0..th0+15, cols tw0..tw0+15,
    // clips clip0..clip0+n-1.  Tile geometry is always 16x16 latent cells.
    void set_z(const float *z, int th0, int tw0, int clip0, int nclips_,
               int lat_frames = kLatFrames, int latent_h = kLatH, int latent_w = kLatW);
    // Create the GEMM primitives for both pass shapes (oneDNN JITs them lazily).
    void warmup();
    void block(int b);
    void norm_out_proj();
    void read_proj(std::vector<float> &out);   // rows x 3072 f32
    // Drop one clip's 28 frames into the *pass-local* frame buffer (temporal
    // cross-fade).  `local` is the clip's index inside the pass (0 or 1), `proj0` its
    // row offset inside `proj`; the 5-frame raw overlap goes to `ov[ov_cur^1]`.
    void tile_blend(int local, bool first, int proj0);
    // A pass produces kClipsPerPass * 17 new frames plus (on the last pass) the 5
    // final overlap frames.  M4-D runs passes on whichever card is free, so the tile
    // is assembled on the host and the overlap travels through `ov` (RESEARCH §17.11).
    void overlap_upload(const float *src);   // H2D the previous pass's 5 frames
    void overlap_read(float *dst);           // D2H the 5 frames the next pass needs
    void pass_read(float *dst, int nframes);  // D2H the pass's new frames
};

}  // namespace vae
