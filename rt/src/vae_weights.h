// vae_weights.h -- f16 weight image for the MiniMax-H3 video VAE decoder.
//
// Two host images, built once from the released safetensors and then uploaded to
// every card (the decoder fits in 8 GiB, so nothing is streamed):
//
//   f16 image  4,844,421,120 B  (4620 MiB)
//     offset 0 .. 36*128 MiB         36 blocks, block i at i*128 MiB:
//         +0      w_q   [K=2048, N=2048]  8 MiB
//         +8 MiB  w_k   [2048, 2048]      8 MiB
//         +16     w_v   [2048, 2048]      8 MiB
//         +24     w_o   [2048, 2048]      8 MiB
//         +32     w1    [2048, 16384]    64 MiB   (ff.net.0.proj)
//         +96     w2    [8192, 2048]     32 MiB   (ff.net.2)
//     36*128 MiB .. +12 MiB          w_proj_out [2048, 3072]  12 MiB
//
//   f32 image  5,279,744 B  (36 x 136 KiB block part + 260 KiB global part)
//     per block (i*136 KiB): b_q, b_k, b_v, b_o (8 KiB each), b_ff1 (64 KiB),
//         b_ff2 (8 KiB), norm1.w, norm2.w, scale1, scale2 (8 KiB each)
//     global (36*136 KiB): b_proj_out (12 KiB), b_proj_in (8 KiB),
//         norm_out.w/b (8 KiB each), register_tokens [4,2048] (32 KiB),
//         proj_in_eff [24,2048] f32 (192 KiB)  -- post_quant_conv folded in
//
// All matrices are row-major [K,N] (`ab`) for `Gemm::run_plain`.  See
// rt/RESEARCH_vae_decode.md §9.6-§10.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "raw_vec.h"

namespace vae {

constexpr int kBlocks = 36;
constexpr int kD = 2048;       // model width / K of the block GEMMs
constexpr int kFF = 16384;     // fused SwiGLU gate+up width (N of w1)
constexpr int kFFDown = 8192;  // w2 K
constexpr int kOutPatch = 3072;
constexpr int kLatent = 24;

constexpr size_t kBlockBytes = 128ull << 20;
constexpr size_t kProjOutBytes = size_t(kOutPatch) * kD * 2;
constexpr size_t kF16Bytes = kBlocks * kBlockBytes + kProjOutBytes;   // 4,844,421,120
constexpr size_t kF32BlockBytes = 136ull << 10;
constexpr size_t kF32GlobalBytes = 260ull << 10;
constexpr size_t kF32Bytes = kBlocks * kF32BlockBytes + kF32GlobalBytes;  // 5,279,744

// --- f16 image offsets (bytes) ---------------------------------------------
inline size_t off_q(int i) { return size_t(i) * kBlockBytes; }
inline size_t off_k(int i) { return size_t(i) * kBlockBytes + (8ull << 20); }
inline size_t off_v(int i) { return size_t(i) * kBlockBytes + (16ull << 20); }
inline size_t off_o(int i) { return size_t(i) * kBlockBytes + (24ull << 20); }
inline size_t off_w1(int i) { return size_t(i) * kBlockBytes + (32ull << 20); }
inline size_t off_w2(int i) { return size_t(i) * kBlockBytes + (96ull << 20); }
inline size_t off_proj_out() { return size_t(kBlocks) * kBlockBytes; }

// --- f32 image offsets (bytes) ---------------------------------------------
inline size_t soff_bq(int i) { return size_t(i) * kF32BlockBytes + 0; }
inline size_t soff_bk(int i) { return size_t(i) * kF32BlockBytes + 8 * 1024; }
inline size_t soff_bv(int i) { return size_t(i) * kF32BlockBytes + 16 * 1024; }
inline size_t soff_bo(int i) { return size_t(i) * kF32BlockBytes + 24 * 1024; }
inline size_t soff_bff1(int i) { return size_t(i) * kF32BlockBytes + 32 * 1024; }
inline size_t soff_bff2(int i) { return size_t(i) * kF32BlockBytes + 96 * 1024; }
inline size_t soff_norm1(int i) { return size_t(i) * kF32BlockBytes + 104 * 1024; }
inline size_t soff_norm2(int i) { return size_t(i) * kF32BlockBytes + 112 * 1024; }
inline size_t soff_scale1(int i) { return size_t(i) * kF32BlockBytes + 120 * 1024; }
inline size_t soff_scale2(int i) { return size_t(i) * kF32BlockBytes + 128 * 1024; }
inline size_t soff_bproj_out() { return size_t(kBlocks) * kF32BlockBytes + 0; }
inline size_t soff_bproj_in() { return size_t(kBlocks) * kF32BlockBytes + 12 * 1024; }
inline size_t soff_norm_out_w() { return size_t(kBlocks) * kF32BlockBytes + 20 * 1024; }
inline size_t soff_norm_out_b() { return size_t(kBlocks) * kF32BlockBytes + 28 * 1024; }
inline size_t soff_register() { return size_t(kBlocks) * kF32BlockBytes + 36 * 1024; }
inline size_t soff_proj_in_eff() { return size_t(kBlocks) * kF32BlockBytes + 68 * 1024; }

struct VaeWeights {
    // Uninitialised: a full build writes every byte, and the image loader fills
    // it from the file.  A partial build is test-only and only reads the blocks
    // it built.
    UninitVec<uint16_t> w;     // f16 image, kF16Bytes
    std::vector<float> s;      // f32 image, kF32Bytes
    // f16 copy of the w1 bias (the f16-dst GEMM's bias post-op needs dst dtype);
    // [blocks][kFF] halves.
    std::vector<uint16_t> b_ff1_f16;
    int blocks = 0;            // how many blocks were built (36 = full)
    bool folded_pqc = true;
    size_t soff_bff1_f16(int i) const { return size_t(i) * kFF * 2; }

    void alloc(int nblocks);
    // Pointers into the images.
    uint16_t *w16(size_t off) { return w.data() + off / 2; }
    const uint16_t *w16(size_t off) const { return w.data() + off / 2; }
    float *f32(size_t off) { return s.data() + off / 4; }
    const float *f32(size_t off) const { return s.data() + off / 4; }
};

// Build from `<vae_dir>/diffusion_pytorch_model-*.safetensors` (+ the index).
// `max_blocks` < 36 builds only the first blocks (M1 tests; proj_out and the
// whole f32 image are always built).  `nthreads` is the transpose fan-out.
//
// `image_path`: optional precomputed image.  For a full 36-block build, an
// existing image is loaded instead of reading/transposing the checkpoint; if it
// does not exist (or fails validation), the checkpoint build runs and the image
// is written at the end.
bool build(const std::string &vae_dir, VaeWeights &vw, int max_blocks, int nthreads,
           std::string &err, const std::string &image_path = "");

// Precomputed-image helpers (used by `build` and the image tests).
bool load_image(const std::string &path, VaeWeights &vw, std::string &err);
bool save_image(const std::string &path, const VaeWeights &vw, std::string &err);

// f32 -> f16 round-to-nearest-even (one value).
uint16_t f32_to_f16_rne(float f);

// A/B knob used by the loader tests: `ba` (raw checkpoint layout) instead of `ab`.
enum class WeightLayout { AB = 0, BA = 1 };

}  // namespace vae
