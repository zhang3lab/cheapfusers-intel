// rt.h -- cheapfusers async-Ulysses runtime (v1: host staging, no overlap).
//
// The design is DESIGN_ulysses_timing_v4_async.md.  This first version:
//   * all weights live in host DRAM in the cinfba 12-bit scheme-B stream;
//   * each card keeps a static cache of that stream in VRAM and fetches the
//     missing prefix of every tensor once per layer (host staging);
//   * the Ulysses QKV/O all-to-all goes through host pinned memory: the sender
//     packs the destination's Q/K/V plane slices on its own GPU, D2H's them,
//     the receiver H2D's them straight into its attention planes;
//   * a card never computes and copies at the same time (one immediate command
//     list, synchronised at every op boundary); cards run independently and
//     only meet at the two A2A rendezvous points.
//
// Everything is Level Zero: memory is zeMemAllocDevice / zeMemAllocHost and the
// kernels are native zebin loaded with zeModuleCreate.  The GEMM is the latest
// oneDNN cinfba-escape kernel; oneDNN runs on a Level Zero engine built on our
// own context/device/command list and uses our USM pointers directly.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <chrono>
#include <algorithm>

// ---------------------------------------------------------------------------
// Model / run configuration
// ---------------------------------------------------------------------------
struct Config {
    int P = 3;                  // cards
    int S = 32768;              // global packed-sequence length
    int d = 5376;               // hidden
    int heads = 56;
    int dh = 128;               // head dim
    int ffn = 14336;
    int resident = 50;          // distinct weight layers resident in host DRAM
    double cache_gib = -1.0;    // per-card cinfba cache; <0 = auto from VRAM
    double vram_gib = 8.0;      // per-card VRAM budget
    int chunk = 2048;           // token chunk for the activation-heavy GEMMs
    double weight_scale = 1.0;  // weight-package ABI scale (real weights are 1.0)
    std::string kernels = "build/kernels";   // directory with our zebin
    std::string attn_bins = "";              // attention zebin directory
    // 4 = the checkpointed first/middle/middle/last split (faster, and
    // deterministic since the inter-segment barrier in attn.cpp); 1 = one
    // 1024-tile dispatch (`whole`).
    int attn_segments = 4;
    int qkv_cinfba = 1;      // QKV-only cinfba-12 A2A, on by default (per-layer/tensor H)

    // real path is the default; this records an explicit --real for the
    // encode-phase -> DiT handoff.
    int real_explicit = 0;
    int S_real = 0;            // real packed rows (overridden from the case/pack)
    // Input-pack initial-noise policy: auto = task default (t2va/fl2va -> sglang,
    // ref2va -> diffusers), or force diffusers / sglang canonical for all packs.
    std::string noise_policy = "auto";
    std::string real_model = "/mnt/dache/models/MiniMax-H3/transformer";
    std::string real_case = "/mnt/dache/cheapfusers/fixtures/h3/case-I2VA";
    std::string real_steps_dir;     // empty = <real_case>/denoise_steps_57_b50_cuda_ladder
    std::string real_out;           // empty = <real_case>/rt_real
    int step0 = 0;                  // first denoise step to run
    int nsteps = 1;                 // number of denoise steps
    int step0_explicit = 0, nsteps_explicit = 0;   // CLI value was supplied
    int real_rollout = 0;           // --rollout: feed x_out_k back as x_in_{k+1}
    int blocks = 0;                 // blocks to run (0 = all 50)
    int dump_tables = 0;            // dump per-step host tables (debug)
    int adaln_n = 96768;            // 6 * d * 3: AdaLN projection N (real mode)
    int temb_dim = 2688;            // AdaLN projection K (real mode)
    // Optional precomputed packages.  If non-empty, the corresponding costly
    // pass (exponent scan + cinfba weight reservoir for the weights; the AdaLN
    // projection/precompute for the tables) is skipped and the package is read
    // directly.  Empty = compute on the fly.  The dump options write packages.
    std::string weight_pkg, adaln_pkg;
    std::string dump_weight_pkg, dump_adaln_pkg;
    // "auto" (model_index/h3_variant.json) or an explicit fl2va/ref2va.  The
    // resolved variant is recorded in v2 package headers and manifests.
    std::string model_variant = "auto";
    // --pkg-info: print a weight/AdaLN package's header/manifest summary and exit
    std::string pkg_info;

    // ---- TODO_20 P0-4: native input-encode phase ----
    int encode_phase = 0;           // --encode-phase: run native Qwen3-VL + VAE encoders first
    int qwen_layers = 50;           // Qwen3-VL text layers to run
    std::string qwen_ref = "/mnt/dache/cheapfusers/rt/test/ref/qwen3vl_ref2va";
    std::string qwen_pkg = "/mnt/dache/cheapfusers/out/qwen3vl_w.cinfba";
    std::string text_encoder_model = "/mnt/dache/models/MiniMax-H3/text_encoder";
    std::string qwen_gqa_bins = "/mnt/dache/cheapattention-intel-xe_hpg/release/xe_hpg/out_gqa";
    std::string encode_out = "/mnt/dache/cheapfusers/out/phase_encode";
    std::string encode_video_pixels = "/mnt/dache/cheapfusers/rt/test/ref/vae_encoder/video90_pixels_norm.npy";
    std::string encode_image_pixels = "/mnt/dache/cheapfusers/rt/test/ref/vae_encoder/keyframe_pixels_norm.npy";
    std::string encode_audio_wave = "/mnt/dache/cheapfusers/rt/test/ref/audio_encoder/example1_audio.npy";
    // P1: media pack written by tools/h3_preprocess.py (FFmpeg outside rt).
    // When non-empty the encode phase uses its raw frames/audio instead of the
    // fixed P0 tensors above.
    std::string media_pack;
    // Tokenizer directory for the native presentation.  Empty = the
    // `tokenizer` sibling of --text-encoder.
    std::string tokenizer;
    int encode_skip_qwen = 0, encode_skip_video = 0, encode_skip_audio = 0;

    // ---- M5: decode the last denoise step with the VAEs ----
    int vae_decode = 0;             // --vae-decode: after the loop, decode x_out_<last_k>
    std::string vae_model = "/mnt/dache/models/MiniMax-H3/vae";
    std::string vae_image;          // optional precomputed VAE weight image
    std::string audio_vae_model = "/mnt/dache/models/MiniMax-H3/audio_vae";
    std::string vae_ref;            // optional dir with pixels_fp32*.npy (M4 reference)
    std::string audio_ref;          // optional dir with audio.npy (M4-C reference)

    // ---- community H3 LoRA -------------------------------------------------
    std::string lora_path;          // one adapter; path[:strength]
    float lora_strength = 1.0f;
    int lora_qkv_layout = 0;        // 0 auto, 1 contiguous, 2 per-head
    int lora_compute = 0;           // 0 auto, 1 bf16, 2 f32
    int lora_delta = 0;             // 0 f32, 1 bf16
    int lora_strict = 0;
    int lora_allow_partial = 1;
    int lora_inspect = 0;
};

// cinfba scheme-B exponent base: real bf16 weights live in [2^-15, 2) (H=56)
// and the rare values outside are snapped to the nearest representable magnitude
// by the encoder.
static constexpr int kCinfbaH = 56;

struct Shapes {
    int P = 0, S = 0, d = 0, H = 0, dh = 0, di = 0, F = 0;
    int tpc[16] = {0};      // tokens on card c (multiple of 64)
    int t0[16] = {0};       // first global token of card c
    int heads_c[16] = {0};  // heads owned by card c
    int head_of[16][64] = {{0}};  // global head for (card, local head index)

    int qkv_n = 0;          // 3*di
    int ff_n = 0;           // 2*F
    int qkv_n_stride = 0;
    int adaln_n = 0;        // real mode: 6*d*3 (the AdaLN projection's N)
    int temb_dim = 0;       // real mode: 2688 (its K)

    // per-layer packed weight stream bytes (cinfba scheme B: 1.5 B/value)
    size_t w_qkv = 0, w_out = 0, w_ff = 0, w_down = 0, w_adaln = 0, w_layer = 0;
    size_t w_total = 0;     // resident layers * w_layer

    // attention planes
    size_t q_plane = 0;     // per head
    size_t kv_plane = 0;    // per head (K and V each)
    size_t o_plane = 0;     // per head
    size_t attn_state = 0;
    size_t attn_ml = 0;
    size_t attn_den = 0;     // fp32[blocks*64], one raw denominator per token

    // A2A
    size_t a_q_send = 0;    // per card, packed slices for all destinations
    size_t a_q_recv = 0;    // per card, H2D into its planes (same bytes as a_q_send)
    size_t a_o_send = 0;
    size_t o_recv = 0;      // [H][tpc][dh] bf16
    size_t qkv_bf16 = 0;    // [tpc][3*di] bf16
    size_t x_bf16 = 0;      // [tpc][d] bf16
    size_t y_bf16 = 0;
    size_t o_tok = 0;       // [tpc][di] bf16 (token-major out-GEMM input)

    // GEMM scratch (chunked)
    size_t qkv_c = 0;       // [chunk][qkv_n] f32
    size_t ff_c = 0;        // [chunk][ff_n] f32
    size_t down_c = 0;      // [chunk][d] f32
    size_t out_c = 0;       // [tpc][d] f32
    size_t silu = 0;        // [chunk][F] bf16
    size_t w_scratch = 0;   // full layer stream assembled in VRAM

    int max_tpc = 0;
    int max_heads = 0;
    int max_tiles = 0;      // S/32
    int max_blocks = 0;     // S/64
    int attn_slots = 1;     // checkpoint slots (split scheme ping-pongs 2 heads)
};

// Token split: each card gets a multiple of 64 tokens so that the Q panel and
// K/V tile slices are whole.
Shapes make_shapes(const Config &cfg);

// ---------------------------------------------------------------------------
// Small utilities
// ---------------------------------------------------------------------------
double now_sec();
double now_ms();
std::string fmt(const char *f, ...);
void logf(const char *fmt, ...);
void die(const char *fmt, ...);

static inline uint32_t f32_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float bits_f32(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint16_t f32_to_bf16(float f) { return uint16_t(f32_bits(f) >> 16); }
static inline float bf16_to_f32(uint16_t u) { return bits_f32(uint32_t(u) << 16); }

// GEMM output dtype: bf16 by default (the kernel rounds f32 accumulators to
// bf16 on store, which is one rounding more accurate than f32 + a truncating
// cast, and removes the cast kernel entirely).  RT_GEMM_DST=f32 restores the
// old exact path for A/B against pre-2026-12-08 artifacts.
bool gemm_dst_bf16();

// deterministic xorshift for reproducible self-tests
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1) {}
    uint64_t next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
    }
    float uni() { return float((next() >> 40) & 0xFFFFFF) / float(1 << 24); }
};
