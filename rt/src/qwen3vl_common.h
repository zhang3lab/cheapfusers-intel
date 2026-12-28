// qwen3vl_common.h -- shared Qwen3-VL checkpoint / geometry helpers.
//
// The native towers (TODO_20 P0-1/P0-2) stream one language layer at a time;
// their GEMM weights are cinfba scheme-B escape streams, while embeddings,
// biases, norms and the vision position table are BF16 checkpoint tensors.
// This file owns the safetensors index lookup, the cinfba encoders, the
// vision/text geometry (t-plane tasks, learned position interpolation, both
// rotaries) and the token->embedding gather.
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "real_io.h"

namespace qwen3vl {

class QwenPkg;

// ---- Qwen3-VL-32B (MiniMax H3) constants --------------------------------
constexpr int kTextLayers = 50;
constexpr int kTextHidden = 5120;
constexpr int kTextHeads = 64;
constexpr int kTextKvHeads = 8;
constexpr int kTextHeadDim = 128;
constexpr int kTextIntermediate = 25600;
constexpr int kTextVocab = 151936;
constexpr float kRmsEps = 1e-6f;

constexpr int kVisionLayers = 27;
constexpr int kVisionHidden = 1152;
constexpr int kVisionHeads = 16;
constexpr int kVisionHeadDim = 72;
constexpr int kVisionIntermediate = 4304;
constexpr int kVisionOut = 5120;
constexpr int kVisionPatch = 16;
constexpr int kVisionTemporalPatch = 2;
constexpr int kVisionMerge = 2;
constexpr int kVisionPosTable = 2304;   // 48 x 48 learned table
constexpr int kVisionPosSide = 48;
constexpr int kVisionDeepstack[3] = {8, 16, 24};   // extraction layers
constexpr int kVisionDeepstackCount = 3;
constexpr int kVisionPatchIn = 3 * kVisionTemporalPatch * kVisionPatch * kVisionPatch; // 1536
constexpr int kVisionQkvCols = 3 * kVisionHeads * 128;  // expanded D72->D128: 6144
constexpr int kVisionQkvOrig = 3 * kVisionHeads * kVisionHeadDim;  // native D72 q/k/v: 3456

// Round-to-nearest-even f32 -> BF16 / back (matches torch.to(bfloat16)).
uint16_t bf16_rne(float f);
float bf16_round_f32(float f);

// ---- checkpoint access ---------------------------------------------------
struct Ckpt {
    std::string dir;
    StIndex index;
    std::map<std::string, std::unique_ptr<SafeTensors>> shards;

    bool open(const std::string &repo, std::string &err);
    const StTensor *find(const std::string &name);
};

// Copy one BF16 tensor into a host vector (all Qwen3-VL weights are BF16).
bool get_bf16(Ckpt &ck, const std::string &name, std::vector<uint16_t> &out, std::string &err);
// Copy into a destination at an element offset (used to concatenate q/k/v etc.).
bool get_bf16_into(Ckpt &ck, const std::string &name, uint16_t *dst, size_t dst_elems,
                   size_t off, std::string &err);

// ---- cinfba scheme-B weight encoding ------------------------------------
// The GEMMs use oneDNN's cinfba 12-bit scheme-B stream (1.5 B/value).  Within
// the exponent window the packing is lossless BF16; values outside [2H,2H+15]
// are clamped to the nearest representable exponent (the same rule as the
// DiT's real-weight encoder in real.cpp).
struct QwenCinfbaStats {
    uint64_t values = 0;
    uint64_t clamped_low = 0;
    uint64_t clamped_high = 0;
    uint64_t escaped_records = 0;
};

// Scan BF16 exponents (E>>1, ignoring E==0).  Returns false if the tensor is
// all zero; then mn=mx=0.
bool qwen_cinfba_scan(const uint16_t *w, size_t n, int &mn, int &mx);
int qwen_cinfba_choose_h(int mn, int mx);
// Encode rows [n_off, n_off+n_rows) of a [n_rows][K] BF16 matrix into the
// stream of an [n_total][K] matrix.  n_off, n_rows, n_total and K must be
// multiples of 16.
bool qwen_cinfba_encode(uint8_t *stream, const uint16_t *w, int n_off, int n_rows,
        int n_total, int K, int H, int nthreads, QwenCinfbaStats &st, std::string &err);

// Escape-mode encoder.  Out-of-window values are not clamped: the record is
// written as the 0xFFFFFFFF sentinel with a global sidecar index in lo_x, and
// its 16 original BF16 bytes are appended to `escval` (16 B per escaped
// record).  The blob the kernel sees is [stream][escval], with the sidecar at
// stream_bytes = 1.5*K*N.  `esc_count` is the number of records already in
// `escval`; the function appends and advances it.  Several row ranges (e.g.
// q/k/v) can share one escval by passing the same esc_count.
bool qwen_cinfba_encode_escape(uint8_t *stream, std::vector<uint8_t> &escval,
        uint32_t &esc_count, const uint16_t *w, int n_off, int n_rows,
        int n_total, int K, int H, int nthreads, QwenCinfbaStats &st,
        std::string &err);
// Identity guard for a weight package: FNV-1a over the checkpoint index map,
// shard sizes and config.json.  It is an identity guard, not a content hash.
uint64_t qwen_model_signature(Ckpt &ck);

// ---- vision geometry -----------------------------------------------------
struct VisionTask {
    int ref = 0;            // reference index (grid_thw row)
    int t = 0;              // temporal patch plane index
    int h = 0, w = 0;       // patch grid for this reference
    size_t pixel_row = 0;   // first row in the packed pixel_values input
    size_t token_row = 0;   // first output row (pooler + deepstack)
};

// Flatten every reference into one task per temporal patch plane (tDP unit).
std::vector<VisionTask> vision_tasks(const std::vector<std::array<int, 3>> &grids,
                                     size_t &total_tokens);

// Learned position embedding for one h*w patch plane (merge-block order), as
// the HF bilinear interpolation with align_corners=True.
std::vector<uint16_t> vision_pos_embed(const uint16_t *table, int h, int w);
// 2D axial RoPE (HF recomposed 72-dim layout) for one h*w plane.
void vision_rope(int h, int w, std::vector<float> &cos, std::vector<float> &sin);

// ---- text geometry -------------------------------------------------------
// 3-axis mRoPE, positions [3][S] (row-major), BF16-rounded cos/sin widened to
// f32, padded to `pad_rows` (padding rows get cos=1,sin=0).
void text_rope(const int64_t *positions, int S, int pad_rows,
               std::vector<float> &cos, std::vector<float> &sin);

// S_pad for text A / GQA (multiple of P*64).
int text_pad_rows(int n_tokens, int P);

// Build [S_pad][5120] BF16 input embeddings: compressed token rows from the
// cinfba package (or visual features at visual_pos) and zero padding.  `vision`
// is the pooler stream, or null.
bool build_text_embeds(const QwenPkg &pkg, const int32_t *token_ids, int n_tokens,
                       const int32_t *visual_pos, const uint16_t *vision_pooler,
                       int pad_rows, std::vector<uint16_t> &out, std::string &err);

} // namespace qwen3vl
