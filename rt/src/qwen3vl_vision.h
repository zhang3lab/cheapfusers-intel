// qwen3vl_vision.h -- native Qwen3-VL vision tower (TODO_20 P0-2).
//
// The tower is complete on every card (cinfba-escape GEMM weights, BF16 activations), and the only parallelism
// is temporal-patch-plane DP: every reference's `grid_thw` t-dimension is a
// list of independent h*w attention segments, so one task per t plane is
// lossless.  A card runs its assigned tasks sequentially; the final pooler and
// three deepstack streams are written into one host buffer at t-order offsets
// (the tDP gather).
#pragma once

#include <array>
#include <string>
#include <vector>

#include "l0.h"
#include "qwen3vl_common.h"

namespace qwen3vl {

class QwenPkg;

struct VisionHostWeights {
    struct Block {
        std::vector<uint16_t> n1w, n1b, n2w, n2b;
        // GEMM weights are cinfba streams owned by the QwenPkg (see qwen3vl_pkg.h).
        const uint8_t *qkv_w = nullptr, *proj_w = nullptr, *fc1_w = nullptr, *fc2_w = nullptr;
        std::vector<uint16_t> qkv_b, proj_b, fc1_b, fc2_b;
    };
    struct Merger {
        std::vector<uint16_t> nw, nb, fc1_b, fc2_b;
        const uint8_t *fc1_w = nullptr, *fc2_w = nullptr;
    };
    const uint8_t *patch_w = nullptr;        // [1152][1536] cinfba stream
    std::vector<uint16_t> patch_b;           // [1152]
    std::vector<uint16_t> pos_embed;         // [2304][1152]
    std::vector<Block> blocks;               // 27
    Merger merger;                           // pooler (pre-shuffle norm)
    std::array<Merger, kVisionDeepstackCount> deep;  // post-shuffle norm
    // cinfba exponent bases shared by all layers of the role.
    int h_patch = 0, h_qkv = 0, h_proj = 0, h_fc1 = 0, h_fc2 = 0, h_merger = 0;
    const QwenPkg *pkg = nullptr;            // owns every stream pointer above
};

bool load_vision_weights(Ckpt &ck, const QwenPkg &pkg, VisionHostWeights &w, std::string &err);

struct VisionOutput {
    int n_tokens = 0;
    // 0 = pooler, 1..3 = deepstack (vision layers 8/16/24).
    std::array<std::vector<uint16_t>, 4> streams;
};

// Run the tower on `P` cards (1..8). `pixels` is the packed BF16 input
// [sum(t*h*w)][1536], `grids` one [t,h,w] per reference.  `z` must have at
// least P cards.  `attn_bins` is the H3 attention zebin directory; `kernels`
// holds qwen_dg2.bin, vae_dg2.bin and pack_dg2.bin.
bool vision_run(Ze &z, int P, const VisionHostWeights &w,
                const std::vector<uint16_t> &pixels,
                const std::vector<std::array<int, 3>> &grids,
                const std::string &attn_bins, const std::string &kernels,
                VisionOutput &out, std::string &err);

} // namespace qwen3vl
