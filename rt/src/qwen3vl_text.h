// qwen3vl_text.h -- native Qwen3-VL language tower (TODO_20 P0-1).
//
// v1 parallel scheme is text A (Ulysses): GEMM weights (cinfba-escape) and
// embeddings are replicated,
// the token sequence is split across P cards, QKV/O go through host-staged A2A
// and attention runs on the full sequence for the card's local Q heads/KV
// groups.  There is no text all-reduce; each layer's output is assembled once
// at the end (and deepstack injection happens on the local token slice).
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "l0.h"
#include "qwen3vl_common.h"

namespace qwen3vl {

class QwenPkg;

struct TextRunInput {
    int n_tokens = 0;                // S (real rows)
    int P = 1;                       // cards
    int layers = kTextLayers;
    const uint16_t *embeds = nullptr;            // [S_pad][5120] host BF16
    const int32_t *visual_pos = nullptr;         // [S_pad], -1 for text/padding
    const int64_t *positions = nullptr;          // [3][S] host
    const std::array<std::vector<uint16_t>, 3> *deepstack = nullptr; // [n_vis][5120]
    bool has_vision = false;
    bool output_f32 = false;         // also fill TextRunOutput::hidden_f32
    const QwenPkg *pkg = nullptr;    // cinfba GEMM weight package (required)
    std::string gqa_bins = "/mnt/dache/cheapattention-intel-xe_hpg/release/xe_hpg/out_gqa";
    std::string kernels = "build/kernels";
};

struct TextRunOutput {
    int pad_rows = 0;
    std::vector<uint16_t> hidden;    // [pad_rows][5120] BF16 (rows >= S are padding)
    std::vector<float> hidden_f32;   // [n_tokens][5120] when input.output_f32
};

bool text_run(Ze &z, const std::string &ckpt_dir, const TextRunInput &in,
              TextRunOutput &out, std::string &err);

} // namespace qwen3vl
