// gqa_attn.h -- Qwen3-VL text GQA attention operator (SPEC_gqa_attention.md v1).
//
// The device kernel is gqa_whole_def.bin from cheapattention-intel-xe_hpg
// (release/xe_hpg/gen_prod.cpp --gqa). It is the production H3 device code with
// 8 query tokens x 8 Q-head slots per workgroup (row = head_slot*8 + token).
// One dispatch covers one local KV group; the 9-argument H3 ABI is kept, with
// `iters` ignored and `phasecode` carrying valid_len.
//
// This runtime wrapper consumes the SPEC's head-major tensors on the device:
//   q/o : [Qc][S_pad][128] bf16, k/v : [S_pad][128] bf16
// and packs/unpacks with kernels/gqa_pack.cl (AOT gqa_pack_dg2.bin).
#pragma once

#include <string>

#include "l0.h"
#include "rt.h"

struct GqaCardMap {
    int P = 0, card = 0;
    int q_start = 0, Qc = 0;
    int Gc = 0;
    int kv_global[8] = {};
    int q_kv_local[64] = {};
    int group_nq[8] = {};
    int group_q_local[8][8] = {};
};

struct GqaGroupDesc {
    int n_q = 0;                // 1..8 Q heads sharing this local KV group
    int S_pad = 0, valid_len = 0;
    float scale = 0.0883883476f;  // 1/sqrt(128)
    const int* q_local = nullptr;
    const void* q = nullptr;    // [Qc][S_pad][128] bf16 (device)
    const void* k = nullptr;    // [S_pad][128] bf16 (this group's KV head)
    const void* v = nullptr;
    void* o = nullptr;          // [Qc][S_pad][128] bf16 (device)
};

bool gqa_build_card_map(int P, int card, GqaCardMap& map);
bool gqa_validate_card_map(const GqaCardMap& map, std::string* err = nullptr);
bool gqa_validate_card_maps(const GqaCardMap* maps, int count, std::string* err = nullptr);
bool gqa_validate_group(const GqaGroupDesc& d, const GqaCardMap* map = nullptr,
                        int Qc = -1, std::string* err = nullptr);

class GqaAttn {
public:
    // Load the GQA zebin and the AOT pack kernels for one card. The operator
    // keeps reusable scratch planes; call destroy() before Ze::shutdown().
    void load(Ze& z, Card& c, const std::string& bins, const std::string& pack_bin);
    void destroy();
    bool loaded() const { return loaded_; }

    // One local KV group. q/k/v/o are USM device pointers. The call is
    // synchronous: it drains the card's batch list, packs, dispatches the GQA
    // kernel, unpacks O and waits. `map` and Qc enable the full fail-fast checks.
    void run(Card& c, const GqaGroupDesc& d, int Qc = -1, const GqaCardMap* map = nullptr);

private:
    Module mod_gqa_, mod_pack_;
    Kernel k_gqa_, k_pack_q_, k_pack_k_, k_pack_v_, k_unpack_o_;
    Buf q_plane_, k_plane_, v_plane_, o_plane_, q_local_, dummy_;
    Ze* z_ = nullptr;
    ze_device_handle_t dev_ = nullptr;
    bool loaded_ = false;
};
