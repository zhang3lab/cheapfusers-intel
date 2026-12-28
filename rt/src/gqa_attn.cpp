// gqa_attn.cpp -- runtime GQA operator (Level Zero, SPEC_gqa_attention.md v1).
#include "gqa_attn.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr float kScale = 0.08838834764831845f; // 1/sqrt(128)

int q_count_for_card(int P, int card) {
    int base = 64 / P, rem = 64 % P;
    return base + (card < rem ? 1 : 0);
}

int q_start_for_card(int P, int card) {
    int start = 0;
    for (int c = 0; c < card; c++) start += q_count_for_card(P, c);
    return start;
}

bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

} // namespace

bool gqa_build_card_map(int P, int card, GqaCardMap& m) {
    if (P < 1 || P > 8 || card < 0 || card >= P) return false;
    m = GqaCardMap{};
    m.P = P;
    m.card = card;
    m.q_start = q_start_for_card(P, card);
    m.Qc = q_count_for_card(P, card);
    const int g0 = m.q_start / 8;
    const int g1 = (m.q_start + m.Qc - 1) / 8;
    m.Gc = g1 - g0 + 1;
    for (int lg = 0; lg < m.Gc; lg++) {
        m.kv_global[lg] = g0 + lg;
        m.group_nq[lg] = 0;
    }
    std::fill(std::begin(m.q_kv_local), std::end(m.q_kv_local), -1);
    for (int g = 0; g < 8; g++)
        for (int j = 0; j < 8; j++) m.group_q_local[g][j] = -1;
    for (int lq = 0; lq < m.Qc; lq++) {
        const int global_q = m.q_start + lq;
        const int lg = global_q / 8 - g0;
        if (lg < 0 || lg >= m.Gc || m.group_nq[lg] >= 8) return false;
        m.q_kv_local[lq] = lg;
        m.group_q_local[lg][m.group_nq[lg]++] = lq;
    }
    return true;
}

bool gqa_validate_card_map(const GqaCardMap& m, std::string* err) {
    if (m.P < 1 || m.P > 8) return fail(err, "P must be in 1..8");
    if (m.card < 0 || m.card >= m.P) return fail(err, "card must be in 0..P-1");
    if (m.Qc != q_count_for_card(m.P, m.card))
        return fail(err, "Qc does not match the balanced Q-head rule");
    if (m.q_start != q_start_for_card(m.P, m.card))
        return fail(err, "q_start does not match the balanced Q-head rule");
    if (m.q_start < 0 || m.q_start + m.Qc > 64) return fail(err, "Q head range out of 0..63");
    if (m.Gc < 1 || m.Gc > 8) return fail(err, "Gc must be in 1..8");
    const int g0 = m.q_start / 8;
    const int g1 = (m.q_start + m.Qc - 1) / 8;
    if (m.Gc != g1 - g0 + 1) return fail(err, "Gc does not cover the Q range");
    for (int lg = 0; lg < 8; lg++) {
        if (lg < m.Gc) {
            if (m.kv_global[lg] != g0 + lg) return fail(err, "kv_global is not the coverage interval");
            if (m.group_nq[lg] < 1 || m.group_nq[lg] > 8) return fail(err, "group_nq must be in 1..8");
        } else if (m.kv_global[lg] != 0 || m.group_nq[lg] != 0) {
            return fail(err, "unused local groups must be zero");
        }
        for (int j = 0; j < 8; j++) {
            if (j < m.group_nq[lg]) {
                const int lq = m.group_q_local[lg][j];
                if (lq < 0 || lq >= m.Qc) return fail(err, "group_q_local out of range");
            } else if (m.group_q_local[lg][j] != -1) {
                return fail(err, "unused group_q_local slots must be -1");
            }
        }
    }
    int covered = 0;
    std::vector<int> seen(m.Qc, 0);
    for (int lq = 0; lq < m.Qc; lq++) {
        const int lg = m.q_kv_local[lq];
        if (lg < 0 || lg >= m.Gc) return fail(err, "q_kv_local out of range");
        if ((m.q_start + lq) / 8 != m.kv_global[lg])
            return fail(err, "q head's group is not in the card's KV list");
        if (seen[lq]++) return fail(err, "duplicate local Q head in q_kv_local");
    }
    for (int lg = 0; lg < m.Gc; lg++) {
        for (int j = 0; j < m.group_nq[lg]; j++) {
            const int lq = m.group_q_local[lg][j];
            if (m.q_kv_local[lq] != lg) return fail(err, "group_q_local/q_kv_local disagree");
            covered++;
        }
    }
    if (covered != m.Qc) return fail(err, "Q heads are not covered exactly once");
    return true;
}

bool gqa_validate_card_maps(const GqaCardMap* maps, int count, std::string* err) {
    if (count < 1 || count > 8) return fail(err, "card count must be 1..8");
    std::vector<int> owner(64, -1);
    for (int c = 0; c < count; c++) {
        if (maps[c].P != count || maps[c].card != c) return fail(err, "map P/card mismatch");
        if (!gqa_validate_card_map(maps[c], err)) return false;
        for (int lq = 0; lq < maps[c].Qc; lq++) {
            const int q = maps[c].q_start + lq;
            if (owner[q] != -1) return fail(err, "Q head appears on more than one card");
            owner[q] = c;
        }
    }
    for (int q = 0; q < 64; q++)
        if (owner[q] == -1) return fail(err, "Q head is missing from all cards");
    return true;
}

bool gqa_validate_group(const GqaGroupDesc& d, const GqaCardMap* map, int Qc,
                        std::string* err) {
    if (d.n_q < 1 || d.n_q > 8) return fail(err, "n_q must be in 1..8");
    if (d.S_pad <= 0 || d.valid_len <= 0 || d.valid_len > d.S_pad)
        return fail(err, "need 0 < valid_len <= S_pad");
    if (d.S_pad % 64 != 0) return fail(err, "S_pad must be a multiple of 64");
    if (map && Qc > 0 && Qc != map->Qc) return fail(err, "Qc does not match the card map");
    if (map && d.S_pad % (map->P * 64) != 0)
        return fail(err, "S_pad must be a multiple of P*64");
    if (!(std::fabs(d.scale - kScale) < 1e-6f))
        return fail(err, "scale must be 1/sqrt(128) (v1 has no scale parameter)");
    if (!d.q_local || !d.q || !d.k || !d.v || !d.o) return fail(err, "null pointer");
    std::vector<int> seen(64, 0);
    for (int i = 0; i < d.n_q; i++) {
        const int q = d.q_local[i];
        if (q < 0 || q >= 64) return fail(err, "q_local out of range");
        if (Qc > 0 && q >= Qc) return fail(err, "q_local out of Qc range");
        if (seen[q]++) return fail(err, "duplicate q_local");
    }
    if (map) {
        bool match = false;
        for (int lg = 0; lg < map->Gc && !match; lg++) {
            if (map->group_nq[lg] != d.n_q) continue;
            bool same = true;
            for (int j = 0; j < d.n_q; j++)
                if (map->group_q_local[lg][j] != d.q_local[j]) { same = false; break; }
            match = same;
        }
        if (!match) return fail(err, "q_local is not one of the card map's local groups");
    }
    return true;
}

void GqaAttn::destroy() {
    mod_gqa_.destroy();
    mod_pack_.destroy();
    q_plane_.free();
    k_plane_.free();
    v_plane_.free();
    o_plane_.free();
    q_local_.free();
    dummy_.free();
    z_ = nullptr;
    dev_ = nullptr;
    loaded_ = false;
}

void GqaAttn::load(Ze& z, Card& c, const std::string& bins, const std::string& pack_bin) {
    destroy();
    z_ = &z;
    dev_ = c.dev;
    mod_gqa_.load(z, c.dev, bins + "/gqa_whole_def.bin");
    mod_pack_.load(z, c.dev, pack_bin);
    k_gqa_ = Kernel{mod_gqa_.kernel("joint")};
    k_pack_q_ = Kernel{mod_pack_.kernel("gqa_pack_q")};
    k_pack_k_ = Kernel{mod_pack_.kernel("gqa_pack_k")};
    k_pack_v_ = Kernel{mod_pack_.kernel("gqa_pack_v")};
    k_unpack_o_ = Kernel{mod_pack_.kernel("gqa_unpack_o")};
    dummy_.dev_alloc(z, c.dev, 64, "gqa_dummy");
    loaded_ = true;
}

void GqaAttn::run(Card& c, const GqaGroupDesc& d, int Qc, const GqaCardMap* map) {
    if (!loaded_) die("gqa: operator not loaded");
    if (c.dev != dev_) die("gqa: card does not match the loaded device");
    if (map && Qc <= 0) Qc = map->Qc;
    std::string err;
    if (!gqa_validate_group(d, map, Qc, &err)) die("gqa: %s", err.c_str());

    const int num_wg = (d.valid_len + 7) / 8;
    const int num_tiles = (d.valid_len + 31) / 32;
    auto ensure = [&](Buf& b, size_t n, const char* tag) {
        if (b.bytes < n) b.dev_alloc(*z_, c.dev, n, tag);
    };
    ensure(q_plane_, (size_t)num_wg * 16384, "gqa_q_plane");
    ensure(k_plane_, (size_t)num_tiles * 8192, "gqa_k_plane");
    ensure(v_plane_, (size_t)num_tiles * 8192, "gqa_v_plane");
    ensure(o_plane_, (size_t)num_wg * 16384, "gqa_o_plane");
    ensure(q_local_, (size_t)d.n_q * sizeof(int), "gqa_q_local");

    // The operator is synchronous; drain anything already queued so the pack ->
    // attention -> unpack chain has clean list boundaries.
    submit_wait(c);
    copy_h2d(c, q_local_.p, const_cast<int*>(d.q_local), (size_t)d.n_q * sizeof(int));
    submit_wait(c);

    // Q panels, K tiles, V tiles (independent of each other).
    k_pack_q_.group_size(64);
    k_pack_q_.arg_ptr(0, const_cast<void*>(d.q));
    k_pack_q_.arg_i32(1, d.S_pad);
    k_pack_q_.arg_ptr(2, q_local_.p);
    k_pack_q_.arg_i32(3, d.n_q);
    k_pack_q_.arg_i32(4, d.valid_len);
    k_pack_q_.arg_ptr(5, q_plane_.p);
    launch(c, k_pack_q_, (uint32_t)(num_wg * 64));

    k_pack_k_.group_size(64);
    k_pack_k_.arg_ptr(0, const_cast<void*>(d.k));
    k_pack_k_.arg_i32(1, 128);
    k_pack_k_.arg_ptr(2, k_plane_.p);
    k_pack_k_.arg_u32(3, (uint32_t)(num_tiles * 2048));
    launch(c, k_pack_k_, (uint32_t)(num_tiles * 32));

    k_pack_v_.group_size(64);
    k_pack_v_.arg_ptr(0, const_cast<void*>(d.v));
    k_pack_v_.arg_i32(1, 128);
    k_pack_v_.arg_ptr(2, v_plane_.p);
    k_pack_v_.arg_u32(3, (uint32_t)(num_tiles * 2048));
    launch(c, k_pack_v_, (uint32_t)(num_tiles * 32));
    submit_wait(c);

    // One dispatch for this local KV group.
    k_gqa_.group_size(128);
    k_gqa_.arg_ptr(0, q_plane_.p);
    k_gqa_.arg_ptr(1, k_plane_.p);
    k_gqa_.arg_ptr(2, v_plane_.p);
    k_gqa_.arg_ptr(3, o_plane_.p);
    k_gqa_.arg_ptr(4, dummy_.p);
    k_gqa_.arg_ptr(5, dummy_.p);
    k_gqa_.arg_ptr(6, dummy_.p);
    k_gqa_.arg_u32(7, 0u);
    k_gqa_.arg_u32(8, (uint32_t)d.valid_len);
    launch(c, k_gqa_, (uint32_t)num_wg);
    submit_wait(c);

    // Packed O -> head-major O for this group's q_local heads (pad rows -> 0).
    k_unpack_o_.group_size(64);
    k_unpack_o_.arg_ptr(0, o_plane_.p);
    k_unpack_o_.arg_ptr(1, d.o);
    k_unpack_o_.arg_i32(2, d.S_pad);
    k_unpack_o_.arg_ptr(3, q_local_.p);
    k_unpack_o_.arg_i32(4, d.n_q);
    k_unpack_o_.arg_i32(5, d.valid_len);
    launch(c, k_unpack_o_, (uint32_t)(d.n_q * d.S_pad));
    submit_wait(c);
}
