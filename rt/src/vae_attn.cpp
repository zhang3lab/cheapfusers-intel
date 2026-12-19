// vae_attn.cpp -- padded-D128 prod attention for the VAE (see vae_attn.h).
#include "vae_attn.h"

#include <cstdio>
#include <cstdlib>

#include "vae_run.h"   // kClipRows: one clip's row stride in the activation buffers

namespace vae {

double g_attn_prof[4] = {0, 0, 0, 0};

bool ProdAttn::init(Ze &z, Card &c, const char *prod_bins, const char *pack_bin, Module &vaemod,
                    int rows_, int max_clips_, std::string &err) {
    card = &c;
    rows = rows_;
    max_clips = max_clips_ < 1 ? 1 : max_clips_;
    blocks = (rows + 63) / 64;          // 64-query panels
    pad_rows = blocks * 64;
    tiles = (rows + 31) / 32;           // 32-key tiles
    pad_keys = tiles * 32 - rows;

    packmod.load(z, c.dev, pack_bin);
    k_pack_q = Kernel{packmod.kernel("pack_q")};
    k_pack_k = Kernel{packmod.kernel("pack_k")};
    k_pack_v = Kernel{packmod.kernel("pack_v")};
    k_zero = Kernel{packmod.kernel("zero_bf16")};
    k_unpack = Kernel{vaemod.kernel("vae_unpack_o")};
    k_pack_q_all = Kernel{vaemod.kernel("vae_pack_q_all")};
    k_pack_k_all = Kernel{vaemod.kernel("vae_pack_k_all")};
    k_pack_v_all = Kernel{vaemod.kernel("vae_pack_v_all")};
    k_combine_all = Kernel{vaemod.kernel("vae_combine_all")};
    k_pad_qk_plane = Kernel{vaemod.kernel("vae_qk_rope_pad_plane")};
    k_pad_v_plane = Kernel{vaemod.kernel("vae_cast_v_plane")};

    attn.load(z, c, prod_bins, Kernel{packmod.kernel("attn_combine")});

    q_plane = size_t(pad_rows) * kPD * 2;               // 16 KiB per 64-query panel
    // The kernel's fused K/V addressing wraps the tile counter with a mask, so it
    // can look at tiles past `tiles`: allocate/zero the next power of two.
    int tpow = 1;
    while (tpow < tiles) tpow <<= 1;
    kv_plane = size_t(tpow) * 32 * kPD * 2;             // 8 KiB per 32-key tile
    kv_tiles_pow2 = tpow;
    state_plane = size_t(blocks) * 32768;
    ml_plane = size_t(blocks) * 1024;
    den_plane = size_t(blocks) * 64 * sizeof(float);
    const size_t nc = size_t(max_clips);
    qp.dev_alloc(z, c.dev, q_plane * kHeads * nc, "attn_q");
    kp.dev_alloc(z, c.dev, kv_plane * kHeads * nc, "attn_k");
    vp.dev_alloc(z, c.dev, kv_plane * kHeads * nc, "attn_v");
    op.dev_alloc(z, c.dev, q_plane * kHeads * nc, "attn_o");
    state.dev_alloc(z, c.dev, state_plane * kHeads * nc, "attn_state");
    ml.dev_alloc(z, c.dev, ml_plane * kHeads * nc, "attn_ml");
    den.dev_alloc(z, c.dev, den_plane * kHeads * nc, "attn_den");
    // The prod kernel is D128 while the VAE heads are 64 wide: the planes' upper 64
    // dims per key/query are the zero padding, established once here and never
    // written again (the pads/packs only copy the real dims, RESEARCH §17.8).
    fill_zero(c, qp.p, q_plane * kHeads * nc);
    fill_zero(c, kp.p, kv_plane * kHeads * nc);
    fill_zero(c, vp.p, kv_plane * kHeads * nc);
    (void)err;
    logf("prod attention: %d queries (%d panels), %d keys (%d tiles/%d pow2, %d pad), %d clip set(s), "
         "planes %.1f MiB",
         rows, blocks, tiles * 32, tiles, kv_tiles_pow2, pad_keys, max_clips,
         double(q_plane * 2 * kHeads + kv_plane * 2 * kHeads + state_plane * kHeads) * nc /
                 (1024.0 * 1024.0));
    return true;
}

void ProdAttn::pad_planes(const float *q, const float *k, const float *v, const float *cosT,
                          const float *sinT, int nclips_, int rope, float eps, float qscale) {
    Card &c = *card;
    const int nc = nclips_ < 1 ? 1 : (nclips_ > max_clips ? max_clips : nclips_);
    const size_t q_clip = q_plane * kHeads;               // bytes per clip's plane set
    const size_t kv_clip = kv_plane * kHeads;
    const size_t src_row = size_t(kHeads) * kND;          // floats per activation row
    for (int cl = 0; cl < nc; ++cl) {
        const size_t src_off = size_t(cl) * kClipRows * src_row;
        auto *qd = reinterpret_cast<uint8_t *>(qp.p) + size_t(cl) * q_clip;
        auto *kd = reinterpret_cast<uint8_t *>(kp.p) + size_t(cl) * kv_clip;
        auto *vd = reinterpret_cast<uint8_t *>(vp.p) + size_t(cl) * kv_clip;
        k_pad_qk_plane.group_size(kND);
        k_pad_qk_plane.arg_ptr(0, const_cast<float *>(q + src_off));
        k_pad_qk_plane.arg_ptr(1, const_cast<float *>(k + src_off));
        k_pad_qk_plane.arg_ptr(2, const_cast<float *>(cosT));
        k_pad_qk_plane.arg_ptr(3, const_cast<float *>(sinT));
        k_pad_qk_plane.arg_ptr(4, qd);
        k_pad_qk_plane.arg_ptr(5, kd);
        k_pad_qk_plane.arg_i32(6, int(q_plane / 2));       // ushorts per head
        k_pad_qk_plane.arg_i32(7, int(kv_plane / 2));
        k_pad_qk_plane.arg_i32(8, kHeads);
        k_pad_qk_plane.arg_i32(9, kND);
        k_pad_qk_plane.arg_i32(10, rope);
        k_pad_qk_plane.arg_f32(11, eps);
        k_pad_qk_plane.arg_f32(12, qscale);
        launch(c, k_pad_qk_plane, uint32_t(rows), 2);

        k_pad_v_plane.group_size(256);
        k_pad_v_plane.arg_ptr(0, const_cast<float *>(v + src_off));
        k_pad_v_plane.arg_ptr(1, vd);
        k_pad_v_plane.arg_i32(2, int(kv_plane / 2));
        k_pad_v_plane.arg_i32(3, kHeads);
        k_pad_v_plane.arg_i32(4, kND);
        launch(c, k_pad_v_plane, uint32_t((kHeads * kND / 8 + 255) / 256), uint32_t(rows));
    }
}

void ProdAttn::run_attention(Buf &out_f16, int nclips_) {
    const bool trace = getenv("VAE_ATTN_TRACE") != nullptr;
    const bool prof = getenv("VAE_PROF") != nullptr;
    Card &c = *card;
    const int nc = nclips_ < 1 ? 1 : (nclips_ > max_clips ? max_clips : nclips_);
    const size_t q_clip = q_plane * kHeads;               // bytes per clip's plane set
    const size_t kv_clip = kv_plane * kHeads;
    double t0 = prof ? now_ms() : 0;
    // pads (or packs) were appended to this command list; keep them ahead of the partials
    dev_barrier(c);

    auto head_of = [&](int cl, int h) {
        AttnHead hd;
        hd.q = reinterpret_cast<uint8_t *>(qp.p) + size_t(cl) * q_clip + size_t(h) * q_plane;
        hd.k = reinterpret_cast<uint8_t *>(kp.p) + size_t(cl) * kv_clip + size_t(h) * kv_plane;
        hd.v = reinterpret_cast<uint8_t *>(vp.p) + size_t(cl) * kv_clip + size_t(h) * kv_plane;
        hd.o = reinterpret_cast<uint8_t *>(op.p) + size_t(cl) * q_clip + size_t(h) * q_plane;
        hd.state = reinterpret_cast<uint8_t *>(state.p) + (size_t(cl) * kHeads + h) * state_plane;
        hd.ml = reinterpret_cast<uint8_t *>(ml.p) + (size_t(cl) * kHeads + h) * ml_plane;
        hd.den = reinterpret_cast<uint8_t *>(den.p) + (size_t(cl) * kHeads + h) * den_plane;
        return hd;
    };

    // 1 segment over all `tiles` keys: no inter-clip or inter-head dependency, so
    // all 32 x nc dispatches can be issued back to back (they overlap on the GPU).
    for (int cl = 0; cl < nc; ++cl)
        for (int h = 0; h < kHeads; ++h) attn.split_partial(c, head_of(cl, h), blocks, tiles, 0, 0, 0);
    dev_barrier(c);
    if (trace) logf("  attn: partials done");

    // one dispatch per clip for all 32 heads (the per-head dispatch only had 29
    // workgroups, which underfills the GPU)
    for (int cl = 0; cl < nc; ++cl) {
        k_combine_all.group_size(128);
        k_combine_all.arg_ptr(0, reinterpret_cast<uint8_t *>(state.p) + size_t(cl) * kHeads * state_plane);
        k_combine_all.arg_ptr(1, reinterpret_cast<uint8_t *>(ml.p) + size_t(cl) * kHeads * ml_plane);
        k_combine_all.arg_ptr(2, reinterpret_cast<uint8_t *>(den.p) + size_t(cl) * kHeads * den_plane);
        k_combine_all.arg_ptr(3, reinterpret_cast<uint8_t *>(op.p) + size_t(cl) * q_clip);
        k_combine_all.arg_u32(4, uint32_t(blocks));
        k_combine_all.arg_u32(5, 1);                    // nseg
        k_combine_all.arg_u32(6, uint32_t(pad_keys));
        k_combine_all.arg_i32(7, int(state_plane / 4));  // floats per head
        k_combine_all.arg_i32(8, int(ml_plane / 4));
        k_combine_all.arg_i32(9, int(den_plane / 4));
        k_combine_all.arg_i32(10, int(q_plane / 2));     // ushorts per head
        launch(c, k_combine_all, uint32_t(blocks), uint32_t(kHeads));
    }
    dev_barrier(c);
    if (trace) logf("  attn: combine done");

    for (int cl = 0; cl < nc; ++cl) {
        k_unpack.group_size(256);
        k_unpack.arg_ptr(0, reinterpret_cast<uint8_t *>(op.p) + size_t(cl) * q_clip);
        k_unpack.arg_ptr(1,
                         reinterpret_cast<uint8_t *>(out_f16.p) + size_t(cl) * kClipRows * kD * 2);
        k_unpack.arg_i32(2, pad_rows);
        k_unpack.arg_i32(3, kHeads);
        k_unpack.arg_i32(4, kND);
        k_unpack.arg_i32(5, kPD);
        k_unpack.arg_f32(6, 1.0f);   // attn_combine writes RNE, so no bias to undo
        // the kernel indexes with get_global_id, so the grid is in groups of 256
        launch(c, k_unpack, uint32_t((kHeads * kND / 8 + 255) / 256), uint32_t(rows));
    }
    submit_wait(c);
    if (prof) { g_attn_prof[3] += now_ms() - t0; }
    if (trace) logf("  attn: unpack done");
}

void ProdAttn::run(Buf &qkv, Buf &out_f16, int nclips_) {
    const bool trace = getenv("VAE_ATTN_TRACE") != nullptr;
    Card &c = *card;
    const int nc = nclips_ < 1 ? 1 : (nclips_ > max_clips ? max_clips : nclips_);
    const size_t row_stride = size_t(3) * kHeads * kPD;   // ushorts per row
    const size_t q_words = size_t(blocks) * 4096;         // dwords per head
    const size_t k_words = size_t(tiles) * 2048;
    const size_t q_clip = q_plane * kHeads;               // bytes per clip's plane set
    const size_t kv_clip = kv_plane * kHeads;
    const int kv_head_words = kv_tiles_pow2 * 2048;
    // the caller may have left the pad kernels pending in this command list: order
    // them before the packs (the pad kernels write the qkv buffer the packs read)
    dev_barrier(c);

    // All 32 heads of every clip per dispatch family: the per-head pack dispatches
    // are small enough that their launch cost is visible (RESEARCH §17.6).
    for (int cl = 0; cl < nc; ++cl) {
        auto *base = reinterpret_cast<uint16_t *>(qkv.p) + size_t(cl) * kClipRows * row_stride;
        auto *qd = reinterpret_cast<uint8_t *>(qp.p) + size_t(cl) * q_clip;
        auto *kd = reinterpret_cast<uint8_t *>(kp.p) + size_t(cl) * kv_clip;
        auto *vd = reinterpret_cast<uint8_t *>(vp.p) + size_t(cl) * kv_clip;
        k_pack_q_all.group_size(256);
        k_pack_q_all.arg_ptr(0, base);
        k_pack_q_all.arg_i32(1, int(row_stride));
        k_pack_q_all.arg_i32(2, 0);
        k_pack_q_all.arg_ptr(3, qd);
        k_pack_q_all.arg_i32(4, int(q_words));
        k_pack_q_all.arg_u32(5, uint32_t(q_words));
        k_pack_q_all.arg_i32(6, kND);
        launch(c, k_pack_q_all, uint32_t((q_words + 255) / 256), uint32_t(kHeads));
        k_pack_k_all.group_size(256);
        k_pack_k_all.arg_ptr(0, base);
        k_pack_k_all.arg_i32(1, int(row_stride));
        k_pack_k_all.arg_i32(2, kHeads * kPD);
        k_pack_k_all.arg_ptr(3, kd);
        k_pack_k_all.arg_i32(4, kv_head_words);
        k_pack_k_all.arg_u32(5, uint32_t(k_words));
        k_pack_k_all.arg_i32(6, kND);
        launch(c, k_pack_k_all, uint32_t((k_words + 255) / 256), uint32_t(kHeads));
        k_pack_v_all.group_size(256);
        k_pack_v_all.arg_ptr(0, base);
        k_pack_v_all.arg_i32(1, int(row_stride));
        k_pack_v_all.arg_i32(2, 2 * kHeads * kPD);
        k_pack_v_all.arg_ptr(3, vd);
        k_pack_v_all.arg_i32(4, kv_head_words);
        k_pack_v_all.arg_u32(5, uint32_t(k_words));
        k_pack_v_all.arg_i32(6, kND);
        launch(c, k_pack_v_all, uint32_t((k_words + 255) / 256), uint32_t(kHeads));
    }
    if (trace) logf("  attn: packs done");
    run_attention(out_f16, nclips_);
}

}  // namespace vae
