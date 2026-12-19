// card.cpp -- per-card buffers and the v1 (host staging, no overlap) pipeline.
#include "card.h"

#include <cstring>
#include <ctime>

// QKV A2A H table from research/a2a_cinfba/real_hist/qkv_H_table.csv (49-step
// real histogram, one H per layer and tensor; average record escape 0.2552%).
// The receiver uses the same table: H is not carried per record.
static const uint8_t kQkvHTable[50][3] = {
    {57, 57, 58},  // layer 0
    {58, 58, 59},  // layer 1
    {58, 58, 58},  // layer 2
    {58, 58, 58},  // layer 3
    {58, 58, 58},  // layer 4
    {58, 58, 58},  // layer 5
    {58, 58, 58},  // layer 6
    {58, 58, 58},  // layer 7
    {58, 58, 58},  // layer 8
    {58, 58, 58},  // layer 9
    {58, 58, 58},  // layer 10
    {58, 58, 58},  // layer 11
    {58, 58, 58},  // layer 12
    {58, 58, 58},  // layer 13
    {58, 58, 58},  // layer 14
    {58, 58, 58},  // layer 15
    {58, 57, 58},  // layer 16
    {58, 57, 58},  // layer 17
    {58, 58, 59},  // layer 18
    {58, 58, 59},  // layer 19
    {58, 57, 59},  // layer 20
    {58, 57, 59},  // layer 21
    {58, 57, 59},  // layer 22
    {57, 57, 59},  // layer 23
    {57, 57, 59},  // layer 24
    {58, 57, 59},  // layer 25
    {58, 58, 59},  // layer 26
    {58, 58, 59},  // layer 27
    {58, 58, 59},  // layer 28
    {57, 58, 59},  // layer 29
    {57, 57, 59},  // layer 30
    {57, 57, 60},  // layer 31
    {57, 57, 60},  // layer 32
    {58, 58, 60},  // layer 33
    {57, 58, 60},  // layer 34
    {58, 58, 60},  // layer 35
    {58, 58, 60},  // layer 36
    {58, 58, 60},  // layer 37
    {58, 58, 60},  // layer 38
    {57, 58, 60},  // layer 39
    {57, 58, 60},  // layer 40
    {57, 58, 60},  // layer 41
    {57, 57, 60},  // layer 42
    {58, 58, 60},  // layer 43
    {58, 58, 60},  // layer 44
    {58, 58, 60},  // layer 45
    {58, 58, 60},  // layer 46
    {58, 58, 60},  // layer 47
    {58, 58, 60},  // layer 48
    {59, 59, 60},  // layer 49
};

A2A make_a2a(const Shapes &s) {
    A2A a;
    for (int src = 0; src < s.P; ++src) {
        size_t off = 0;
        for (int d = 0; d < s.P; ++d) {
            if (d == src) continue;
            for (int hl = 0; hl < s.heads_c[d]; ++hl) {
                a.qkv_off[src][d][hl] = off;
                off += size_t(s.tpc[src]) * 768;   // Q|K|V slices for one head
            }
            a.qkv_dbytes[src][d] = size_t(s.heads_c[d]) * s.tpc[src] * 768;
        }
        a.qkv_bytes[src] = off;
        off = 0;
        for (int d = 0; d < s.P; ++d) {
            if (d == src) continue;
            for (int hl = 0; hl < s.heads_c[src]; ++hl) {
                a.o_off[src][d][hl] = off;
                off += size_t(s.tpc[d]) * 256;     // one head, destination tokens
            }
            a.o_dbytes[src][d] = size_t(s.heads_c[src]) * s.tpc[d] * 256;
        }
        a.o_bytes[src] = off;
        a.max_bytes = std::max(a.max_bytes, std::max(a.qkv_bytes[src], a.o_bytes[src]));
    }
    return a;
}

size_t fixed_device_bytes(const Shapes &s, bool dst_bf16, bool h3) {
    size_t b = 0;
    b += s.x_bf16 * 2;                 // x, y
    b += s.qkv_bf16;
    const size_t h = dst_bf16 ? 2 : 4;   // f32 intermediates halve to bf16
    b += (s.qkv_c + s.ff_c + s.down_c + s.out_c) / 4 * h + s.silu;
    b += s.o_recv + s.o_tok;
    b += s.max_heads * (s.q_plane + 2 * s.kv_plane);
    b += s.max_heads * s.o_plane;
    b += size_t(s.attn_slots) * (s.attn_state + s.attn_ml);
    b += s.a_q_send * 2;               // send_dev (qkv then o, reused)
    b += s.w_scratch;
    if (h3) b += 2 * size_t(s.S) * 96 * 4;   // 3-axis RoPE cos/sin
    return b;
}

void CardRun::init(Shared &sh_, int idx) {
    sh = &sh_;
    c = idx;
    card = &sh->z->cards[idx];
    qkv_comp_ = cfg().qkv_cinfba != 0;
    if (const char *e = getenv("RT_QKV_CINFBA")) qkv_comp_ = atoi(e) != 0;
    if (const char *e = getenv("RT_QKV_H")) {
        qkv_fixed_h_ = atoi(e);
        if (qkv_fixed_h_ < 0 || 2 * qkv_fixed_h_ + 15 > 255)
            die("RT_QKV_H=%d: window [2H,2H+15] is outside the 8-bit bf16 exponent",
                    qkv_fixed_h_);
    }
    if (qkv_comp_)
        logf("card %d: QKV-only cinfba A2A enabled (%s)", c,
                qkv_fixed_h_ > 0 ? fmt("fixed H=%d", qkv_fixed_h_).c_str()
                                 : "50x3 static H table");
    alloc_bufs();
    load_kernels();
    if (!cfg().overlap_fetch)
        stage_.init(*sh->z, s(), sh->w->layout, *sh->w, fmt("c%d", c).c_str());
    h3_ = cfg().h3_block && s().d % 8 == 0;
    if (cfg().real) {
        h3_ = true;
        const int S = s().S, F = 16, rope = 2 * 3 * F;
        rope_c_.dev_alloc(*sh->z, card->dev, size_t(S) * rope * 4, "rope_c");
        rope_s_.dev_alloc(*sh->z, card->dev, size_t(S) * rope * 4, "rope_s");
        h3_rope_dim_ = rope;
    } else if (h3_) {
        // Synthetic adaLN table: the real block projects the timestep embedding
        // into six [d] modulation vectors per (timestep, modality) row, and the
        // packed rows all share one video row, so one [6][d] table per block is
        // the right shape.  a = norm_weight * (1 + scale), b = shift, and the
        // gates are kept near 1 so 50 residual layers stay finite.
        const int d = s().d;
        ada_.dev_alloc(*sh->z, card->dev, size_t(6) * d * sizeof(float), "ada");
        std::vector<float> h(size_t(6) * d);
        Rng rng(uint64_t(cfg().seed) * 7919u + 13u);
        for (int k = 0; k < 6; ++k)
            for (int j = 0; j < d; ++j) {
                const float u = rng.uni();
                float v;
                if (k == 0 || k == 3) v = (1.0f + 0.1f * (u - 0.5f)) * (1.0f + 0.2f * (rng.uni() - 0.5f));
                else if (k == 1 || k == 4) v = 0.2f * (u - 0.5f);
                else v = 0.5f + 0.5f * u;
                h[size_t(k) * d + j] = v;
            }
        // QK-RMSNorm weights and the 3-axis RoPE table (diffusers
        // MiniMaxH3RotaryPosEmbed: inv_freq over rope_freq_dim, three axes
        // concatenated then duplicated, rotate_half over the first 2*3*F dims).
        const int dh = s().dh;
        const int F = 16, rope = 2 * 3 * F;
        qkw_.dev_alloc(*sh->z, card->dev, size_t(2) * dh * sizeof(float), "qkw");
        std::vector<float> wq(size_t(2) * dh);
        for (int k = 0; k < 2; ++k)
            for (int j = 0; j < dh; ++j) wq[size_t(k) * dh + j] = 1.0f + 0.1f * (rng.uni() - 0.5f);
        Buf wb;
        wb.host_alloc(*sh->z, wq.size() * sizeof(float), "qkw_h");
        std::memcpy(wb.p, wq.data(), wq.size() * sizeof(float));
        copy_h2d(*card, qkw_.p, wb.p, wb.bytes);
        submit_wait(*card);
        // synthetic position ids: a 48 x 84 frame grid, frames along t
        const int S = s().S;
        std::vector<float> cs(size_t(S) * rope), sn(size_t(S) * rope);
        std::vector<float> inv(F);
        for (int i = 0; i < F; ++i) inv[i] = std::pow(10000.0f, -float(2 * i) / float(2 * F));
        for (int r = 0; r < S; ++r) {
            const float pos[3] = {float(r / 4032), float((r % 4032) / 84), float(r % 84)};
            for (int j = 0; j < rope; ++j) {
                const int jj = j % (3 * F);
                const float ang = pos[jj / F] * inv[jj % F];
                cs[size_t(r) * rope + j] = std::cos(ang);
                sn[size_t(r) * rope + j] = std::sin(ang);
            }
        }
        rope_c_.dev_alloc(*sh->z, card->dev, cs.size() * sizeof(float), "rope_c");
        rope_s_.dev_alloc(*sh->z, card->dev, sn.size() * sizeof(float), "rope_s");
        Buf cb, sb;
        cb.host_alloc(*sh->z, cs.size() * sizeof(float), "rope_ch");
        sb.host_alloc(*sh->z, sn.size() * sizeof(float), "rope_sh");
        std::memcpy(cb.p, cs.data(), cs.size() * sizeof(float));
        std::memcpy(sb.p, sn.data(), sn.size() * sizeof(float));
        copy_h2d(*card, rope_c_.p, cb.p, cb.bytes);
        copy_h2d(*card, rope_s_.p, sb.p, sb.bytes);
        submit_wait(*card);
        h3_rope_dim_ = rope;
        logf("card %d: H3 block tables: ada %.0f KB, rope cos+sin %.1f MB", c,
                (6.0 * d * 4) / 1024.0, 2.0 * cs.size() * 4 / 1e6);
        Buf hb;
        hb.host_alloc(*sh->z, h.size() * sizeof(float), "ada_h");
        std::memcpy(hb.p, h.data(), h.size() * sizeof(float));
        copy_h2d(*card, ada_.p, hb.p, hb.bytes);
        submit_wait(*card);
    }
    gemm_.init(*card, sh->z->driver, sh->z->ctx);
    gemm_.set_weight_scale(float(cfg().weight_scale));
    if (!gemm_.enabled()) die("card %d: oneDNN ZE GEMM unavailable", c);
}

void CardRun::alloc_bufs() {
    const Shapes &S = s();
    const int tpc = S.tpc[c], hpc = S.heads_c[c];
    x_.dev_alloc(*sh->z, card->dev, S.x_bf16, "x");
    y_.dev_alloc(*sh->z, card->dev, S.y_bf16, "y");
    qkv_.dev_alloc(*sh->z, card->dev, S.qkv_bf16, "qkv");
    const bool b16 = gemm_dst_bf16();
    qkv_c_.dev_alloc(*sh->z, card->dev, b16 ? S.qkv_c / 2 : S.qkv_c, "qkv_c");
    ff_c_.dev_alloc(*sh->z, card->dev, b16 ? S.ff_c / 2 : S.ff_c, "ff_c");
    down_c_.dev_alloc(*sh->z, card->dev, b16 ? S.down_c / 2 : S.down_c, "down_c");
    out_c_.dev_alloc(*sh->z, card->dev, b16 ? S.out_c / 2 : S.out_c, "out_c");
    silu_.dev_alloc(*sh->z, card->dev, S.silu, "silu");
    o_recv_.dev_alloc(*sh->z, card->dev, S.o_recv, "o_recv");
    o_tok_.dev_alloc(*sh->z, card->dev, S.o_tok, "o_tok");
    q_planes_.dev_alloc(*sh->z, card->dev, size_t(hpc) * S.q_plane, "q_planes");
    k_planes_.dev_alloc(*sh->z, card->dev, size_t(hpc) * S.kv_plane, "k_planes");
    v_planes_.dev_alloc(*sh->z, card->dev, size_t(hpc) * S.kv_plane, "v_planes");
    o_planes_.dev_alloc(*sh->z, card->dev, size_t(hpc) * S.o_plane, "o_planes");
    // Checkpoint slots: the attention never reads a slot it did not write first
    // (`first`/partial dispatches start from m=-inf, l=0 and zeroed accumulators,
    // exactly like `whole`), so nothing has to be zeroed here - the old per-head
    // fill_zero was dead work and, being an unordered memory fill on the same
    // command list, a hazard of its own.
    attn_state_.dev_alloc(*sh->z, card->dev, S.attn_state * S.attn_slots, "attn_state");
    attn_ml_.dev_alloc(*sh->z, card->dev, S.attn_ml * S.attn_slots, "attn_ml");
    attn_den_.dev_alloc(*sh->z, card->dev, S.attn_den * S.attn_slots, "attn_den");
    send_dev_.dev_alloc(*sh->z, card->dev, S.a_q_send, "send_dev");
    qkv_cnt_.dev_alloc(*sh->z, card->dev, 4096, "qkv_cnt");
    qkv_cnt_h_.host_alloc(*sh->z, 4096, "qkv_cnt_h");
    w_scratch_.dev_alloc(*sh->z, card->dev, S.w_scratch, "w_scratch");
    if (cfg().overlap_fetch) w_scratch2_.dev_alloc(*sh->z, card->dev, S.w_scratch, "w_scratch2");
    // the driver refuses single allocations above ~3-4 GiB, so split the cache
    size_t cache_total = sh->wlayout->cache_total;
    const size_t PIECE = 2ull << 30;
    while (cache_total) {
        size_t n = std::min(cache_total, PIECE);
        cache_.emplace_back();
        cache_.back().dev_alloc(*sh->z, card->dev, n, "cache");
        cache_total -= n;
    }
    (void)tpc;
}

void CardRun::load_kernels() {
    const Shapes &S = s();
    std::string kdir = cfg().kernels;
    pack_mod_.load(*sh->z, card->dev, kdir + "/pack_dg2.bin");
    kcast_ = Kernel{pack_mod_.kernel("f32_to_bf16")};
    ksilu_ = Kernel{pack_mod_.kernel("silu_mul")};
    ksilu_b_ = Kernel{pack_mod_.kernel("silu_mul_b")};
    krms_ = Kernel{pack_mod_.kernel("rms_ada")};
    kres_ = Kernel{pack_mod_.kernel("res_gate")};
    kqkr_ = Kernel{pack_mod_.kernel("qk_norm_rope")};
    // real-input path: round-to-nearest variants + per-row adaLN tables
    kqkr_rn_ = Kernel{pack_mod_.kernel("qk_norm_rope_rn")};
    krms_r_ = Kernel{pack_mod_.kernel("rms_ada_rows")};
    kres_r_ = Kernel{pack_mod_.kernel("res_gate_rows")};
    krms_v_ = Kernel{pack_mod_.kernel("rms_ada_vec_rows")};
    kres_v_ = Kernel{pack_mod_.kernel("res_gate_vec_rows")};
    ka_decode_ = Kernel{pack_mod_.kernel("adaln_decode_layer")};
    ka_encode_ = Kernel{pack_mod_.kernel("adaln_encode_layer")};
    kzero_ = Kernel{pack_mod_.kernel("zero_bf16")};
    kbias_ = Kernel{pack_mod_.kernel("bias_cast_bf16")};
    kb2f_ = Kernel{pack_mod_.kernel("bf16_to_f32")};
    kunshard_ = Kernel{pack_mod_.kernel("unshard_o")};
    if (qkv_comp_) {
        kqkv_enc_ = Kernel{pack_mod_.kernel("qkv_comp_encode")};
        kqkv_dec_ = Kernel{pack_mod_.kernel("qkv_comp_decode")};
    }
    kq_ = Kernel{pack_mod_.kernel("pack_q")};
    kk_ = Kernel{pack_mod_.kernel("pack_k")};
    kv_ = Kernel{pack_mod_.kernel("pack_v")};
    // one module load per card: the attention reduce kernel comes from the same
    // zebin as the pack kernels
    attn_.load(*sh->z, *card, cfg().attn_bins, Kernel{pack_mod_.kernel("attn_combine")});
    (void)S;
}

void CardRun::shutdown() {
    if (stage_.enabled()) {
        double ms = 0;
        int n = 0;
        stage_.stats(ms, n);
        logf("card %d: pin ring filled %d times, %.1f ms/fill (host memcpy)", c, n,
                n ? ms / n : 0.0);
    }
    stage_.shutdown();
    attn_.destroy();
    gemm_.shutdown();
    pack_mod_.destroy();
}

void CardRun::sync_after(const char *name, double t0) {
    submit_wait(*card);
    sh->trace.add(name, t0, now_ms());
}

void CardRun::copy_to_cache(size_t off, const void *src, size_t bytes) {
    const size_t PIECE = 2ull << 30;
    const uint8_t *s = (const uint8_t *)src;
    while (bytes) {
        size_t piece = off / PIECE, within = off % PIECE;
        size_t n = std::min(bytes, PIECE - within);
        copy_h2d(*card, cache_[piece].as<uint8_t>() + within, s, n);
        off += n; s += n; bytes -= n;
    }
}

// The static cache is a prefix of every tensor of every resident layer; fill it
// once, before any layer runs, or every layer would GEMM on stale memory.
//
// Direct H2D from the pageable package mmap caps at ~1.2 GB/s aggregate across
// cards (TODO_16), while the per-layer fetch path reaches ~9 GB/s by first
// copying into pinned memory.  Borrow the pin ring's two buffers (already
// faulted by its producer; no extra memlock) and stream the cache through them,
// overlapping each host memcpy with the previous chunk's DMA.  Each ring buffer
// is idle until the first request(), which only happens when a layer runs.
void CardRun::warm_cache() {
    if (cache_.empty()) return;
    const WLayout &L = sh->w->layout;
    const Shapes &S = s();
    double t0 = now_ms();
    size_t bytes = 0;
    for (int l = 0; l < sh->w->resident; ++l) bytes += L.cache_per_layer;

    uint8_t *pbuf[2] = {nullptr, nullptr};
    size_t pbytes = 0;
    bool pinned = !getenv("RT_NO_WARM_PIN") && stage_.warm_buffers(pbuf[0], pbuf[1], pbytes);
    Buf tmp[2];
    if (!pinned && !getenv("RT_NO_WARM_PIN")) {
        // No fetch ring (e.g. --overlap-fetch, a pinned reservoir, or a ring
        // that could not be allocated): use a small private double buffer.
        const size_t want = 32ull << 20;
        if (tmp[0].try_host_alloc(*sh->z, want, "warm_stage") &&
            tmp[1].try_host_alloc(*sh->z, want, "warm_stage")) {
            pbuf[0] = tmp[0].as<uint8_t>();
            pbuf[1] = tmp[1].as<uint8_t>();
            pbytes = want;
            pinned = true;
        } else {
            tmp[0].free();
            tmp[1].free();
        }
    }

    if (pinned) {
        struct Piece { const uint8_t *src; uint8_t *dst; size_t bytes; };
        std::vector<Piece> pieces;
        const size_t chunk = std::min<size_t>(64ull << 20, pbytes);
        const size_t PIECE = 2ull << 30;
        auto add = [&](const uint8_t *src, size_t cache_off, size_t n) {
            while (n) {
                size_t piece = cache_off / PIECE, within = cache_off % PIECE;
                size_t m = std::min(n, PIECE - within);
                while (m) {
                    size_t k = std::min(m, chunk);
                    pieces.push_back({src, cache_[piece].as<uint8_t>() + within, k});
                    src += k;
                    within += k;
                    cache_off += k;
                    n -= k;
                    m -= k;
                }
            }
        };
        for (int l = 0; l < sh->w->resident; ++l) {
            const uint8_t *src = sh->w->layer(l);
            size_t off = size_t(l) * L.cache_per_layer;
            add(src + L.off_qkv, off, L.cached_qkv); off += L.cached_qkv;
            add(src + L.off_out, off, L.cached_out); off += L.cached_out;
            add(src + L.off_ff, off, L.cached_ff); off += L.cached_ff;
            add(src + L.off_down, off, L.cached_down); off += L.cached_down;
            add(src + L.off_adaln, off, L.cached_adaln);
        }
        if (card->has_copy_queue && !pieces.empty()) {
            int b = 0;
            std::memcpy(pbuf[0], pieces[0].src, pieces[0].bytes);
            for (size_t i = 0; i < pieces.size(); ++i) {
                copy2_reset(*card);
                copy2_h2d(*card, pieces[i].dst, pbuf[b], pieces[i].bytes);
                submit_async2(*card);
                if (i + 1 < pieces.size())
                    std::memcpy(pbuf[b ^ 1], pieces[i + 1].src, pieces[i + 1].bytes);
                wait2(*card);
                b ^= 1;
            }
        } else {
            // No copy-only queue: still avoid the pageable path, one chunk at a
            // time through the first pinned buffer.
            for (auto &p : pieces) {
                std::memcpy(pbuf[0], p.src, p.bytes);
                copy_h2d(*card, p.dst, pbuf[0], p.bytes);
            }
            submit_wait(*card);
        }
    } else {
        for (int l = 0; l < sh->w->resident; ++l) {
            const uint8_t *src = sh->w->layer(l);
            size_t off = size_t(l) * L.cache_per_layer;
            copy_to_cache(off, src + L.off_qkv, L.cached_qkv); off += L.cached_qkv;
            copy_to_cache(off, src + L.off_out, L.cached_out); off += L.cached_out;
            copy_to_cache(off, src + L.off_ff, L.cached_ff); off += L.cached_ff;
            copy_to_cache(off, src + L.off_down, L.cached_down); off += L.cached_down;
            copy_to_cache(off, src + L.off_adaln, L.cached_adaln); off += L.cached_adaln;
        }
        submit_wait(*card);
    }
    logf("card %d: cache warmed with %.2f GiB in %.2f s (%s)", c, bytes / 1073741824.0,
            (now_ms() - t0) / 1e3, pinned ? "pinned staging" : "pageable H2D");
    cnt.w_bytes += bytes;   // not a per-layer fetch; subtract in the report
    cnt.w_bytes = 0;
    (void)S;
}

void CardRun::copy_from_cache(size_t off, void *dst, size_t bytes) {
    const size_t PIECE = 2ull << 30;
    uint8_t *d = (uint8_t *)dst;
    while (bytes) {
        size_t piece = off / PIECE, within = off % PIECE;
        size_t n = std::min(bytes, PIECE - within);
        copy_d2d(*card, d, cache_[piece].as<uint8_t>() + within, n);
        off += n; d += n; bytes -= n;
    }
}

void CardRun::dbgbf(const char *what, const void *dev, size_t nvals) {
    if (!getenv("RT_DUMP_STAGE")) return;
    size_t n = std::min<size_t>(nvals, 1 << 16);
    static Buf hb;
    if (hb.bytes < n * 2) hb.host_alloc(*sh->z, n * 2, "dbg");
    copy_d2h(*card, hb.p, dev, n * 2);
    submit_wait(*card);
    const uint16_t *p = (const uint16_t *)hb.p;
    size_t badd = 0, zero = 0;
    double mx = 0, sum = 0;
    for (size_t i = 0; i < n; ++i) {
        float f = bf16_to_f32(p[i]);
        if (!std::isfinite(f)) badd++;
        else { zero += (f == 0.0f); mx = std::max(mx, (double)std::fabs(f)); sum += std::fabs(f); }
    }
    logf("[c%d] %-10s bf16 n=%zu nonfinite=%zu zero=%zu absmax=%.4g absmean=%.3g", c, what, n,
            badd, zero, mx, sum / n);
}

void CardRun::dbgf32(const char *what, const void *dev, size_t nvals) {
    if (!getenv("RT_DUMP_STAGE")) return;
    size_t n = std::min<size_t>(nvals, 1 << 16);
    static Buf hb;
    if (hb.bytes < n * 4) hb.host_alloc(*sh->z, n * 4, "dbg");
    copy_d2h(*card, hb.p, dev, n * 4);
    submit_wait(*card);
    const float *p = (const float *)hb.p;
    size_t badd = 0, zero = 0;
    double mx = 0, sum = 0;
    for (size_t i = 0; i < n; ++i) {
        float f = p[i];
        if (!std::isfinite(f)) badd++;
        else { zero += (f == 0.0f); mx = std::max(mx, (double)std::fabs(f)); sum += std::fabs(f); }
    }
    logf("[c%d] %-10s f32 n=%zu nonfinite=%zu zero=%zu absmax=%.4g absmean=%.3g", c, what, n,
            badd, zero, mx, sum / n);
}

void CardRun::cast(void *dst_bf16, const void *src_f32, size_t nvalues) {
    kcast_.group_size(256);
    kcast_.arg_ptr(0, (void *)src_f32);
    kcast_.arg_ptr(1, dst_bf16);
    kcast_.arg_u32(2, (uint32_t)nvalues);
    launch(*card, kcast_, (uint32_t)((nvalues + 8 * 255) / (8 * 256)));
}

// ---------------------------------------------------------------------------
// layer
// ---------------------------------------------------------------------------
// Issue the fetch of layer `l` into scratch buffer `buf` on the copy-only
// queue.  Returns immediately; `wait_prefetch()` waits for it.  This is the
// first (and only) overlap in v1.x: the next layer's weights stream while the
// current layer computes, so the fetch disappears from the critical path.
void CardRun::prefetch_into(int l, int buf) {
    const Shapes &S = s();
    const WLayout &L = sh->w->layout;
    const uint8_t *src = sh->w->layer(l % sh->w->resident);
    uint8_t *dst = (buf ? w_scratch2_ : w_scratch_).as<uint8_t>();
    size_t cache_off = size_t(l % sh->w->resident) * L.cache_per_layer;
    struct T { size_t off, bytes, cached; };
    T ts[5] = {{L.off_qkv, S.w_qkv, L.cached_qkv},
               {L.off_out, S.w_out, L.cached_out},
               {L.off_ff, S.w_ff, L.cached_ff},
               {L.off_down, S.w_down, L.cached_down},
               {L.off_adaln, S.w_adaln, L.cached_adaln}};
    copy2_reset(*card);
    size_t fetched = 0;
    for (auto &t : ts) {
        if (t.cached && !cache_.empty()) {
            // cache reads are device-local; route them through the same list
            const size_t PIECE = 2ull << 30;
            size_t off = cache_off, bytes = t.cached;
            uint8_t *d = dst + t.off;
            while (bytes) {
                size_t piece = off / PIECE, within = off % PIECE;
                size_t n = std::min(bytes, PIECE - within);
                copy2_d2d(*card, d, cache_[piece].as<uint8_t>() + within, n);
                off += n; d += n; bytes -= n;
            }
        }
        if (t.bytes > t.cached) {
            copy2_h2d(*card, dst + t.off + t.cached, src + t.off + t.cached, t.bytes - t.cached);
            fetched += t.bytes - t.cached;
        }
        cache_off += t.cached;
    }
    cnt.w_bytes += fetched;
    submit_async2(*card);
    prefetch_pending_ = true;
}

void CardRun::wait_prefetch() {
    if (!prefetch_pending_) return;
    double t0 = now_ms();
    wait2(*card);
    cnt.fetch_ms += now_ms() - t0;
    prefetch_pending_ = false;
}

void CardRun::fetch_weights(int l) {
    const Shapes &S = s();
    const WLayout &L = sh->w->layout;
    const uint8_t *src = sh->w->layer(l % sh->w->resident);
    uint8_t *dst = w_active().as<uint8_t>();
    size_t cache_off = size_t(l % sh->w->resident) * L.cache_per_layer;
    struct T { size_t off, bytes, cached; };
    T ts[5] = {{L.off_qkv, S.w_qkv, L.cached_qkv},
               {L.off_out, S.w_out, L.cached_out},
               {L.off_ff, S.w_ff, L.cached_ff},
               {L.off_down, S.w_down, L.cached_down},
               {L.off_adaln, S.w_adaln, L.cached_adaln}};
    double t0 = now_ms();
    // the CPU has been copying this layer's miss window into the pinned ring
    // since the previous fetch; by now it is normally done
    const uint8_t *staged = nullptr;
    if (stage_.enabled()) {
        double tw = now_ms();
        staged = stage_.wait(l);
        cnt.stage_ms += now_ms() - tw;
    }
    size_t fetched = 0, ring = 0;
    for (auto &t : ts) {
        if (t.cached && !cache_.empty()) copy_from_cache(cache_off, dst + t.off, t.cached);
        if (t.bytes > t.cached) {
            const uint8_t *s = staged ? staged + ring : src + t.off + t.cached;
            copy_h2d(*card, dst + t.off + t.cached, s, t.bytes - t.cached);
            fetched += t.bytes - t.cached;
            ring += t.bytes - t.cached;
        }
        cache_off += t.cached;
    }
    cnt.w_bytes += fetched;
    sync_after("fetch_w", t0);
    cnt.fetch_ms += now_ms() - t0;
    dbgbf("w_scratch", dst, 4096);
}

// norm1/norm2 + adaLN modulate: dst = rmsnorm(src) * a[which] + b[which]
void CardRun::norm_ada(Buf &dst, Buf &src, int which) {
    const Shapes &S = s();
    const int tpc = S.tpc[c];
    const float *ada = ada_.as<float>();
    const bool msa = which == 0;
    double t0 = now_ms();
    krms_.group_size(256);
    krms_.arg_ptr(0, src.p);
    krms_.arg_ptr(1, (void *)(ada + (msa ? 0 : 3) * S.d));
    krms_.arg_ptr(2, (void *)(ada + (msa ? 1 : 4) * S.d));
    krms_.arg_ptr(3, dst.p);
    krms_.arg_i32(4, S.d);
    krms_.arg_f32(5, 1e-6f);
    launch(*card, krms_, (uint32_t)tpc);
    sync_after("norm_ada", t0);
    cnt.norm_ms += now_ms() - t0;
}

// gated residual: dst_res = dst_res + gate[which] * delta, in place
void CardRun::res_gate(Buf &dst_res, Buf &delta, int which) {
    const Shapes &S = s();
    const size_t n = size_t(S.tpc[c]) * S.d;
    const float *ada = ada_.as<float>();
    double t0 = now_ms();
    kres_.group_size(256);
    kres_.arg_ptr(0, dst_res.p);
    kres_.arg_ptr(1, delta.p);
    kres_.arg_ptr(2, (void *)(ada + (which == 0 ? 2 : 5) * S.d));
    kres_.arg_ptr(3, dst_res.p);
    kres_.arg_i32(4, S.d);
    launch(*card, kres_, (uint32_t)((n / 8 + 255) / 256));
    sync_after("res_gate", t0);
    cnt.res_ms += now_ms() - t0;
}

// QK-RMSNorm + 3-axis RoPE on the raw QKV output, before pack_a2a() swizzles it.
// Every card applies it to its own token rows with the global position, so the
// planes are identical to a P=1 run (checked with --dump-planes).
void CardRun::qk_norm_rope() {
    const Shapes &S = s();
    const int tpc = S.tpc[c], dh = S.dh;
    double t0 = now_ms();
    kqkr_.group_size(32);
    kqkr_.arg_ptr(0, qkv_.p);
    kqkr_.arg_ptr(1, qkw_.p);
    kqkr_.arg_ptr(2, rope_c_.p);
    kqkr_.arg_ptr(3, rope_s_.p);
    kqkr_.arg_i32(4, S.qkv_n);
    kqkr_.arg_i32(5, S.di);
    kqkr_.arg_i32(6, dh);
    kqkr_.arg_i32(7, h3_rope_dim_);
    kqkr_.arg_i32(8, S.t0[c]);
    kqkr_.arg_i32(9, S.H);
    kqkr_.arg_f32(10, 1e-5f);
    launch(*card, kqkr_, (uint32_t)tpc, (uint32_t)(2 * S.H));
    sync_after("qk_rope", t0);
    cnt.qk_ms += now_ms() - t0;
}

void CardRun::gemm_qkv(void *in) {
    if (getenv("RT_TRACE")) logf("[c%d] gemm_qkv start", c);
    const Shapes &S = s();
    if (!in) in = x_.p;

    const int tpc = S.tpc[c], chunk = cfg().chunk;
    double t0 = now_ms();
    for (int row = 0; row < tpc; row += chunk) {
        int m = std::min(chunk, tpc - row);
        double tc = now_ms();
        if (getenv("RT_TRACE")) logf("[c%d] gemm_qkv row %d M %d call", c, row, m);
        void *cdst = gemm_dst_bf16() ? (void *)(qkv_.as<uint8_t>() + size_t(row) * S.qkv_n * 2)
                                     : qkv_c_.p;
        gemm_.run((uint8_t *)in + size_t(row) * S.d * 2, w_active().p, cdst, m, S.d, S.qkv_n, -1,
                real_ ? sh->real_w->hrep[0] : 0);
        if (getenv("RT_TRACE")) logf("[c%d] gemm_qkv row %d returned", c, row);
        double tg = now_ms();
        if (!gemm_dst_bf16())
            cast(qkv_.as<uint8_t>() + size_t(row) * S.qkv_n * 2, qkv_c_.p,
                    size_t(m) * S.qkv_n);
        double tcc = now_ms();
        // qkv_c_ is one chunk deep and reused by the next GEMM, so the cast has
        // to drain before the next chunk starts (deferring it reads chunk 5's
        // data - measured, not a theory)
        submit_wait(*card);
        double tw = now_ms();
        cnt.qkv_ms += tw - tc;
        if (row == 0) {
            if (!gemm_dst_bf16()) dbgf32("qkv_c", qkv_c_.p, 4096);
            dbgbf("qkv", qkv_.p, 4096);
        }
        if (getenv("RT_DEBUG_GEMM"))
            logf("[c%d] qkv row=%d: gemm %.2f cast-app %.2f submit+wait %.2f", c, row, tg - tc,
                    tcc - tg, tw - tcc);
        sh->trace.add("gemm_qkv", tc, now_ms());
    }
    if (real_)
        real_qk_rope(rd->cur_layer, &rope_c_, &rope_s_,
                rd->qkw_lay.as<float>() + size_t(rd->cur_layer) * 2 * S.dh, S.t0[c]);
    else if (h3_)
        qk_norm_rope();
    (void)t0;
}

uint32_t CardRun::qkv_h(int layer, int tensor) const {
    if (qkv_fixed_h_ > 0) return uint32_t(qkv_fixed_h_);
    if (layer >= 0 && layer < 50 && tensor >= 0 && tensor < 3)
        return kQkvHTable[layer][tensor];
    return 59u;
}

// Compress one destination's contiguous raw QKV region into the free tail of
// send_dev, then D2H payload+sidecar.  The raw region stays untouched until the
// copy finishes, so an escape overflow can fall back to raw without re-packing.
// The sidecar index is a device-side atomic; only the decoded plane is expected
// to be deterministic (the sidecar order itself is not).
void CardRun::qkv_comp_send_dest(int layer, int d) {
    const Shapes &S = s();
    const A2A &a = *sh->a2a;
    if (layer < 0 || layer >= Shared::kQkvMetaLayers)
        die("QKV cinfba: layer %d outside the %d metadata slots", layer,
                Shared::kQkvMetaLayers);
    const size_t raw_off = a.qkv_off[c][d][0];
    const size_t raw_bytes = a.qkv_dbytes[c][d];
    if (!raw_bytes) return;
    const size_t qsz = size_t(S.tpc[c]) * 256;
    const uint32_t rpt = (uint32_t)(qsz / 16);
    const size_t nrec = raw_bytes / 16;
    const size_t payload = 12 * nrec;
    const size_t slack_off = a.qkv_bytes[c];
    const size_t slack = S.a_q_send > slack_off ? S.a_q_send - slack_off : 0;
    const size_t host_free = raw_bytes > payload ? raw_bytes - payload : 0;
    const size_t slack_free = slack > payload ? slack - payload : 0;
    const size_t max_side = std::min(host_free, slack_free);
    const uint32_t side_cap = (uint32_t)(max_side / 16);
    uint8_t *snd = send_dev_.as<uint8_t>();
    uint8_t *host = sh->host_send[c]->as<uint8_t>();
    uint32_t meta = 0xFFFFFFFFu;
    bool ran = false;
    double te = now_ms();
    if (payload <= slack && payload <= raw_bytes && nrec <= 0xFFFFFF00u) {
        uint8_t *temp = snd + slack_off;
        const uint32_t Hq = qkv_h(layer, 0), Hk = qkv_h(layer, 1), Hv = qkv_h(layer, 2);
        fill_zero(*card, qkv_cnt_.p, 4);
        dev_barrier(*card);
        kqkv_enc_.group_size(256);
        kqkv_enc_.arg_ptr(0, (void *)(snd + raw_off));
        kqkv_enc_.arg_ptr(1, temp);
        kqkv_enc_.arg_ptr(2, temp + payload);
        kqkv_enc_.arg_ptr(3, qkv_cnt_.p);
        kqkv_enc_.arg_u32(4, (uint32_t)nrec);
        kqkv_enc_.arg_u32(5, rpt);
        kqkv_enc_.arg_u32(6, Hq);
        kqkv_enc_.arg_u32(7, Hk);
        kqkv_enc_.arg_u32(8, Hv);
        kqkv_enc_.arg_u32(9, side_cap);
        launch(*card, kqkv_enc_, (uint32_t)((nrec + 255) / 256));
        copy_d2h(*card, qkv_cnt_h_.p, qkv_cnt_.p, 4);
        submit_wait(*card);
        ran = true;
        cnt.qkv_enc_ms += now_ms() - te;
        const uint32_t esc = *qkv_cnt_h_.as<uint32_t>();
        if (esc <= side_cap) {
            copy_d2h(*card, host + raw_off, temp, payload + size_t(esc) * 16);
            submit_wait(*card);
            meta = esc;
            cnt.qkv_tx_raw += raw_bytes;
            cnt.qkv_tx_payload += payload;
            cnt.qkv_tx_side += size_t(esc) * 16;
            cnt.qkv_esc += esc;
            cnt.a2a_tx += payload + size_t(esc) * 16;
        }
    }
    if (!ran || meta == 0xFFFFFFFFu) {
        // Capacity exceeded (or this layer/config has no compressing shape):
        // the raw source is still in place, so send the ordinary stream.
        copy_d2h(*card, host + raw_off, snd + raw_off, raw_bytes);
        submit_wait(*card);
        meta = 0xFFFFFFFFu;
        cnt.qkv_tx_raw += raw_bytes;
        cnt.qkv_raw_fallback++;
        cnt.a2a_tx += raw_bytes;
    }
    sh->qkv_meta[layer][c][d] = meta;
}

void CardRun::pack_a2a() {
    if (getenv("RT_TRACE")) logf("[c%d] pack_a2a start", c);
    const Shapes &S = s();
    const int tpc = S.tpc[c], hpc = S.heads_c[c];
    const int P = S.P;
    double t0 = now_ms();
    uint8_t *snd = send_dev_.as<uint8_t>();
    const size_t q_words = size_t(tpc / 64) * 4096;
    const size_t k_words = size_t(tpc / 32) * 2048;
    for (int d = 0; d < P; ++d) {
        for (int hl = 0; hl < S.heads_c[d]; ++hl) {
            const int h = S.head_of[d][hl];
            uint8_t *qb, *kb, *vb;
            int tb_q = 0, tb_kv = 0;
            if (d == c) {
                qb = q_planes_.as<uint8_t>() + size_t(hl) * S.q_plane;
                kb = k_planes_.as<uint8_t>() + size_t(hl) * S.kv_plane;
                vb = v_planes_.as<uint8_t>() + size_t(hl) * S.kv_plane;
                tb_q = S.t0[c] / 64;
                tb_kv = S.t0[c] / 32;
            } else {
                qb = snd + sh->a2a->qkv_off[c][d][hl];
                kb = qb + size_t(tpc) * 256;
                vb = kb + size_t(tpc) * 256;
            }
            kq_.group_size(256);
            kq_.arg_ptr(0, qkv_.p);
            kq_.arg_i32(1, S.qkv_n);
            kq_.arg_i32(2, h * S.dh);
            kq_.arg_ptr(3, qb);
            kq_.arg_i32(4, tb_q);
            kq_.arg_u32(5, (uint32_t)q_words);
            launch(*card, kq_, (uint32_t)((q_words + 255) / 256));

            kk_.group_size(256);
            kk_.arg_ptr(0, qkv_.p);
            kk_.arg_i32(1, S.qkv_n);
            kk_.arg_i32(2, S.di + h * S.dh);
            kk_.arg_ptr(3, kb);
            kk_.arg_i32(4, tb_kv);
            kk_.arg_u32(5, (uint32_t)k_words);
            launch(*card, kk_, (uint32_t)((k_words + 255) / 256));

            kv_.group_size(256);
            kv_.arg_ptr(0, qkv_.p);
            kv_.arg_i32(1, S.qkv_n);
            kv_.arg_i32(2, 2 * S.di + h * S.dh);
            kv_.arg_ptr(3, vb);
            kv_.arg_i32(4, tb_kv);
            kv_.arg_u32(5, (uint32_t)k_words);
            launch(*card, kv_, (uint32_t)((k_words + 255) / 256));
        }
    }
    (void)hpc;
    if (getenv("RT_TRACE")) logf("[c%d] pack_a2a appended", c);
    sync_after("pack_a2a", t0);
    if (getenv("RT_TRACE")) logf("[c%d] pack_a2a done", c);
    cnt.pack_ms += now_ms() - t0;
}

void CardRun::d2h_qkv(int layer) {
    const Shapes &S = s();
    double t0 = now_ms();
    const bool comp = qkv_comp_ && layer >= 0 && layer < Shared::kQkvMetaLayers;
    if (comp) {
        for (int d = 0; d < S.P; ++d) {
            if (d == c) continue;
            qkv_comp_send_dest(layer, d);
        }
        if (hist_enabled_) submit_wait(*card);
        double t1 = now_ms();
        sh->trace.add("d2h_qkv", t0, t1);
        cnt.d2h_ms += t1 - t0;
        return;
    }
    uint8_t *snd = send_dev_.as<uint8_t>();
    uint8_t *host = sh->host_send[c]->as<uint8_t>();
    size_t bytes = 0;
    for (int d = 0; d < S.P; ++d) {
        if (d == c) continue;
        size_t b = sh->a2a->qkv_dbytes[c][d];
        copy_d2h(*card, host + sh->a2a->qkv_off[c][d][0], snd + sh->a2a->qkv_off[c][d][0], b);
        bytes += b;
    }
    cnt.a2a_tx += bytes;
    sync_after("d2h_qkv", t0);
    cnt.d2h_ms += now_ms() - t0;
}

void CardRun::h2d_qkv(int layer) {
    const Shapes &S = s();
    const int tpc = S.tpc[c], hpc = S.heads_c[c];
    double t0 = now_ms();
    const bool comp = qkv_comp_ && layer >= 0 && layer < Shared::kQkvMetaLayers;
    if (!comp) {
        size_t bytes = 0;
        for (int src = 0; src < S.P; ++src) {
            if (src == c) continue;
            const uint8_t *peer = sh->host_send[src]->as<uint8_t>();
            for (int hl = 0; hl < hpc; ++hl) {
                size_t off = sh->a2a->qkv_off[src][c][hl];
                size_t qsz = size_t(S.tpc[src]) * 256;
                uint8_t *qd = q_planes_.as<uint8_t>() + size_t(hl) * S.q_plane +
                              size_t(S.t0[src] / 64) * 16384;
                uint8_t *kd = k_planes_.as<uint8_t>() + size_t(hl) * S.kv_plane +
                              size_t(S.t0[src] / 32) * 8192;
                uint8_t *vd = v_planes_.as<uint8_t>() + size_t(hl) * S.kv_plane +
                              size_t(S.t0[src] / 32) * 8192;
                copy_h2d(*card, qd, peer + off, qsz);
                copy_h2d(*card, kd, peer + off + qsz, qsz);
                copy_h2d(*card, vd, peer + off + 2 * qsz, qsz);
                bytes += 3 * qsz;
            }
        }
        cnt.a2a_rx += bytes;
        sync_after("h2d_qkv", t0);
        cnt.h2d_ms += now_ms() - t0;
        (void)tpc;
        return;
    }

    struct SrcJob {
        int src = 0;
        size_t raw_off = 0, raw_bytes = 0, payload = 0, side = 0;
        uint32_t esc = 0xFFFFFFFFu, rpt = 0;
        bool compressed = false;
        uint8_t *base = nullptr;
    };
    SrcJob jobs[16];
    int nj = 0;
    size_t need = 0;
    for (int src = 0; src < S.P; ++src) {
        if (src == c) continue;
        SrcJob &j = jobs[nj++];
        j.src = src;
        j.raw_off = sh->a2a->qkv_off[src][c][0];
        j.raw_bytes = sh->a2a->qkv_dbytes[src][c];
        j.esc = sh->qkv_meta[layer][src][c];
        j.rpt = (uint32_t)(size_t(S.tpc[src]) * 256 / 16);
        j.payload = 12 * (j.raw_bytes / 16);
        j.compressed = j.esc != 0xFFFFFFFFu;
        j.side = j.compressed ? size_t(j.esc) * 16 : 0;
        if (j.compressed) {
            if (j.payload + j.side > j.raw_bytes)
                die("QKV cinfba: source %d -> card %d metadata %u overflows the raw slot",
                        src, c, j.esc);
            need += j.payload + j.side;
        }
    }
    if (need > send_dev_.bytes)
        die("QKV cinfba: receiver staging %zu B exceeds send_dev %zu B", need, send_dev_.bytes);

    bool any_copy = false;
    size_t temp_off = 0;
    for (int k = 0; k < nj; ++k) {
        SrcJob &j = jobs[k];
        const uint8_t *peer = sh->host_send[j.src]->as<uint8_t>();
        cnt.qkv_rx_raw += j.raw_bytes;
        if (!j.compressed) {
            // Sender capacity low enough to keep this stream raw.
            const uint8_t *raw = peer + j.raw_off;
            const size_t qsz = size_t(S.tpc[j.src]) * 256;
            for (int hl = 0; hl < hpc; ++hl) {
                size_t off = sh->a2a->qkv_off[j.src][c][hl];
                uint8_t *qd = q_planes_.as<uint8_t>() + size_t(hl) * S.q_plane +
                              size_t(S.t0[j.src] / 64) * 16384;
                uint8_t *kd = k_planes_.as<uint8_t>() + size_t(hl) * S.kv_plane +
                              size_t(S.t0[j.src] / 32) * 8192;
                uint8_t *vd = v_planes_.as<uint8_t>() + size_t(hl) * S.kv_plane +
                              size_t(S.t0[j.src] / 32) * 8192;
                copy_h2d(*card, qd, raw + (off - j.raw_off), qsz);
                copy_h2d(*card, kd, raw + (off - j.raw_off) + qsz, qsz);
                copy_h2d(*card, vd, raw + (off - j.raw_off) + 2 * qsz, qsz);
                any_copy = true;
            }
            cnt.a2a_rx += j.raw_bytes;
            continue;
        }
        j.base = send_dev_.as<uint8_t>() + temp_off;
        copy_h2d(*card, j.base, peer + j.raw_off, j.payload + j.side);
        temp_off += (j.payload + j.side + 15) & ~size_t(15);
        cnt.qkv_rx_payload += j.payload;
        cnt.qkv_rx_side += j.side;
        cnt.a2a_rx += j.payload + j.side;
        any_copy = true;
    }
    if (any_copy) submit_wait(*card);

    const uint32_t Hq = qkv_h(layer, 0), Hk = qkv_h(layer, 1), Hv = qkv_h(layer, 2);
    bool any_dec = false;
    double td = now_ms();
    for (int k = 0; k < nj; ++k) {
        SrcJob &j = jobs[k];
        if (!j.compressed) continue;
        kqkv_dec_.group_size(256);
        kqkv_dec_.arg_ptr(0, j.base);
        kqkv_dec_.arg_ptr(1, j.base + j.payload);
        kqkv_dec_.arg_ptr(2, q_planes_.p);
        kqkv_dec_.arg_ptr(3, k_planes_.p);
        kqkv_dec_.arg_ptr(4, v_planes_.p);
        kqkv_dec_.arg_u32(5, j.rpt);
        kqkv_dec_.arg_u32(6, (uint32_t)S.t0[j.src]);
        kqkv_dec_.arg_u32(7, (uint32_t)S.q_plane);
        kqkv_dec_.arg_u32(8, (uint32_t)S.kv_plane);
        kqkv_dec_.arg_u32(9, Hq);
        kqkv_dec_.arg_u32(10, Hk);
        kqkv_dec_.arg_u32(11, Hv);
        launch(*card, kqkv_dec_, (uint32_t)((j.rpt + 255) / 256), (uint32_t)(3 * hpc));
        any_dec = true;
    }
    if (any_dec) {
        submit_wait(*card);
        cnt.qkv_dec_ms += now_ms() - td;
    }
    double t1 = now_ms();
    sh->trace.add("h2d_qkv", t0, t1);
    cnt.h2d_ms += t1 - t0;
    (void)tpc;
}

// RT_NO_O_OVERLAP=1 restores the serial order (all combines, then all O d2h).
bool CardRun::o_overlap() const {
    static int m = -1;
    if (m < 0) m = getenv("RT_NO_O_OVERLAP") ? 0 : 1;
    return m != 0 && s().P > 1;
}

static bool attn_barrier() {
    static int m = -1;
    if (m < 0) {
        const char *e = std::getenv("RT_ATTN_BARRIER");
        m = e ? std::atoi(e) : 1;
    }
    return m != 0;
}

static const char *chain_scheme_name(bool chain) { return chain ? "chain" : "whole"; }

void CardRun::attention(int pad_keys, int blocks_in, int tiles_in) {
    const Shapes &S = s();
    const int hpc = S.heads_c[c];
    const int segs = cfg().attn_segments;
    const int nblocks = blocks_in ? blocks_in : S.max_blocks;
    const int ntiles = tiles_in ? tiles_in : S.max_tiles;
    // The kernel wraps its tile counter with `tile & mask`, so the mask has to be a
    // power-of-two-minus-one >= the segment length.  A segment length that is *not* a
    // power of two is fine with such a covering mask, because the counter stays in
    // [0, seg_tiles-1] and the wrap never fires (this is what lets the packed sequence
    // be padded to 128 rows instead of a power of two: 1908 tiles = 4 x 477, mask 511;
    // see TODO_07_attn_tile_dispatch.md).
    auto covering_mask = [](int n) {
        int m = 1;
        while (m < n) m <<= 1;
        return m - 1;
    };
    const int mask_k = covering_mask(ntiles / segs);
    // Scheme A (split) is the default: the segments are independent partials
    // reduced by attn_combine, so they need no ordering and overlap freely.
    // RT_ATTN_SCHEME=chain selects the old checkpointed chain for A/B.
    const char *sch = std::getenv("RT_ATTN_SCHEME");
    const bool chain = sch && !std::strcmp(sch, "chain");
    // RT_ATTN_FORCE_SPLIT=1 routes even segments==1 through split+combine: the
    // ABI self-test (combine of SLOTS slots 0..segments-1 must reproduce `whole`).
    const bool force_split = std::getenv("RT_ATTN_FORCE_SPLIT") != nullptr;
    const bool split = !chain && (segs > 1 || force_split);
    double t0 = now_ms();

    auto head = [&](int hl, int slot_base) {
        AttnHead h;
        h.q = q_planes_.as<uint8_t>() + size_t(hl) * S.q_plane;
        h.k = k_planes_.as<uint8_t>() + size_t(hl) * S.kv_plane;
        h.v = v_planes_.as<uint8_t>() + size_t(hl) * S.kv_plane;
        h.o = o_planes_.as<uint8_t>() + size_t(hl) * S.o_plane;
        // ping-pong two slot sets (Shapes::attn_slots = 2 * segments) so the
        // combine of head hl can share a wave with the partials of head hl+1
        h.state = attn_state_.as<uint8_t>() + size_t(slot_base) * S.attn_state;
        h.ml = attn_ml_.as<uint8_t>() + size_t(slot_base) * S.attn_ml;
        h.den = attn_den_.as<uint8_t>() + size_t(slot_base) * S.attn_den;
        return h;
    };

    // `whole` and `chain` have no way to subtract padded keys - the kernel's `den`/
    // combine path is what carries `pad_keys` - and with 17 padded rows the real path
    // is off by ~24 % (they contribute exp2(0 - M) each, which is not small).  The
    // split scheme is the only exact one; refuse instead of returning wrong numbers.
    if (!split && pad_keys)
        die("attention: %s has no pad-key correction (%d padded keys would skew it by ~25%%); "
            "use the split scheme (--attn-segments %d)", chain_scheme_name(chain), pad_keys,
                std::max(2, segs));
    if (segs <= 1 && !force_split) {
        for (int hl = 0; hl < hpc; ++hl) attn_.whole(*card, head(hl, 0), nblocks, ntiles);
    } else if (chain) {
        for (int hl = 0; hl < hpc; ++hl)
            attn_.chain(*card, head(hl, 0), nblocks, ntiles, segs, hl + 1 < hpc);
    } else {
        const int seg_tiles = ntiles / segs;
        if (seg_tiles * segs != ntiles) die("attention: %d tiles do not split into %d segments",
                ntiles, segs);
        auto partials = [&](int hl) {
            AttnHead h = head(hl, (hl & 1) * segs);
            for (int seg = 0; seg < segs; ++seg)
                attn_.split_partial(*card, h, nblocks, seg_tiles, seg * seg_tiles, seg, mask_k);
        };
        // RT_ATTN_BARRIER=0 drops the per-head drains (A/B only: without them
        // partials(hl+2) can overwrite the slots combine(hl) is still reading)
        const bool bar = attn_barrier();
        const bool oov = o_overlap();
        if (oov) {
            // Two heads per round: combine(hl),combine(hl+1) read the two slot
            // sets; the O d2h of that pair is issued right after them and runs
            // on the copy engine while the next pair's partials (compute) run.
            // The d2h is host-bound (10.4 ms/layer over 112 MB) and the partials
            // are XMX-bound, so they share almost nothing.
            partials(0);
            if (hpc > 1) partials(1);
            if (bar) dev_barrier(*card);
            for (int hl = 0; hl < hpc; hl += 2) {
                attn_.split_combine(*card, head(hl, (hl & 1) * segs), nblocks, segs, pad_keys);
                if (hl + 1 < hpc)
                    attn_.split_combine(*card, head(hl + 1, ((hl + 1) & 1) * segs), nblocks,
                            segs, pad_keys);
                if (bar) dev_barrier(*card);   // o_planes of this pair final, slots free
                o_d2h_head(hl);
                if (hl + 1 < hpc) o_d2h_head(hl + 1);
                if (hl + 2 < hpc) partials(hl + 2);
                if (hl + 3 < hpc) partials(hl + 3);
                if (hl + 2 < hpc && bar) dev_barrier(*card);
            }
        } else {
            partials(0);
            if (bar) dev_barrier(*card);
            for (int hl = 0; hl < hpc; ++hl) {
                // next head's partials are independent of this head's combine
                if (hl + 1 < hpc) partials(hl + 1);
                attn_.split_combine(*card, head(hl, (hl & 1) * segs), nblocks, segs, pad_keys);
                if (hl + 1 < hpc && bar) dev_barrier(*card);
            }
        }
    }
    (void)split;
    sync_after("attn", t0);
    cnt.attn_ms += now_ms() - t0;
    if (cfg().dump_inter) dump_o(cfg().out);
}

// Send one head's O-plane slices to every other card.  Same copies as the
// a2a_o() loop, but grouped by head so they can be issued while the next
// heads' combine kernels run (see attention()).
void CardRun::o_d2h_head(int hl) {
    const Shapes &S = s();
    const uint8_t *op = o_planes_.as<uint8_t>() + size_t(hl) * S.o_plane;
    uint8_t *host = sh->host_send[c]->as<uint8_t>();
    size_t tx = 0;
    for (int d = 0; d < S.P; ++d) {
        if (d == c) continue;
        size_t b = size_t(S.tpc[d]) * 256;
        copy_d2h_nb(*card, host + sh->a2a->o_off[c][d][hl], op + size_t(S.t0[d] / 64) * 16384, b);
        tx += b;
    }
    cnt.a2a_tx += tx;
}

void CardRun::a2a_o() {
    const Shapes &S = s();
    const int tpc = S.tpc[c], hpc = S.heads_c[c];
    double t0 = now_ms();
    const uint8_t *op = o_planes_.as<uint8_t>();
    uint8_t *host = sh->host_send[c]->as<uint8_t>();
    size_t tx = 0;
    for (int d = 0; d < S.P; ++d) {
        if (d == c) {
            for (int hl = 0; hl < hpc; ++hl) {
                int h = S.head_of[c][hl];
                copy_d2d(*card, o_recv_.as<uint8_t>() + size_t(h) * tpc * S.dh * 2,
                        op + size_t(hl) * S.o_plane + size_t(S.t0[c] / 64) * 16384,
                        size_t(tpc) * 256);
            }
        } else if (!o_overlap()) {
            for (int hl = 0; hl < hpc; ++hl) {
                size_t dst = sh->a2a->o_off[c][d][hl];
                size_t b = size_t(S.tpc[d]) * 256;
                copy_d2h(*card, host + dst,
                        op + size_t(hl) * S.o_plane + size_t(S.t0[d] / 64) * 16384, b);
                tx += b;
            }
        }
    }
    cnt.a2a_tx += tx;
    sync_after("d2h_o", t0);
    cnt.d2ho_ms += now_ms() - t0;

    double tw = now_ms();
    sh->bar_o->wait(S.P);
    cnt.waito_ms += now_ms() - tw;
    sh->trace.add("wait_o", tw, now_ms());

    double t1 = now_ms();
    size_t rx = 0;
    for (int src = 0; src < S.P; ++src) {
        if (src == c) continue;
        const uint8_t *peer = sh->host_send[src]->as<uint8_t>();
        for (int hl = 0; hl < S.heads_c[src]; ++hl) {
            int h = S.head_of[src][hl];
            copy_h2d(*card, o_recv_.as<uint8_t>() + size_t(h) * tpc * S.dh * 2,
                    peer + sh->a2a->o_off[src][c][hl], size_t(tpc) * 256);
            rx += size_t(tpc) * 256;
        }
    }
    cnt.a2a_rx += rx;
    // head-major O -> token-major A operand
    kunshard_.group_size(128);
    kunshard_.arg_ptr(0, o_recv_.p);
    kunshard_.arg_ptr(1, o_tok_.p);
    kunshard_.arg_i32(2, tpc);
    kunshard_.arg_i32(3, S.H);
    kunshard_.arg_i32(4, S.dh);
    launch(*card, kunshard_, (uint32_t)((S.di / 8 + 127) / 128), (uint32_t)tpc);
    sync_after("h2d_o", t1);
    if (cfg().dump_inter)
        dump_bf16(fmt("%s/otok_c%d.bin", cfg().out.c_str(), c), o_tok_.p, size_t(tpc) * S.di * 2);
    cnt.h2do_ms += now_ms() - t1;
    dbgbf("o_tok", o_tok_.p, 4096);
}

void CardRun::out_proj() {
    const Shapes &S = s();
    const int tpc = S.tpc[c];
    double t0 = now_ms();
    gemm_.run(o_tok_.p, w_active().as<uint8_t>() + sh->w->layout.off_out,
            gemm_dst_bf16() ? (void *)y_.p : out_c_.p, tpc, S.di, S.d, -1,
            real_ ? sh->real_w->hrep[1] : 0);
    double t1 = now_ms();
    if (!gemm_dst_bf16()) cast(y_.p, out_c_.p, size_t(tpc) * S.d);
    double t2 = now_ms();
    submit_wait(*card);
    double t3 = now_ms();
    sh->trace.add("out", t1, t3);
    if (getenv("RT_DEBUG_GEMM"))
        logf("[c%d] out: gemm %.2f, cast-append %.2f, submit+wait %.2f", c, t1 - t0, t2 - t1, t3 - t2);
    cnt.out_ms += t3 - t0;
    dbgbf("out_y", y_.p, 4096);
    if (cfg().dump_inter)
        dump_bf16(fmt("%s/outy_c%d.bin", cfg().out.c_str(), c), y_.p, size_t(tpc) * S.d * 2);
}

void CardRun::ffn(void *in, void *out, int nrows) {
    const Shapes &S = s();
    const int tpc = S.tpc[c], chunk = cfg().chunk;
    if (!nrows) nrows = tpc;
    if (!in) in = y_.p;
    if (!out) out = y_.p;
    double t0 = now_ms();
    const uint8_t *wo = w_active().as<uint8_t>() + sh->w->layout.off_ff;
    const uint8_t *wd = w_active().as<uint8_t>() + sh->w->layout.off_down;
    for (int row = 0; row < nrows; row += chunk) {
        int m = std::min(chunk, nrows - row);
        gemm_.run((uint8_t *)in + size_t(row) * S.d * 2, (void *)wo, ff_c_.p, m, S.d, S.ff_n, -1,
                real_ ? sh->real_w->hrep[2] : 0);
        double t1 = now_ms();
        if (getenv("RT_DEBUG_GEMM"))
            logf("[c%d] ff gate/up M=%d: %.2f ms", c, m, gemm_.last_ms());
        if (row == 0 && !gemm_dst_bf16()) dbgf32("ff_c", ff_c_.p, 4096);
        // silu_mul is 8 values/work-item, silu_mul_b is one: the grid differs (it
        // used to be sized for the 8-wide kernel in both cases, so the bf16 path
        // only computed 1/8 of the row)
        const bool sb16 = gemm_dst_bf16();
        Kernel &silu = sb16 ? ksilu_b_ : ksilu_;
        const uint32_t gx = sb16 ? (uint32_t)((S.F + 255) / 256)
                                 : (uint32_t)((S.F + 8 * 255) / (8 * 256));
        silu.group_size(256, 1);
        silu.arg_ptr(0, ff_c_.p);
        silu.arg_ptr(1, silu_.p);
        silu.arg_i32(2, S.F);
        launch(*card, silu, gx, (uint32_t)m);
        sync_after("silu", t1);
        gemm_.run(silu_.p, (void *)wd,
                gemm_dst_bf16() ? (void *)((uint8_t *)out + size_t(row) * S.d * 2) : down_c_.p,
                m, S.F, S.d, -1, real_ ? sh->real_w->hrep[3] : 0);
        double t2 = now_ms();
        if (getenv("RT_DEBUG_GEMM"))
            logf("[c%d] ff down M=%d: %.2f ms", c, m, gemm_.last_ms());
        if (!gemm_dst_bf16())
            cast((uint8_t *)out + size_t(row) * S.d * 2, down_c_.p, size_t(m) * S.d);
        // down_c_ is reused by the next chunk's gate/up output
        sync_after("down", t2);
        if (row == 0) {
            if (!gemm_dst_bf16()) dbgf32("down_c", down_c_.p, 4096);
            dbgbf("ffn_y", y_.p, 4096);
        }
    }
    cnt.ffn_ms += now_ms() - t0;
    if (cfg().dump_inter)
        dump_bf16(fmt("%s/ffny_c%d.bin", cfg().out.c_str(), c), out, size_t(nrows) * S.d * 2);
}

void CardRun::layer(int l) {
    double t0 = now_ms();
    if (!cfg().overlap_fetch) fetch_weights(l);
    // H3 block, first half: t = rmsnorm(x)*(1+scale_msa)+shift_msa, then QKV on t.
    // The normed tensor goes to o_tok_, which is free until unshard_o() later.
    if (h3_) {
        norm_ada(o_tok_, x_, 0);
        gemm_qkv(o_tok_.p);
    } else {
        gemm_qkv();
    }
    if (cfg().overlap_fetch && getenv("RT_PREFETCH_AFTER_QKV")) prefetch_into(l + 1, 1 - w_buf_);
    if (cfg().overlap_fetch && !getenv("RT_PREFETCH_AFTER_QKV")) prefetch_into(l + 1, 1 - w_buf_);
    pack_a2a();
    d2h_qkv(l);
    double tw = now_ms();
    sh->bar_qkv->wait(s().P);
    cnt.wait_ms += now_ms() - tw;
    sh->trace.add("wait_qkv", tw, now_ms());
    h2d_qkv(l);
    // Refill the pinned ring for layer l+1 now: buffer (l+1)&1 has been free
    // since this layer's fetch, and attention is the one long phase with no
    // host traffic, so the CPU copy does not steal bandwidth from the GPU's
    // d2h/h2d copies (measured: issuing it right after the fetch costs
    // +10 ms qkv and +8 ms h2d, and gives the 8-layer point 501 ms instead of
    // 476 ms).
    if (stage_.enabled()) stage_.request(l + 1);
    attention();
    a2a_o();
    out_proj();                       // y_ = attn_out
    if (h3_) {
        // x = x + gate_msa * attn_out, then t = rmsnorm(x)*(1+scale_mlp)+shift_mlp
        res_gate(x_, y_, 0);
        norm_ada(o_tok_, x_, 1);
        ffn(o_tok_.p, o_tok_.p);      // in place: each chunk's A is read before
                                      // its own down output overwrites it
        // h = h + gate_mlp*ffn_out, in place on x_ (the post-attention state);
        // the swap at the end of the layer makes it the next layer's input
        res_gate(x_, o_tok_, 1);
    } else {
        ffn();
    }
    if (cfg().overlap_fetch) {
        wait_prefetch();
        w_buf_ ^= 1;
    }
    // The classic path writes its output into y_ (out_proj -> ffn), so the swap
    // makes x_ the layer output.  The H3-block path keeps the residual stream in
    // x_ and must NOT swap: swapping moved the result into y_ while
    // download_output() (and the next layer) read x_, which silently fed the
    // next layer the previous attention output.  Found while writing the
    // real-input path; the P=1 vs P=3 comparison cannot see it because both
    // sides do it.
    if (!h3_) std::swap(x_, y_);
    cnt.layers++;
    cnt.total_ms += now_ms() - t0;
    (void)l;
}

// dump the Q/K/V planes (one file per global head) for the A2A cross-check
void CardRun::dump_bf16(const std::string &path, const void *dev, size_t bytes) {
    Buf tb;
    tb.host_alloc(*sh->z, bytes, "dump");
    copy_d2h(*card, tb.p, dev, bytes);
    submit_wait(*card);
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) die("cannot write %s", path.c_str());
    std::fwrite(tb.p, 1, bytes, f);
    std::fclose(f);
}

void CardRun::dump_planes(const std::string &dir, const char *tag) {
    const Shapes &S = s();
    if (std::string(tag) == "planes")
        dump_bf16(fmt("%s/qkv_c%d.bin", dir.c_str(), c), qkv_.p, size_t(S.tpc[c]) * S.qkv_n * 2);
    if (getenv("RT_TRACE")) logf("[c%d] dump_planes %s start", c, tag);
    for (int hl = 0; hl < S.heads_c[c]; ++hl) {
        int h = S.head_of[c][hl];
        std::string base = fmt("%s/%s_c%d_h%02d.bin", dir.c_str(), tag, c, h);
        FILE *f = std::fopen(base.c_str(), "wb");
        if (!f) die("cannot write %s", base.c_str());
        Buf tb;
        tb.host_alloc(*sh->z, S.q_plane + 2 * S.kv_plane, "dump");
        copy_d2h(*card, tb.p, q_planes_.as<uint8_t>() + size_t(hl) * S.q_plane, S.q_plane);
        copy_d2h(*card, tb.as<uint8_t>() + S.q_plane,
                k_planes_.as<uint8_t>() + size_t(hl) * S.kv_plane, S.kv_plane);
        copy_d2h(*card, tb.as<uint8_t>() + S.q_plane + S.kv_plane,
                v_planes_.as<uint8_t>() + size_t(hl) * S.kv_plane, S.kv_plane);
        submit_wait(*card);
        std::fwrite(tb.p, 1, tb.bytes, f);
        std::fclose(f);
        if (getenv("RT_TRACE")) logf("[c%d] dump_planes %s head %d ok", c, tag, h);
    }
}

void CardRun::dump_o(const std::string &dir) {
    const Shapes &S = s();
    for (int hl = 0; hl < S.heads_c[c]; ++hl) {
        int h = S.head_of[c][hl];
        std::string base = fmt("%s/o_c%d_h%02d.bin", dir.c_str(), c, h);
        FILE *f = std::fopen(base.c_str(), "wb");
        if (!f) die("cannot write %s", base.c_str());
        Buf tb;
        tb.host_alloc(*sh->z, S.o_plane, "dump");
        copy_d2h(*card, tb.p, o_planes_.as<uint8_t>() + size_t(hl) * S.o_plane, S.o_plane);
        submit_wait(*card);
        std::fwrite(tb.p, 1, S.o_plane, f);
        std::fclose(f);
    }
}

void CardRun::upload_input() {
    const Shapes &S = s();
    const int tpc = S.tpc[c];
    std::vector<uint16_t> h(size_t(tpc) * S.d);
    for (int t = 0; t < tpc; ++t) {
        Rng rng(uint64_t(cfg().seed) * 1000003u + uint64_t(S.t0[c] + t));
        for (int k = 0; k < S.d; ++k)
            h[size_t(t) * S.d + k] =
                f32_to_bf16((0.5f + rng.uni() * 0.5f) * float(cfg().input_scale));
    }
    if (getenv("RT_TRACE")) logf("[c%d] upload_input ready %.1f MB", c, h.size() * 2 / 1e6);
    copy_h2d(*card, x_.p, h.data(), h.size() * 2);
    submit_wait(*card);
    if (getenv("RT_TRACE")) logf("[c%d] upload_input done", c);
    dbgbf("input_x", x_.p, 4096);
}

void CardRun::download_output(std::vector<uint16_t> &out) {
    const Shapes &S = s();
    const int tpc = S.tpc[c];
    out.resize(size_t(tpc) * S.d);
    copy_d2h(*card, out.data(), x_.p, out.size() * 2);
    submit_wait(*card);
}

void CardRun::run(int steps, int layers, int warmup) {
    if (cfg().overlap_fetch) {
        prefetch_into(0, 0);
        wait_prefetch();
    }
    for (int w = 0; w < warmup; ++w) layer(w);
    cnt = Counters{};
    for (int st = 0; st < steps; ++st)
        for (int l = 0; l < layers; ++l) layer(l);
}
