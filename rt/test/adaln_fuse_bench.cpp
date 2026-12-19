// adaln_fuse_bench.cpp -- TODO_13 GPU cinfba decode + RMSNorm/scale-shift test.
//
// Compares the existing f32-table kernels (rms_ada_rows / res_gate_rows) with
// the cinfba-12 fused kernels (rms_ada_cinfba_rows / res_gate_cinfba_rows) at
// the real H3 shape (d=5376, rows = one P=4 card's T2VA tpc).
//
// The fused norm kernel keeps the original `j=lid; j<d; j+=nt` sum pass (so the
// f32 inverse RMS is the same) and only re-orders the output pass to consume
// one 8-value cinfba record per work item.  The test expects the outputs to be
// bitwise identical; the timings say whether the repeated per-token decode is
// cheaper than the current f32-table upload + read.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "l0.h"
#include "rt.h"

static uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t(u >> 16);
}
static float from_bf16(uint16_t h) { return bits_f32(uint32_t(h) << 16); }

// exact copy of real.cpp's pre-fold cinfba encoder
static bool encode8(const uint16_t *v, int H, uint32_t rec[3], uint32_t side[4]) {
    uint32_t q[8], s[8];
    bool bad = false;
    for (int i = 0; i < 8; ++i) {
        const uint32_t w = v[i];
        s[i] = (w >> 15) & 1u;
        const int E = int((w >> 7) & 0xFFu);
        const int qq = (E >> 1) - H;
        if (qq < 0 || qq > 7) {
            bad = true;
            q[i] = 0;
        } else {
            q[i] = uint32_t(qq);
        }
    }
    const uint32_t lox = (v[0] & 0xFFu) | ((v[2] & 0xFFu) << 8) | ((v[1] & 0xFFu) << 16) |
                         ((v[3] & 0xFFu) << 24);
    const uint32_t loy = (v[4] & 0xFFu) | ((v[6] & 0xFFu) << 8) | ((v[5] & 0xFFu) << 16) |
                         ((v[7] & 0xFFu) << 24);
    static const int hi0_idx[4] = {3, 0, 2, 1};
    static const int hi1_idx[4] = {7, 4, 6, 5};
    static const int hi1w_idx[4] = {5, 7, 4, 6};
    uint32_t code = 0;
    for (int j = 0; j < 4; ++j) {
        const uint32_t b = (s[hi0_idx[j]] << 7) | q[hi0_idx[j]] |
                           ((q[hi1_idx[j]] & 7u) << 4) | (s[hi1w_idx[j]] << 3);
        code |= b << (8 * j);
    }
    if (bad || code == 0xFFFFFFFFu) {
        side[0] = uint32_t(v[0]) | (uint32_t(v[1]) << 16);
        side[1] = uint32_t(v[2]) | (uint32_t(v[3]) << 16);
        side[2] = uint32_t(v[4]) | (uint32_t(v[5]) << 16);
        side[3] = uint32_t(v[6]) | (uint32_t(v[7]) << 16);
        rec[0] = 0;
        rec[1] = 0;
        rec[2] = 0xFFFFFFFFu;
        return true;
    }
    rec[0] = lox;
    rec[1] = loy;
    rec[2] = code;
    return false;
}

struct Comp {
    std::vector<uint16_t> words;   // [TR][d]
    std::vector<uint32_t> rec;     // [TR][R][3]
    std::vector<uint32_t> side;    // [escape][4]
    std::vector<uint8_t> h;        // [TR]
    std::vector<float> f32;        // [TR][d] (only for the baseline table)
};

static void build_comp(Comp &c, int TR, int d, int R, const std::vector<int> &H,
                       const std::vector<int> &zero_row, Rng &rng) {
    c.words.assign(size_t(TR) * d, 0);
    c.h.resize(TR);
    for (int tr = 0; tr < TR; ++tr) {
        c.h[tr] = uint8_t(H[tr]);
        if (zero_row[tr]) continue;
        const int e0 = 2 * H[tr];
        for (int j = 0; j < d; ++j) {
            uint32_t r = rng.next();
            const int E = e0 + int((r >> 1) % 16);
            c.words[size_t(tr) * d + j] =
                    uint16_t(((r & 1u) << 15) | (uint32_t(E) << 7) | ((r >> 8) & 0x7F));
        }
        // force one invalid record and one 0xffffffff sentinel per non-zero table row
        if (R > 2) {
            uint16_t *v = c.words.data() + size_t(tr) * d;
            v[0] = uint16_t((1u << 15) | (0u << 7) | 1u);   // E=0 outside [2H,2H+15]
            uint16_t *s = v + size_t(1) * 8;
            const int Es = 2 * H[tr] + 14;
            for (int k = 0; k < 8; ++k)
                s[k] = uint16_t((1u << 15) | (uint32_t(Es) << 7) | uint32_t(k));
        }
    }
    c.rec.assign(size_t(TR) * R * 3, 0);
    c.side.clear();
    for (int tr = 0; tr < TR; ++tr) {
        for (int r = 0; r < R; ++r) {
            const uint16_t *v = c.words.data() + size_t(tr) * d + size_t(r) * 8;
            uint32_t *rec = c.rec.data() + (size_t(tr) * R + r) * 3;
            uint32_t side[4];
            if (encode8(v, c.h[tr], rec, side)) {
                const uint32_t idx = uint32_t(c.side.size() / 4);
                c.side.insert(c.side.end(), side, side + 4);
                rec[0] = idx;
            }
        }
    }
    c.f32.assign(size_t(TR) * d, 0.0f);
    for (int tr = 0; tr < TR; ++tr)
        for (int j = 0; j < d; ++j)
            c.f32[size_t(tr) * d + j] = from_bf16(c.words[size_t(tr) * d + j]);
}

int main(int argc, char **argv) {
    const int rows = argc > 1 ? std::atoi(argv[1]) : 9440;
    const int d = argc > 2 ? std::atoi(argv[2]) : 5376;
    const int iters = argc > 3 ? std::atoi(argv[3]) : 20;
    const int TR = 6, R = d / 8;
    if (d % 8) return 2;

    Ze z;
    z.init(1);
    Card &c = z.cards[0];
    Module mod;
    mod.load(z, c.dev, "build/kernels/pack_dg2.bin");
    Kernel krms{mod.kernel("rms_ada_rows")};
    Kernel kres{mod.kernel("res_gate_rows")};
    Kernel kfuse{mod.kernel("rms_ada_cinfba_rows")};
    Kernel kresf{mod.kernel("res_gate_cinfba_rows")};
    Kernel krmsv{mod.kernel("rms_ada_vec_rows")};
    Kernel kresv{mod.kernel("res_gate_vec_rows")};
    Kernel kdec{mod.kernel("adaln_decode_layer")};

    Rng rng(1234);
    std::vector<int> Ha(TR), Hb(TR), Hg(TR), zr(TR, 0);
    for (int tr = 0; tr < TR; ++tr) { Ha[tr] = 57; Hb[tr] = 58; Hg[tr] = 56; }
    zr[TR - 1] = 1;
    Ha[TR - 1] = 0; Hb[TR - 1] = 0; Hg[TR - 1] = 0;
    Comp ca, cb, cg;
    build_comp(ca, TR, d, R, Ha, zr, rng);
    build_comp(cb, TR, d, R, Hb, zr, rng);
    build_comp(cg, TR, d, R, Hg, zr, rng);
    std::printf("rows=%d d=%d TR=%d R=%d; escapes a/b/g = %zu/%zu/%zu\n", rows, d, TR, R,
                ca.side.size() / 4, cb.side.size() / 4, cg.side.size() / 4);

    const size_t nd = size_t(rows) * d;
    std::vector<uint16_t> hx(nd), hout(nd), hres(nd), hdelta(nd);
    std::vector<float> hnw(d), hnw2(size_t(2) * d);
    for (int j = 0; j < d; ++j) hnw[j] = 0.5f + rng.uni();
    for (int j = 0; j < d; ++j) {
        hnw2[j] = hnw[j];
        hnw2[d + j] = 0.5f + rng.uni();
    }
    // six-component package for the GPU decode-to-table alternative
    std::vector<Comp> c6(6);
    const int Hpat[6] = {57, 58, 56, 57, 58, 56};
    for (int p = 0; p < 6; ++p) {
        std::vector<int> Hv(TR, Hpat[p]);
        Hv[TR - 1] = 0;
        build_comp(c6[p], TR, d, R, Hv, zr, rng);
    }
    std::vector<uint32_t> rec6, side6;
    std::vector<uint8_t> h6;
    rec6.reserve(size_t(6) * TR * R * 3);
    h6.reserve(size_t(6) * TR);
    for (int p = 0; p < 6; ++p) {
        const uint32_t base = uint32_t(side6.size() / 4);
        for (size_t i = 0; i < c6[p].rec.size(); i += 3)
            if (c6[p].rec[i + 2] == 0xFFFFFFFFu) c6[p].rec[i] += base;
        rec6.insert(rec6.end(), c6[p].rec.begin(), c6[p].rec.end());
        h6.insert(h6.end(), c6[p].h.begin(), c6[p].h.end());
        side6.insert(side6.end(), c6[p].side.begin(), c6[p].side.end());
    }
    std::vector<float> tab6(size_t(6) * TR * d);
    for (int p = 0; p < 6; ++p)
        for (int tr = 0; tr < TR; ++tr)
            for (int j = 0; j < d; ++j) {
                float v = c6[p].f32[size_t(tr) * d + j];
                if (p == 1) v = hnw[j] * (1.0f + v);
                else if (p == 4) v = hnw2[d + j] * (1.0f + v);
                tab6[(size_t(p) * TR + tr) * d + j] = v;
            }
    for (size_t i = 0; i < nd; ++i) {
        hx[i] = to_bf16(2.0f * (rng.uni() - 0.5f));
        hres[i] = to_bf16(2.0f * (rng.uni() - 0.5f));
        hdelta[i] = to_bf16(2.0f * (rng.uni() - 0.5f));
    }
    // folded baseline a = normw * (1 + scale), b = shift
    std::vector<float> ha_f32(size_t(TR) * d), hb_f32(size_t(TR) * d), hg_f32 = cg.f32;
    for (int tr = 0; tr < TR; ++tr)
        for (int j = 0; j < d; ++j) {
            ha_f32[size_t(tr) * d + j] = hnw[j] * (1.0f + ca.f32[size_t(tr) * d + j]);
            hb_f32[size_t(tr) * d + j] = cb.f32[size_t(tr) * d + j];
        }
    std::vector<int16_t> hidx(rows);
    for (int r = 0; r < rows; ++r) hidx[r] = int16_t((r * TR) / rows);

    Buf x, outb, outf, outv, resb, resf, resv, delta, ad, bd, gd, nwd, idxd;
    Buf reca, recb, recg, sa, sb, sg, had, hbd, hgd;
    Buf rec6d, side6d, h6d, nw2d, tab6d;
    x.dev_alloc(z, c.dev, nd * 2, "x");
    outb.dev_alloc(z, c.dev, nd * 2, "outb");
    outf.dev_alloc(z, c.dev, nd * 2, "outf");
    outv.dev_alloc(z, c.dev, nd * 2, "outv");
    resb.dev_alloc(z, c.dev, nd * 2, "resb");
    resf.dev_alloc(z, c.dev, nd * 2, "resf");
    resv.dev_alloc(z, c.dev, nd * 2, "resv");
    delta.dev_alloc(z, c.dev, nd * 2, "delta");
    ad.dev_alloc(z, c.dev, size_t(TR) * d * 4, "a");
    bd.dev_alloc(z, c.dev, size_t(TR) * d * 4, "b");
    gd.dev_alloc(z, c.dev, size_t(TR) * d * 4, "g");
    nwd.dev_alloc(z, c.dev, size_t(d) * 4, "nw");
    idxd.dev_alloc(z, c.dev, size_t(rows) * 2, "idx");
    reca.dev_alloc(z, c.dev, ca.rec.size() * 4, "reca");
    recb.dev_alloc(z, c.dev, cb.rec.size() * 4, "recb");
    recg.dev_alloc(z, c.dev, cg.rec.size() * 4, "recg");
    sa.dev_alloc(z, c.dev, std::max<size_t>(1, ca.side.size()) * 4, "sa");
    sb.dev_alloc(z, c.dev, std::max<size_t>(1, cb.side.size()) * 4, "sb");
    sg.dev_alloc(z, c.dev, std::max<size_t>(1, cg.side.size()) * 4, "sg");
    had.dev_alloc(z, c.dev, size_t(TR), "ha");
    hbd.dev_alloc(z, c.dev, size_t(TR), "hb");
    hgd.dev_alloc(z, c.dev, size_t(TR), "hg");
    rec6d.dev_alloc(z, c.dev, rec6.size() * 4, "rec6");
    side6d.dev_alloc(z, c.dev, std::max<size_t>(1, side6.size()) * 4, "side6");
    h6d.dev_alloc(z, c.dev, h6.size(), "h6");
    nw2d.dev_alloc(z, c.dev, hnw2.size() * 4, "nw2");
    tab6d.dev_alloc(z, c.dev, tab6.size() * 4, "tab6");

    auto up = [&](Buf &b, const void *p, size_t bytes) { copy_h2d(c, b.p, p, bytes); };
    up(x, hx.data(), hx.size() * 2);
    up(resb, hres.data(), hres.size() * 2);
    up(resf, hres.data(), hres.size() * 2);
    up(resv, hres.data(), hres.size() * 2);
    up(delta, hdelta.data(), hdelta.size() * 2);
    up(ad, ha_f32.data(), ha_f32.size() * 4);
    up(bd, hb_f32.data(), hb_f32.size() * 4);
    up(gd, hg_f32.data(), hg_f32.size() * 4);
    up(nwd, hnw.data(), hnw.size() * 4);
    up(idxd, hidx.data(), hidx.size() * 2);
    up(reca, ca.rec.data(), ca.rec.size() * 4);
    up(recb, cb.rec.data(), cb.rec.size() * 4);
    up(recg, cg.rec.data(), cg.rec.size() * 4);
    const uint32_t dummy_side[4] = {0, 0, 0, 0};
    up(sa, ca.side.empty() ? (const void *)dummy_side : (const void *)ca.side.data(),
       std::max<size_t>(1, ca.side.size()) * 4);
    up(sb, cb.side.empty() ? (const void *)dummy_side : (const void *)cb.side.data(),
       std::max<size_t>(1, cb.side.size()) * 4);
    up(sg, cg.side.empty() ? (const void *)dummy_side : (const void *)cg.side.data(),
       std::max<size_t>(1, cg.side.size()) * 4);
    up(had, ca.h.data(), ca.h.size());
    up(hbd, cb.h.data(), cb.h.size());
    up(hgd, cg.h.data(), cg.h.size());
    up(rec6d, rec6.data(), rec6.size() * 4);
    up(side6d, side6.empty() ? (const void *)dummy_side : (const void *)side6.data(),
       std::max<size_t>(1, side6.size()) * 4);
    up(h6d, h6.data(), h6.size());
    up(nw2d, hnw2.data(), hnw2.size() * 4);
    submit_wait(c);

    auto run_norm_base = [&]() {
        krms.group_size(256);
        krms.arg_ptr(0, x.p);
        krms.arg_ptr(1, ad.p);
        krms.arg_ptr(2, bd.p);
        krms.arg_ptr(3, idxd.p);
        krms.arg_ptr(4, outb.p);
        krms.arg_i32(5, d);
        krms.arg_f32(6, 1e-5f);
        launch(c, krms, uint32_t(rows));
    };
    auto run_norm_fuse = [&]() {
        kfuse.group_size(256);
        kfuse.arg_ptr(0, x.p);
        kfuse.arg_ptr(1, reca.p);
        kfuse.arg_ptr(2, recb.p);
        kfuse.arg_ptr(3, sa.p);
        kfuse.arg_ptr(4, sb.p);
        kfuse.arg_ptr(5, had.p);
        kfuse.arg_ptr(6, hbd.p);
        kfuse.arg_ptr(7, nwd.p);
        kfuse.arg_ptr(8, idxd.p);
        kfuse.arg_ptr(9, outf.p);
        kfuse.arg_i32(10, d);
        kfuse.arg_f32(11, 1e-5f);
        kfuse.arg_u32(12, uint32_t(R));
        launch(c, kfuse, uint32_t(rows));
    };
    auto run_norm_vec = [&]() {
        krmsv.group_size(256);
        krmsv.arg_ptr(0, x.p);
        krmsv.arg_ptr(1, ad.p);
        krmsv.arg_ptr(2, bd.p);
        krmsv.arg_ptr(3, idxd.p);
        krmsv.arg_ptr(4, outv.p);
        krmsv.arg_i32(5, d);
        krmsv.arg_f32(6, 1e-5f);
        launch(c, krmsv, uint32_t(rows));
    };
    auto run_gate_base = [&]() {
        kres.group_size(256);
        kres.arg_ptr(0, resb.p);
        kres.arg_ptr(1, delta.p);
        kres.arg_ptr(2, gd.p);
        kres.arg_ptr(3, idxd.p);
        kres.arg_i32(4, d);
        launch(c, kres, uint32_t((nd / 8 + 255) / 256));
    };
    auto run_gate_vec = [&]() {
        kresv.group_size(256);
        kresv.arg_ptr(0, resv.p);
        kresv.arg_ptr(1, delta.p);
        kresv.arg_ptr(2, gd.p);
        kresv.arg_ptr(3, idxd.p);
        kresv.arg_i32(4, d);
        launch(c, kresv, uint32_t((nd / 8 + 255) / 256));
    };
    auto run_gate_fuse = [&]() {
        kresf.group_size(256);
        kresf.arg_ptr(0, resf.p);
        kresf.arg_ptr(1, delta.p);
        kresf.arg_ptr(2, recg.p);
        kresf.arg_ptr(3, sg.p);
        kresf.arg_ptr(4, hgd.p);
        kresf.arg_ptr(5, idxd.p);
        kresf.arg_i32(6, d);
        kresf.arg_u32(7, uint32_t(R));
        launch(c, kresf, uint32_t((nd / 8 + 255) / 256));
    };
    auto run_decode = [&]() {
        kdec.group_size(256);
        kdec.arg_ptr(0, rec6d.p);
        kdec.arg_ptr(1, side6d.p);
        kdec.arg_ptr(2, h6d.p);
        kdec.arg_ptr(3, nw2d.p);
        kdec.arg_ptr(4, tab6d.p);
        kdec.arg_u32(5, uint32_t(TR));
        kdec.arg_u32(6, uint32_t(R));
        kdec.arg_i32(7, d);
        kdec.arg_u32(8, uint32_t(TR));
        launch(c, kdec, uint32_t((6 * TR * R + 255) / 256));
    };

    // correctness
    run_norm_base();
    submit_wait(c);
    run_norm_fuse();
    submit_wait(c);
    run_norm_vec();
    submit_wait(c);
    run_gate_base();
    submit_wait(c);
    run_gate_fuse();
    submit_wait(c);
    run_gate_vec();
    submit_wait(c);
    run_decode();
    submit_wait(c);
    copy_d2h(c, hout.data(), outb.p, nd * 2);
    copy_d2h(c, hx.data(), outf.p, nd * 2);
    submit_wait(c);
    size_t bad = 0;
    for (size_t i = 0; i < nd; ++i) if (hout[i] != hx[i]) ++bad;
    std::printf("norm: %zu/%zu bf16 values differ (baseline vs cinfba-fused)\n", bad, nd);
    copy_d2h(c, hout.data(), resb.p, nd * 2);
    copy_d2h(c, hx.data(), resf.p, nd * 2);
    submit_wait(c);
    bad = 0;
    for (size_t i = 0; i < nd; ++i) if (hout[i] != hx[i]) ++bad;
    std::printf("gate: %zu/%zu bf16 values differ\n", bad, nd);
    copy_d2h(c, hout.data(), outb.p, nd * 2);
    copy_d2h(c, hx.data(), outv.p, nd * 2);
    submit_wait(c);
    bad = 0;
    for (size_t i = 0; i < nd; ++i) if (hout[i] != hx[i]) ++bad;
    std::printf("norm-vec vs scalar: %zu/%zu bf16 values differ\n", bad, nd);
    copy_d2h(c, hout.data(), resb.p, nd * 2);
    copy_d2h(c, hx.data(), resv.p, nd * 2);
    submit_wait(c);
    bad = 0;
    for (size_t i = 0; i < nd; ++i) if (hout[i] != hx[i]) ++bad;
    std::printf("gate-vec vs scalar: %zu/%zu bf16 values differ\n", bad, nd);
    std::vector<float> tab6_out(tab6.size());
    copy_d2h(c, tab6_out.data(), tab6d.p, tab6.size() * 4);
    submit_wait(c);
    const bool dec_same = std::memcmp(tab6.data(), tab6_out.data(), tab6.size() * 4) == 0;
    std::printf("decode-to-table: %s (%zu f32 values, side6 escapes %zu)\n",
                dec_same ? "bitwise identical" : "DIFF", tab6.size(), side6.size() / 4);

    auto time_it = [&](auto fn) {
        fn();
        submit_wait(c);
        double t = 0;
        for (int it = 0; it < iters; ++it) {
            double t0 = now_ms();
            fn();
            submit_wait(c);
            t += now_ms() - t0;
        }
        return t / iters;
    };
    const double tnb = time_it(run_norm_base);
    const double tnv = time_it(run_norm_vec);
    const double tnf = time_it(run_norm_fuse);
    const double tgb = time_it(run_gate_base);
    const double tgv = time_it(run_gate_vec);
    const double tgf = time_it(run_gate_fuse);
    const double tdec = time_it(run_decode);
    std::printf("norm: scalar %.3f, vec-f32 %.3f, cinfba-fuse %.3f ms/call\n", tnb, tnv, tnf);
    std::printf("gate: scalar %.3f, vec-f32 %.3f, cinfba-fuse %.3f ms/call\n", tgb, tgv, tgf);
    std::printf("norm 2 calls/layer: scalar %.2f, vec %.2f, fuse %.2f ms; 50 layers: %.1f / %.1f / %.1f ms/step\n",
                2 * tnb, 2 * tnv, 2 * tnf, 100 * tnb, 100 * tnv, 100 * tnf);
    std::printf("gate 2 calls/layer: scalar %.2f, vec %.2f, fuse %.2f ms; 50 layers: %.1f / %.1f / %.1f ms/step\n",
                2 * tgb, 2 * tgv, 2 * tgf, 100 * tgb, 100 * tgv, 100 * tgf);
    std::printf("decode6 (6 p x %d rows, per layer): %.3f ms; 50 layers: %.1f ms/step\n",
                TR, tdec, 50 * tdec);
    std::printf("per-layer GPU sum: scalar-f32 %.2f, vec-f32+decode %.2f, per-token-fuse %.2f ms\n",
                2 * tnb + 2 * tgb, tdec + 2 * tnv + 2 * tgv, 2 * tnf + 2 * tgf);
    return 0;
}
