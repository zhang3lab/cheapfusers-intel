// vae_block_test.cpp -- M2: one ViT transformer block on the card, stage by stage.
//
// Rebuilds the tokenizer + proj_in (M1), then one reference block:
//
//   norm16 = rms_norm(h)                       -> q/k/v f16 GEMMs (C f32)
//   qh/kh  = QK-RMSNorm + RoPE (f32) -> f16    vh = v + b_v -> f16
//   attn   = full attention (f16, f32 softmax) -> o = w_o @ attn (C f32)
//   h1     = h + (o + b_o) * scale1
//   norm16 = rms_norm(h1)                      -> ff1 = w1 @ norm16 (C f16)
//   swiglu = (up + b_up) * silu(gate + b_gate) -> ff2 = w2 @ swiglu (C f32)
//   h_out  = h1 + (ff2 + b_ff2) * scale2
//
//   ./build/vae_block_test <vae_dir> <x_out_48.npy> <m2_ref.npz> [tile_h tile_w clip block]
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "gemm.h"
#include "l0.h"
#include "real_io.h"
#include "rt.h"
#include "vae_weights.h"

namespace {

constexpr int kFrames = 7, kTH = 16, kTW = 16, kLat = 24;
constexpr int kTokens = kFrames * kTH * kTW;   // 1792
constexpr int kSuffix = 5;
constexpr int kRows = kTokens + kSuffix;       // 1797
constexpr int kD = 2048, kHeads = 32, kDH = 64, kRope = 48, kFF = 16384, kFFDown = 8192;

struct Diff {
    double rel = 0, maxabs = 0;
};
Diff diff_f32(const float *a, const float *b, size_t n) {
    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(a[i]) - double(b[i]);
        num += d * d;
        den += double(b[i]) * double(b[i]);
        mx = std::max(mx, std::fabs(d));
    }
    return {den > 0 ? std::sqrt(num / den) : std::sqrt(num), mx};
}
float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    float v = e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m | 0x400u), int(e) - 25);
    return s ? -v : v;
}
std::vector<float> to_f32(const NpyArray &a) {
    std::vector<float> out(a.count());
    if (a.dtype == NpDtype::F32) {
        std::memcpy(out.data(), a.f32(), out.size() * 4);
    } else if (a.dtype == NpDtype::F16) {
        const uint16_t *p = reinterpret_cast<const uint16_t *>(a.ptr());
        for (size_t i = 0; i < out.size(); ++i) out[i] = h2f(p[i]);
    } else {
        die("reference dtype %s", np_dtype_name(a.dtype));
    }
    return out;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <vae_dir> <x_out_48.npy> <m2_ref.npz> [th tw clip block]\n", argv[0]);
        return 2;
    }
    const std::string vae_dir = argv[1], npy_path = argv[2], ref_path = argv[3];
    const int th0 = argc > 4 ? atoi(argv[4]) : 0;
    const int tw0 = argc > 5 ? atoi(argv[5]) : 0;
    const int clip = argc > 6 ? atoi(argv[6]) : 0;
    const int block = argc > 7 ? atoi(argv[7]) : 0;
    std::string err;
    bool ok = true;

    // ---- reference -------------------------------------------------------
    auto get = [&](const char *name) {
        NpyArray a;
        if (!npz_read(ref_path, std::string(name) + ".npy", a, err)) die("ref %s: %s", name, err.c_str());
        return a;
    };
    auto rf32 = [&](const char *name) { return to_f32(get(name)); };
    auto r_arr = [&](const char *name) { NpyArray a = get(name); return a; };
    const auto r_h_in = rf32("h_in"), r_h_out = rf32("h_out"), r_h1 = rf32("h1");
    const auto r_norm1 = rf32("norm1"), r_norm2 = rf32("norm2");
    const auto r_q_raw = rf32("q_raw"), r_k_raw = rf32("k_raw"), r_v_raw = rf32("v_raw");
    const auto r_q_rope = rf32("q_rope"), r_k_rope = rf32("k_rope"), r_v_attn = rf32("v_attn");
    const auto r_attn = rf32("attn_out"), r_o = rf32("o");
    const auto r_ff1 = rf32("ff1"), r_swiglu = rf32("swiglu"), r_ff2 = rf32("ff2");
    const auto r_scale1 = rf32("scale1"), r_scale2 = rf32("scale2");
    const auto r_mean = rf32("latents_mean"), r_std = rf32("latents_std");
    (void)r_h_in;
    (void)r_norm1;
    (void)r_norm2;
    logf("reference %s block %d: q_rope %zu, ff1 %zu", ref_path.c_str(), block, r_q_rope.size(),
         r_ff1.size());
    logf("  ref h_in[0..2] %.6g %.6g %.6g | q_raw %.6g %.6g | q_rope %.6g %.6g", r_h_in[0], r_h_in[1],
         r_h_in[2], r_q_raw[0], r_q_raw[1], r_q_rope[0], r_q_rope[1]);

    // ---- weights ---------------------------------------------------------
    vae::VaeWeights vw;
    if (!vae::build(vae_dir, vw, block + 1, 16, err)) die("weights: %s", err.c_str());
    logf("weights: %d blocks built", block + 1);

    // ---- tokenizer -------------------------------------------------------
    NpyArray rows;
    if (!npy_read(npy_path, rows, err)) die("%s: %s", npy_path.c_str(), err.c_str());
    const float *rp = rows.f32();
    const float *mean = r_mean.data(), *std = r_std.data();
    std::vector<float> z(size_t(kLat) * kFrames * kTH * kTW);
    for (int t = 0; t < kFrames; ++t) {
        const int64_t tf = int64_t(clip * 5 + t) + 1;
        for (int ph = 0; ph < kTH / 2; ++ph)
            for (int pw = 0; pw < kTW / 2; ++pw) {
                const int64_t row = tf * 1008 + int64_t(th0 / 2 + ph) * 42 + (tw0 / 2 + pw);
                const float *v = rp + row * 96;
                for (int c = 0; c < kLat; ++c)
                    for (int dy = 0; dy < 2; ++dy)
                        for (int dx = 0; dx < 2; ++dx)
                            z[(size_t(c) * kFrames + t) * kTH * kTH + (ph * 2 + dy) * kTW + (pw * 2 + dx)] =
                                    v[c * 4 + dy * 2 + dx] * std[c] + mean[c];
            }
    }

    Ze ze;
    ze.init(1);
    Card &card = ze.cards[0];
    Gemm g;
    g.init(card, ze.driver, ze.ctx);
    Module mod;
    mod.load(ze, card.dev, "build/kernels/vae_dg2.bin");
    Kernel k_norm{mod.kernel("vae_rms_norm")};
    Kernel k_qk{mod.kernel("vae_qk_rope")};
    Kernel k_cast{mod.kernel("vae_cast_f16")};
    Kernel k_attn{mod.kernel("vae_attn")};
    Kernel k_silu{mod.kernel("vae_silu_mul")};
    Kernel k_res{mod.kernel("vae_res_scale")};
    auto run = [&](Kernel &k, uint32_t gx, uint32_t gy = 1) {
        launch(card, k, gx, gy);
        submit_wait(card);
    };

    // ---- buffers ---------------------------------------------------------
    const size_t mxn_f32 = size_t(kRows) * kD * 4;
    const size_t mxn_f16 = size_t(kRows) * kD * 2;
    const size_t ff1_f16 = size_t(kRows) * kFF * 2;
    const size_t sw_f16 = size_t(kRows) * kFFDown * 2;
    Buf dA, dW, dC, dH, dNorm, dQ, dK, dV, dQh, dKh, dVh, dAttn, dO, dFF1, dSw, dFF2;
    Buf dCos, dSin, hZ, hCos, hSin, hA;
    dA.dev_alloc(ze, card.dev, mxn_f32, "A");
    dW.dev_alloc(ze, card.dev, size_t(kLat) * kD * 4, "W");
    dC.dev_alloc(ze, card.dev, mxn_f32, "C");
    dH.dev_alloc(ze, card.dev, mxn_f32, "h");
    dNorm.dev_alloc(ze, card.dev, mxn_f16, "norm");
    dQ.dev_alloc(ze, card.dev, mxn_f32, "q");
    dK.dev_alloc(ze, card.dev, mxn_f32, "k");
    dV.dev_alloc(ze, card.dev, mxn_f32, "v");
    dQh.dev_alloc(ze, card.dev, mxn_f16, "qh");
    dKh.dev_alloc(ze, card.dev, mxn_f16, "kh");
    dVh.dev_alloc(ze, card.dev, mxn_f16, "vh");
    dAttn.dev_alloc(ze, card.dev, mxn_f16, "attn");
    dO.dev_alloc(ze, card.dev, mxn_f32, "o");
    dFF1.dev_alloc(ze, card.dev, ff1_f16, "ff1");
    dSw.dev_alloc(ze, card.dev, sw_f16, "swiglu");
    dFF2.dev_alloc(ze, card.dev, mxn_f32, "ff2");
    dCos.dev_alloc(ze, card.dev, size_t(kRows) * kRope * 4, "dcos");
    dSin.dev_alloc(ze, card.dev, size_t(kRows) * kRope * 4, "dsin");
    hZ.host_alloc(ze, mxn_f32, "hZ");
    hCos.host_alloc(ze, size_t(kRows) * kRope * 4, "cos");
    hSin.host_alloc(ze, size_t(kRows) * kRope * 4, "sin");
    hA.host_alloc(ze, mxn_f32, "hA");

    // ---- proj_in -> h ----------------------------------------------------
    {
        std::vector<float> a(size_t(kTokens) * kLat);
        for (int t = 0; t < kFrames; ++t)
            for (int h = 0; h < kTH; ++h)
                for (int w = 0; w < kTW; ++w) {
                    const int m = (t * kTH + h) * kTW + w;
                    for (int c = 0; c < kLat; ++c)
                        a[size_t(m) * kLat + c] = z[(size_t(c) * kFrames + t) * kTH * kTH + h * kTW + w];
                }
        copy_h2d(card, dA.p, a.data(), a.size() * 4);
        copy_h2d(card, dW.p, vw.f32(vae::soff_proj_in_eff()), size_t(kLat) * kD * 4);
        submit_wait(card);
        g.run_plain(dA.p, dW.p, dC.p, kTokens, kLat, kD, 0, 0, 0);
        copy_d2h(card, hA.p, dC.p, size_t(kTokens) * kD * 4);
        submit_wait(card);
        const float *c = static_cast<const float *>(hA.p);
        const float *bias = vw.f32(vae::soff_bproj_in());
        std::vector<float> h(size_t(kRows) * kD, 0.0f);
        for (int m = 0; m < kTokens; ++m)
            for (int n = 0; n < kD; ++n) h[size_t(m) * kD + n] = c[size_t(m) * kD + n] + bias[n];
        std::memcpy(&h[size_t(kTokens) * kD], vw.f32(vae::soff_register()), size_t(kSuffix - 1) * kD * 4);
        copy_h2d(card, dH.p, h.data(), h.size() * 4);
        submit_wait(card);
    }

    // ---- RoPE tables -----------------------------------------------------
    {
        float *cs = static_cast<float *>(hCos.p);
        float *sn = static_cast<float *>(hSin.p);
        float inv[8];
        for (int j = 0; j < 8; ++j) inv[j] = 1.0f / std::pow(100.0f, 0.125f * float(j));
        for (int m = 0; m < kRows; ++m) {
            float pos[3] = {0, 0, 0};
            if (m < kTokens) {
                const int t = m / (kTH * kTW), hh = (m / kTW) % kTH, ww = m % kTW;
                pos[0] = 2.0f * (float(t) + 0.5f) / float(kFrames) - 1.0f;
                pos[1] = 2.0f * (float(hh) + 0.5f) / float(kTH) - 1.0f;
                pos[2] = 2.0f * (float(ww) + 0.5f) / float(kTW) - 1.0f;
            }
            float ang[24];
            for (int ax = 0; ax < 3; ++ax)
                for (int j = 0; j < 8; ++j) ang[ax * 8 + j] = 6.2831855f * pos[ax] * inv[j];
            for (int d = 0; d < kRope; ++d) {
                const float a = ang[d % 24];
                cs[size_t(m) * kRope + d] = std::cos(a);
                sn[size_t(m) * kRope + d] = std::sin(a);
            }
        }
        copy_h2d(card, dCos.p, cs, size_t(kRows) * kRope * 4);
        copy_h2d(card, dSin.p, sn, size_t(kRows) * kRope * 4);
        submit_wait(card);
    }

    // ---- upload the weight images (resident; nothing is streamed) --------
    // One 4.84 GB zeMemAllocDevice fails on A750 (the driver's per-allocation
    // limit is between 3.5 and 4.0 GiB), so the image is split into 128 MiB
    // chunks -- the layout's block size, so no tensor ever straddles one.
    const size_t kChunk = 128ull << 20;
    const size_t nchunks = (vae::kF16Bytes + kChunk - 1) / kChunk;
    std::vector<Buf> wbuf(nchunks);
    for (size_t i = 0; i < nchunks; ++i) {
        const size_t off = i * kChunk;
        const size_t n = std::min(kChunk, size_t(vae::kF16Bytes) - off);
        wbuf[i].dev_alloc(ze, card.dev, n, "vae_w");
        copy_h2d(card, wbuf[i].p, reinterpret_cast<const char *>(vw.w.data()) + off, n);
    }
    Buf dWtS, dBff1;
    dWtS.dev_alloc(ze, card.dev, vae::kF32Bytes, "vae_s");
    copy_h2d(card, dWtS.p, vw.s.data(), vae::kF32Bytes);
    dBff1.dev_alloc(ze, card.dev, vw.b_ff1_f16.size() * 2, "b_ff1_f16");
    copy_h2d(card, dBff1.p, vw.b_ff1_f16.data(), vw.b_ff1_f16.size() * 2);
    submit_wait(card);
    logf("weights on device: %zu x 128 MiB chunks + f32 %.2f MiB", nchunks,
         double(vae::kF32Bytes) / (1024.0 * 1024.0));
    auto w16 = [&](size_t off) {
        return reinterpret_cast<uint16_t *>(reinterpret_cast<char *>(wbuf[off / kChunk].p) + (off % kChunk));
    };
    auto wf32 = [&](size_t off) { return reinterpret_cast<float *>(dWtS.p) + off / 4; };

    // ---- block -----------------------------------------------------------
    auto *w_q = w16(vae::off_q(block));
    auto *w_k = w16(vae::off_k(block));
    auto *w_v = w16(vae::off_v(block));
    auto *w_o = w16(vae::off_o(block));
    auto *w_1 = w16(vae::off_w1(block));
    auto *w_2 = w16(vae::off_w2(block));

    auto cmp = [&](const char *name, Buf &dev, size_t bytes, const std::vector<float> &want,
                   bool is_f16, double tol, const float *bias = nullptr, int bd = 0) {
        std::vector<uint8_t> raw(bytes);
        copy_d2h(card, raw.data(), dev.p, bytes);
        submit_wait(card);
        std::vector<float> got(want.size());
        if (is_f16) {
            const uint16_t *p = reinterpret_cast<const uint16_t *>(raw.data());
            for (size_t i = 0; i < got.size(); ++i) got[i] = h2f(p[i]);
        } else {
            std::memcpy(got.data(), raw.data(), bytes);
        }
        // our GEMM outputs are pre-bias; the reference's Linear adds it
        if (bias)
            for (size_t i = 0; i < got.size(); ++i) got[i] += bias[i % size_t(bd)];
        const Diff dd_ = diff_f32(got.data(), want.data(), want.size());
        if (!(dd_.rel < tol))
            logf("    [%s] got %.6g %.6g, want %.6g %.6g (n=%zu)", name, got[0], got[1], want[0],
                 want[1], want.size());
        const bool pass = dd_.rel < tol;
        ok &= pass;
        logf("  %-8s rel %.3e  max %.3e  tol %.0e  %s", name, dd_.rel, dd_.maxabs, tol,
             pass ? "ok" : "**FAIL**");
    };

    k_norm.group_size(256);
    k_norm.arg_ptr(0, dH.p);
    k_norm.arg_ptr(1, wf32(vae::soff_norm1(block)));
    k_norm.arg_ptr(2, dNorm.p);
    k_norm.arg_i32(3, kD);
    k_norm.arg_f32(4, 1e-5f);
    run(k_norm, kRows);

    g.run_plain(dNorm.p, w_q, dQ.p, kRows, kD, kD, 2, 2, 0, 0, wf32(vae::soff_bq(block)));
    g.run_plain(dNorm.p, w_k, dK.p, kRows, kD, kD, 2, 2, 0, 0, wf32(vae::soff_bk(block)));
    g.run_plain(dNorm.p, w_v, dV.p, kRows, kD, kD, 2, 2, 0, 0, wf32(vae::soff_bv(block)));
    logf("block %d stages:", block);
    cmp("q_raw", dQ, mxn_f32, r_q_raw, false, 2e-3);
    cmp("k_raw", dK, mxn_f32, r_k_raw, false, 2e-3);
    cmp("v_raw", dV, mxn_f32, r_v_raw, false, 2e-3);

    k_qk.group_size(64);
    k_qk.arg_ptr(0, dQ.p);
    k_qk.arg_ptr(1, dK.p);
    k_qk.arg_ptr(2, dCos.p);
    k_qk.arg_ptr(3, dSin.p);
    k_qk.arg_ptr(4, dQh.p);
    k_qk.arg_ptr(5, dKh.p);
    k_qk.arg_i32(6, kHeads);
    k_qk.arg_i32(7, kDH);
    k_qk.arg_i32(8, kRope);
    k_qk.arg_f32(9, 1e-5f);
    run(k_qk, kRows, 2);
    cmp("q_rope", dQh, mxn_f16, r_q_rope, true, 3e-3);
    cmp("k_rope", dKh, mxn_f16, r_k_rope, true, 3e-3);

    k_cast.group_size(256);
    k_cast.arg_ptr(0, dV.p);
    k_cast.arg_ptr(1, dVh.p);
    k_cast.arg_i32(2, kRows * kD);
    run(k_cast, uint32_t((kRows * kD / 8 + 255) / 256));
    cmp("v_attn", dVh, mxn_f16, r_v_attn, true, 3e-3);

    k_attn.group_size(64);
    k_attn.arg_ptr(0, dQh.p);
    k_attn.arg_ptr(1, dKh.p);
    k_attn.arg_ptr(2, dVh.p);
    k_attn.arg_ptr(3, dAttn.p);
    k_attn.arg_i32(4, kRows);
    k_attn.arg_i32(5, kHeads);
    k_attn.arg_i32(6, kDH);
    k_attn.arg_f32(7, 1.0f / std::sqrt(float(kDH)));
    run(k_attn, kRows, kHeads);
    cmp("attn", dAttn, mxn_f16, r_attn, true, 5e-3);

    g.run_plain(dAttn.p, w_o, dO.p, kRows, kD, kD, 2, 2, 0, 0, wf32(vae::soff_bo(block)));
    cmp("o", dO, mxn_f32, r_o, false, 2e-3);

    k_res.group_size(256);
    k_res.arg_ptr(0, dH.p);
    k_res.arg_ptr(1, dO.p);
    k_res.arg_ptr(2, wf32(vae::soff_scale1(block)));
    k_res.arg_i32(3, kRows * kD);
    k_res.arg_i32(4, kD);
    run(k_res, uint32_t((kRows * kD / 8 + 255) / 256));
    cmp("h1", dH, mxn_f32, r_h1, false, 3e-3);

    k_norm.arg_ptr(1, wf32(vae::soff_norm2(block)));
    run(k_norm, kRows);
    g.run_plain(dNorm.p, w_1, dFF1.p, kRows, kD, kFF, 2, 2, 2, 0,
                reinterpret_cast<uint16_t *>(dBff1.p) + size_t(block) * kFF);
    cmp("ff1", dFF1, ff1_f16, r_ff1, true, 3e-3);

    k_silu.group_size(256);
    k_silu.arg_ptr(0, dFF1.p);
    k_silu.arg_ptr(1, dSw.p);
    k_silu.arg_i32(2, kFFDown);
    run(k_silu, uint32_t((kFFDown / 4 + 255) / 256), kRows);
    cmp("swiglu", dSw, sw_f16, r_swiglu, true, 5e-3);

    g.run_plain(dSw.p, w_2, dFF2.p, kRows, kFFDown, kD, 2, 2, 0, 0, wf32(vae::soff_bff2(block)));
    cmp("ff2", dFF2, mxn_f32, r_ff2, false, 3e-3);

    k_res.arg_ptr(1, dFF2.p);
    k_res.arg_ptr(2, wf32(vae::soff_scale2(block)));
    run(k_res, uint32_t((kRows * kD / 8 + 255) / 256));
    cmp("h_out", dH, mxn_f32, r_h_out, false, 3e-3);

    logf("%s", ok ? "M2 PASS" : "M2 FAIL");
    return ok ? 0 : 1;
}
