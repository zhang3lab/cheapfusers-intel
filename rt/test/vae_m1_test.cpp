// vae_m1_test.cpp -- M1: tokenizer + embedder + suffix tokens + RoPE tables.
//
// Reads one tile clip of the real latents, rebuilds what
// `MiniMaxH3VideoViTDecoder3d.forward` does before the first transformer block,
// and compares against the fp32 reference dumped by rt/tools/vae_ref_m1.py:
//
//   zdq (58464,96) -> drop 1008 cond rows -> un-patchify tile (7,16,16) -> *std+mean
//   -> proj_in (post_quant_conv folded, f32 GEMM) -> + 4 register + 1 zero cls
//   -> position ids -> RoPE cos/sin (48 of 64 dims)
//
//   ./build/vae_m1_test <vae_dir> <x_out_48.npy> <ref.npz> [tile_h tile_w clip]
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

constexpr int kFrames = 7, kTH = 16, kTW = 16, kD = 2048, kLat = 24;
constexpr int kTokens = kFrames * kTH * kTW;   // 1792
constexpr int kSuffix = 5;                     // 4 register + 1 cls
constexpr int kRows = kTokens + kSuffix;       // 1797
constexpr int kRopeDim = 48;

float f16_to_f32(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    float v = e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m | 0x400u), int(e) - 25);
    return s ? -v : v;
}

struct Diff {
    double rel = 0, maxabs = 0;
};
Diff diff(const float *a, const float *b, size_t n) {
    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(a[i]) - double(b[i]);
        num += d * d;
        den += double(b[i]) * double(b[i]);
        mx = std::max(mx, std::fabs(d));
    }
    return {den > 0 ? std::sqrt(num / den) : std::sqrt(num), mx};
}

bool check(bool ok, const std::string &what) {
    logf("  %-46s %s", what.c_str(), ok ? "ok" : "**FAIL**");
    return ok;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <vae_dir> <x_out_48.npy> <ref.npz> [tile_h tile_w clip]\n", argv[0]);
        return 2;
    }
    const std::string vae_dir = argv[1], npy_path = argv[2], ref_path = argv[3];
    const int th0 = argc > 4 ? atoi(argv[4]) : 0;
    const int tw0 = argc > 5 ? atoi(argv[5]) : 0;
    const int clip = argc > 6 ? atoi(argv[6]) : 0;
    const bool full = argc > 7 && std::string(argv[7]) == "full";
    bool ok = true;
    std::string err;

    // ---- reference -------------------------------------------------------
    NpyArray rz, rh0, rcos, rsin, rpos, rwe, rbe, rreg, rmean, rstd;
    if (!npz_read(ref_path, "z.npy", rz, err) || !npz_read(ref_path, "h0.npy", rh0, err) ||
        !npz_read(ref_path, "cos.npy", rcos, err) || !npz_read(ref_path, "sin.npy", rsin, err) ||
        !npz_read(ref_path, "position_ids.npy", rpos, err) || !npz_read(ref_path, "w_eff.npy", rwe, err) ||
        !npz_read(ref_path, "b_eff.npy", rbe, err) || !npz_read(ref_path, "register_tokens.npy", rreg, err) ||
        !npz_read(ref_path, "latents_mean.npy", rmean, err) || !npz_read(ref_path, "latents_std.npy", rstd, err)) {
        die("reference: %s", err.c_str());
    }
    if (rh0.count() != size_t(kRows) * kD || rcos.count() != size_t(kRows) * kRopeDim) {
        die("reference shapes: h0 %zu cos %zu", rh0.count(), rcos.count());
    }
    logf("reference %s: h0 %zu x %d, cos %zu x %d", ref_path.c_str(), rh0.shape[1], kD,
         rcos.shape[1], kRopeDim);

    // ---- tokenizer: npy -> z (24,7,16,16) --------------------------------
    NpyArray rows;
    if (!npy_read(npy_path, rows, err)) die("%s: %s", npy_path.c_str(), err.c_str());
    if (rows.dtype != NpDtype::F32 || rows.shape.size() != 2 || rows.shape[1] != 96) {
        die("x_out_48 shape/dtype");
    }
    const int64_t nframes = rows.shape[0] / 1008 - 1;   // 24 x 42 patches of 2x2 latents, minus the cond frame
    if (clip < 0 || clip * 5 + kFrames > nframes) die("clip out of range (%lld frames)", (long long)nframes);
    const float *rp = rows.f32();
    const float *mean = rmean.f32(), *std = rstd.f32();
    std::vector<float> z(size_t(kLat) * kFrames * kTH * kTW);
    for (int t = 0; t < kFrames; ++t) {
        const int64_t tf = int64_t(clip * 5 + t) + 1;   // +1: row 0 is the conditioning frame
        for (int ph = 0; ph < kTH / 2; ++ph) {
            for (int pw = 0; pw < kTW / 2; ++pw) {
                const int64_t row = tf * 1008 + int64_t(th0 / 2 + ph) * 42 + (tw0 / 2 + pw);
                const float *v = rp + row * 96;
                for (int c = 0; c < kLat; ++c) {
                    for (int dy = 0; dy < 2; ++dy) {
                        for (int dx = 0; dx < 2; ++dx) {
                            const float raw = v[c * 4 + dy * 2 + dx];
                            const float zz = raw * std[c] + mean[c];
                            z[(size_t(c) * kFrames + t) * kTH * kTH + (ph * 2 + dy) * kTW + (pw * 2 + dx)] = zz;
                        }
                    }
                }
            }
        }
    }
    ok &= check(diff(z.data(), rz.f32(), z.size()).rel < 1e-6, "tokenizer z == reference z");
    {   // f32 -> f16 must be round-to-nearest-even, like torch's .half()
        const struct { float v; uint16_t h; } cases[] = {
            {1.0f, 0x3c00}, {0.5f, 0x3800}, {-0.0f, 0x8000}, {65504.0f, 0x7bff},
            {1e-5f, 0x00a8}, {0.1f, 0x2e66}, {1.0f / 3.0f, 0x3555}, {3.14159265f, 0x4248},
            {1e-11f, 0x0000}, {6.0e-8f, 0x0001},
        };
        int bad = 0;
        for (auto &c : cases)
            if (vae::f32_to_f16_rne(c.v) != c.h) {
                logf("  f16(%g) = 0x%04x, want 0x%04x", c.v, vae::f32_to_f16_rne(c.v), c.h);
                ++bad;
            }
        ok &= check(bad == 0, "f32->f16 round-to-nearest-even");
    }
    logf("  z rel %.3e", diff(z.data(), rz.f32(), z.size()).rel);

    // ---- weights ---------------------------------------------------------
    vae::VaeWeights vw;
    const double t0 = now_ms();
    if (!vae::build(vae_dir, vw, full ? vae::kBlocks : 1, 16, err)) die("weights: %s", err.c_str());
    logf("weights: %d blocks + proj_out + f32 image built in %.2f s  (f16 %.3f GiB, f32 %.2f MiB)",
         full ? vae::kBlocks : 1, (now_ms() - t0) / 1000.0,
         double(vae::kF16Bytes) / double(1ull << 30), double(vae::kF32Bytes) / double(1 << 20));
    if (full) {
        uint32_t h = 2166136261u;
        const uint8_t *p8 = reinterpret_cast<const uint8_t *>(vw.w.data());
        for (size_t i = 0; i < vae::kF16Bytes; ++i) h = (h ^ p8[i]) * 16777619u;
        logf("  f16 image FNV-1a %08x over %zu B", h, vae::kF16Bytes);
    }
    {
        // fold check: the loader's proj_in_eff [24,2048] vs reference w_eff^T
        const float *we = vw.f32(vae::soff_proj_in_eff());
        std::vector<float> ref(size_t(kLat) * kD);
        for (int n = 0; n < kD; ++n)
            for (int k = 0; k < kLat; ++k) ref[size_t(k) * kD + n] = rwe.f32()[size_t(n) * kLat + k];
        const Diff d = diff(we, ref.data(), ref.size());
        logf("  proj_in fold: rel %.3e max %.3e", d.rel, d.maxabs);
        ok &= check(d.rel < 1e-6, "folded proj_in == W_pi*W_pqc");
    }
    {
        // transpose spot check: w1 (ff.net.0.proj) [16384,2048] -> [2048,16384]
        SafeTensors st;
        std::string e2;
        bool found = false;
        for (int sh = 1; sh <= 3 && !found; ++sh) {
            char path[512];
            snprintf(path, sizeof path,
                     "%s/diffusion_pytorch_model-%05d-of-00003.safetensors", vae_dir.c_str(), sh);
            if (!st.open(path, e2)) continue;
            const StTensor *t = st.find("decoder.transformer_blocks.0.ff.net.0.proj.weight");
            if (!t) { st.close(); continue; }
            found = true;
            std::vector<float> w(t->nbytes / 4);
            if (!st.read_into(*t, w.data())) die("read w1");
            const int n = 12345, k = 67;
            const float got = f16_to_f32(vw.w16(vae::off_w1(0))[size_t(k) * vae::kFF + n]);
            const float want = w[size_t(n) * vae::kD + k];
            const double rel = std::fabs(got - want) / std::max(1e-30, double(std::fabs(want)));
            logf("  w1[%d,%d]: f16 %g vs f32 %g (rel %.2e)", n, k, got, want, rel);
            ok &= check(rel < 2e-3, "w1 transpose index");
        }
        if (!found) die("could not open a shard for the w1 spot check");
    }

    // ---- proj_in GEMM ----------------------------------------------------
    Ze zdev;
    zdev.init(1);
    Card &card = zdev.cards[0];
    Gemm g;
    g.init(card, zdev.driver, zdev.ctx);

    std::vector<float> a(size_t(kTokens) * kLat);   // [M][24], token order (t,h,w)
    for (int t = 0; t < kFrames; ++t)
        for (int h = 0; h < kTH; ++h)
            for (int w = 0; w < kTW; ++w) {
                const int m = (t * kTH + h) * kTW + w;
                for (int c = 0; c < kLat; ++c)
                    a[size_t(m) * kLat + c] = z[(size_t(c) * kFrames + t) * kTH * kTH + h * kTW + w];
            }
    Buf dA, dW, dB, dC, hC;
    dA.dev_alloc(zdev, card.dev, a.size() * 4, "A");
    dW.dev_alloc(zdev, card.dev, size_t(kLat) * kD * 4, "W");
    dB.dev_alloc(zdev, card.dev, size_t(kD) * 4, "b");
    dC.dev_alloc(zdev, card.dev, size_t(kTokens) * kD * 4, "C");
    hC.host_alloc(zdev, size_t(kTokens) * kD * 4, "hC");
    copy_h2d(card, dA.p, a.data(), a.size() * 4);
    copy_h2d(card, dW.p, vw.f32(vae::soff_proj_in_eff()), size_t(kLat) * kD * 4);
    copy_h2d(card, dB.p, vw.f32(vae::soff_bproj_in()), size_t(kD) * 4);
    submit_wait(card);
    g.run_plain(dA.p, dW.p, dC.p, kTokens, kLat, kD, 0, 0, 0);
    copy_d2h(card, hC.p, dC.p, size_t(kTokens) * kD * 4);
    submit_wait(card);

    // + bias + 4 register rows + 1 zero row
    std::vector<float> h0(size_t(kRows) * kD);
    const float *c0 = static_cast<const float *>(hC.p);
    const float *bias = vw.f32(vae::soff_bproj_in());
    for (int m = 0; m < kTokens; ++m)
        for (int n = 0; n < kD; ++n) h0[size_t(m) * kD + n] = c0[size_t(m) * kD + n] + bias[n];
    std::memcpy(&h0[size_t(kTokens) * kD], vw.f32(vae::soff_register()), size_t(kSuffix - 1) * kD * 4);
    std::memset(&h0[size_t(kRows - 1) * kD], 0, size_t(kD) * 4);

    const Diff dh = diff(h0.data(), rh0.f32(), h0.size());
    logf("  h0 rel %.3e max %.3e (ref std %.4f)", dh.rel, dh.maxabs,
         std::sqrt([&] { double s = 0; for (size_t i = 0; i < h0.size(); ++i) s += double(rh0.f32()[i]) * rh0.f32()[i]; return s / h0.size(); }()));
    ok &= check(dh.rel < 1e-5, "hidden state before block 0");
    {
        const Diff dr = diff(&h0[size_t(kTokens) * kD], &rh0.f32()[size_t(kTokens) * kD],
                             size_t(kSuffix) * kD);
        logf("  suffix rows: rel %.3e max %.3e", dr.rel, dr.maxabs);
        ok &= check(dr.maxabs == 0.0, "register/cls rows bit-exact");
    }

    // ---- RoPE ------------------------------------------------------------
    // position ids: per-axis 2*(i+0.5)/size - 1, suffix at 0; angles = 2pi*pos*inv_freq
    // then tile(2) to 48 dims (the reference's exact order).
    std::vector<float> pos(size_t(kRows) * 3, 0.0f), cosv(size_t(kRows) * kRopeDim),
            sinv(size_t(kRows) * kRopeDim);
    for (int t = 0; t < kFrames; ++t)
        for (int h = 0; h < kTH; ++h)
            for (int w = 0; w < kTW; ++w) {
                const int m = (t * kTH + h) * kTW + w;
                pos[size_t(m) * 3 + 0] = 2.0f * (float(t) + 0.5f) / float(kFrames) - 1.0f;
                pos[size_t(m) * 3 + 1] = 2.0f * (float(h) + 0.5f) / float(kTH) - 1.0f;
                pos[size_t(m) * 3 + 2] = 2.0f * (float(w) + 0.5f) / float(kTW) - 1.0f;
            }
    float inv[8];
    for (int j = 0; j < 8; ++j) inv[j] = 1.0f / std::pow(100.0f, 0.125f * float(j));
    for (int m = 0; m < kRows; ++m) {
        float ang[24];
        for (int ax = 0; ax < 3; ++ax)
            for (int j = 0; j < 8; ++j) ang[ax * 8 + j] = 6.2831855f * pos[size_t(m) * 3 + ax] * inv[j];
        for (int d = 0; d < kRopeDim; ++d) {
            const float a = ang[d % 24];
            cosv[size_t(m) * kRopeDim + d] = std::cos(a);
            sinv[size_t(m) * kRopeDim + d] = std::sin(a);
        }
    }
    const Diff dc = diff(cosv.data(), rcos.f32(), cosv.size());
    const Diff ds = diff(sinv.data(), rsin.f32(), sinv.size());
    logf("  cos max %.3e  sin max %.3e", dc.maxabs, ds.maxabs);
    ok &= check(dc.maxabs < 1e-5 && ds.maxabs < 1e-5, "RoPE cos/sin tables");

    logf("%s", ok ? "M1 PASS" : "M1 FAIL");
    return ok ? 0 : 1;
}
