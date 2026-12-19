// vae_m3_test.cpp -- M3: one tile clip through all 36 blocks + norm_out + proj_out
// + unpack, compared with the reference decoder's raw output for the same clip.
//
//   ./build/vae_m3_test <vae_dir> <x_out_48.npy> <ref_raw.npy> [tile_h tile_w clip]
//
// `<ref_raw.npy>` is what vae_probe_video.py saves as `fp32.npy`: the reference
// decoder's (1,3,28,256,256) f32 output in ImageNet-normalized RGB, no blending.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "gemm.h"
#include "l0.h"
#include "real_io.h"
#include "rt.h"
#include "vae_run.h"

namespace {
float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    float v = e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m | 0x400u), int(e) - 25);
    return s ? -v : v;
}
}  // namespace

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <vae_dir> <x_out_48.npy> <ref_raw.npy> [th tw clip]\n", argv[0]);
        return 2;
    }
    const std::string vae_dir = argv[1], npy_path = argv[2], ref_path = argv[3];
    const int th0 = argc > 4 ? atoi(argv[4]) : 0;
    const int tw0 = argc > 5 ? atoi(argv[5]) : 0;
    const int clip = argc > 6 ? atoi(argv[6]) : 0;
    const char *save = argc > 7 ? argv[7] : nullptr;
    std::string err;

    NpyArray rows, ref;
    if (!npy_read(npy_path, rows, err)) die("%s: %s", npy_path.c_str(), err.c_str());
    if (!npy_read(ref_path, ref, err)) die("%s: %s", ref_path.c_str(), err.c_str());
    if (ref.dtype != NpDtype::F32 || ref.count() != size_t(3) * 28 * 256 * 256) die("ref shape");
    logf("input %s: %lld rows; reference %s: %lld floats", npy_path.c_str(), (long long)rows.shape[0],
         ref_path.c_str(), (long long)ref.count());

    Ze ze;
    ze.init(1);
    Card &card = ze.cards[0];
    Gemm g;
    g.init(card, ze.driver, ze.ctx);

    vae::Runner R;
    const double t0 = now_ms();
    if (!R.init(ze, card, g, vae_dir, "build/kernels/vae_dg2.bin", 16, err))
        die("runner: %s", err.c_str());
    R.warmup();
    logf("runner up in %.1f s (weights built + uploaded + GEMM warmed)", (now_ms() - t0) / 1000.0);

    std::vector<float> z(size_t(vae::kLatent) * vae::kLatFrames * vae::kLatH * vae::kLatW);
    vae::unpatchify(rows.f32(), z.data());
    // M3_PAIR=1 runs two clips through the same block GEMMs (the M4-D pass shape)
    const int nclips = getenv("M3_PAIR") ? vae::kClipsPerPass : 1;
    R.set_z(z.data(), th0, tw0, clip, nclips);
    const char *dump_env = getenv("M3_DUMP");
    const bool dump = dump_env && *dump_env;
    if (dump) {
        system("mkdir -p /tmp/m3");
        std::vector<float> hv(size_t(R.rows) * 2048);
        copy_d2h(card, hv.data(), R.h.p, hv.size() * 4);
        submit_wait(card);
        npy_write_f32("/tmp/m3/h_in.npy", hv.data(), {R.rows, 2048}, err);
    }
    const double t1 = now_ms();
    // per-block hash of h: the block where two runs of the same binary first
    // differ (a determinism check / bisection aid)
    const bool hash_h = getenv("M3_HASH") != nullptr;
    std::vector<float> htmp;
    auto hash_block = [&](int b) {
        htmp.resize(size_t(R.rows) * 2048);
        copy_d2h(card, htmp.data(), R.h.p, htmp.size() * 4);
        submit_wait(card);
        uint64_t h = 1469598103934665603ull;
        const uint8_t *p = reinterpret_cast<const uint8_t *>(htmp.data());
        for (size_t i = 0; i < htmp.size() * 4; ++i) h = (h ^ p[i]) * 1099511628211ull;
        logf("  h[%02d] fnv %016llx", b, (unsigned long long)h);
    };
    for (int b = 0; b < 36; ++b) {
        R.block(b);
        if (hash_h) hash_block(b);
        if (dump && (b <= 3 || b == 7 || b == 15 || b == 23 || b == 31 || b == 35)) {
            std::vector<float> hv(size_t(R.rows) * 2048);
            copy_d2h(card, hv.data(), R.h.p, hv.size() * 4);
            submit_wait(card);
            char path[128];
            snprintf(path, sizeof path, "/tmp/m3/h_b%02d.npy", b);
            npy_write_f32(path, hv.data(), {R.rows, 2048}, err);
        }
        if ((b + 1) % 12 == 0)
            logf("  %2d blocks: %.0f ms total (%.1f ms/block)", b + 1, now_ms() - t1,
                 (now_ms() - t1) / double(b + 1));
    }
    if (getenv("VAE_PROF")) {
        using vae::g_prof;
        const char *nm[8] = {"norm1", "qkv_gemm", "pad", "attn", "o_gemm", "res1", "norm2+w1", "silu+w2+res2"};
        double tot = 0;
        for (int i = 0; i < 8; ++i) tot += g_prof[i];
        for (int i = 0; i < 8; ++i)
            logf("  prof %-9s %7.1f ms  %5.1f%%  (%.2f ms/block)", nm[i], g_prof[i],
                 100.0 * g_prof[i] / tot, g_prof[i] / 36.0);
        logf("  prof %-9s %7.1f ms", "sum", tot);
        // g_attn_prof[3] is the whole run_attention() call (partials + combine +
        // unpack + the final drain); it is not a separate GPU sub-stage timer.
        logf("  attn total %7.1f ms  (%.2f ms/block)", vae::g_attn_prof[3],
             vae::g_attn_prof[3] / 36.0);
    }
    const double t2 = now_ms();
    R.norm_out_proj();
    logf("36 blocks + norm_out + proj_out: %.0f ms (%.1f ms/block + %.0f ms tail)", t2 - t1,
         (t2 - t1 - (now_ms() - t2)) / 36.0, now_ms() - t2);

    std::vector<float> proj;
    R.read_proj(proj);
    if (dump) {
        npy_write_f32("/tmp/m3/proj.npy", proj.data(), {R.rows, 3072}, err);
        std::vector<uint16_t> nh(size_t(R.rows) * 2048);
        copy_d2h(card, nh.data(), R.norm.p, nh.size() * 2);
        submit_wait(card);
        std::vector<float> nf(nh.size());
        for (size_t i = 0; i < nh.size(); ++i) nf[i] = h2f(nh[i]);
        npy_write_f32("/tmp/m3/norm_out.npy", nf.data(), {R.rows, 2048}, err);
    }

    if (getenv("M3_PAIR")) {
        // timing-only mode: the reference covers one clip, so compare nothing
        logf("M3_PAIR: %d clips per pass, %d rows, %.1f ms/block",
             nclips, R.rows, (now_ms() - t1) / 36.0);
        return 0;
    }
    // unpack: token m=(t*16+hh)*16+ww, outputs are [c][pt=4][ph=16][pw=16]
    std::vector<float> px(size_t(3) * 28 * 256 * 256);
    for (int t = 0; t < vae::Runner::kFrames; ++t)
        for (int hh = 0; hh < 16; ++hh)
            for (int ww = 0; ww < 16; ++ww) {
                const int m = (t * 16 + hh) * 16 + ww;
                for (int c = 0; c < 3; ++c)
                    for (int pt = 0; pt < 4; ++pt)
                        for (int ph = 0; ph < 16; ++ph)
                            for (int pw = 0; pw < 16; ++pw)
                                px[((size_t(c) * 28 + t * 4 + pt) * 256 + hh * 16 + ph) * 256 + ww * 16 + pw] =
                                        proj[size_t(m) * 3072 + size_t((c * 4 + pt) * 256 + ph * 16 + pw)];
            }

    if (save) {
        std::string e2;
        if (!npy_write_f32(save, px.data(), {3, 28, 256, 256}, e2)) die("save: %s", e2.c_str());
        logf("saved %s", save);
    }
    // compare (raw, ImageNet space)
    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < px.size(); ++i) {
        const double d = double(px[i]) - double(ref.f32()[i]);
        num += d * d;
        den += double(ref.f32()[i]) * double(ref.f32()[i]);
        mx = std::max(mx, std::fabs(d));
    }
    const double rel = std::sqrt(num / den);

    // pixel domain: (x*std+mean).clamp(0,1), PSNR in dB
    const float pmean[3] = {0.485f, 0.456f, 0.406f}, pstd[3] = {0.229f, 0.224f, 0.225f};
    double mse = 0;
    for (size_t i = 0; i < px.size(); ++i) {
        const size_t c = (i / (28 * 256 * 256)) % 3;
        const double a = std::min(1.0, std::max(0.0, double(px[i]) * pstd[c] + pmean[c]));
        const double b = std::min(1.0, std::max(0.0, double(ref.f32()[i]) * pstd[c] + pmean[c]));
        mse += (a - b) * (a - b);
    }
    mse /= double(px.size());
    const double psnr = 10.0 * std::log10(1.0 / mse);
    logf("M3: raw relL2 %.3e (max %.3e), pixel PSNR %.2f dB", rel, mx, psnr);
    const bool ok = rel < 3e-3 && psnr > 45.0;
    logf("%s", ok ? "M3 PASS" : "M3 FAIL");
    return ok ? 0 : 1;
}
