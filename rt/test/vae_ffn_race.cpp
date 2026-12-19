// vae_ffn_race.cpp -- self-contained reproduction of the RESEARCH §16.9 race:
// oneDNN's GEMM occasionally reads part of its A operand from the *previous*
// contents of the buffer, even though our producer kernel has completed and the
// host fence has returned.
//
// No VAE model and no fixture are needed: the weights are random, the only
// external file is build/kernels/vae_dg2.bin (for vae_rms_norm / vae_silu_mul).
//
// The shape of one iteration copies the real block exactly:
//
//   vae_rms_norm(h, wn1) -> norm          producer #1 (norm1 weights)
//   GEMM(norm, wq)       -> q             a GEMM reads norm   (the qkv stage)
//   vae_rms_norm(h, wn2) -> norm          *rewrite* of the same buffer
//   GEMM(norm, w1)       -> ff1  (f16)    the w1 GEMM under test
//   vae_silu_mul(ff1)    -> sw            the FFN tail, for timing
//   GEMM(sw, w2)         -> ff2  (f32)
//
// The rewrite is what makes a stale read *visible*: a GEMM that reads the
// pre-rewrite contents produces a completely different ff1 row, whereas with a
// single write per iteration a stale read returns the same bytes and is
// invisible.  When ff1 differs, the program fingerprints the A operand by
// recomputing the two candidate GEMMs on the host (from norm1 and from norm2), so
// a hit also says *which* old copy was read.
//
//   ./build/vae_ffn_race [iters] [rows] [mode]
//     mode 0: the sequence above                (default)
//     mode 1: no rewrite, no qkv GEMM           (expects: never visible)
//     mode 2: w1 reads a fresh D2D copy         (control: copy instead of rewrite)
//
// Exit 0 = clean this run, 1 = the race was seen.  A clean run means little: the
// per-iteration hit rate is a few percent.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

#include "gemm.h"
#include "l0.h"
#include "rt.h"
#include "vae_weights.h"

namespace {

constexpr int kD = 2048, kFF = 16384, kFFDown = 8192;

uint64_t fnv(const void *p, size_t n) {
    const uint8_t *b = static_cast<const uint8_t *>(p);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    float v = e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m | 0x400u), int(e) - 25);
    return s ? -v : v;
}

// f16 rounding through _Float16 (round-to-nearest-even), which is what the GPU's
// f16 store does
float f16r(float v) { return float(_Float16(v)); }

// out[r][k] = f16(x[r][k] * rsqrt(mean(x[r]^2)+eps) * w[k])  -- same as vae_rms_norm
void ref_rms_norm(const std::vector<float> &x, const std::vector<float> &w, int rows, int d,
        float eps, std::vector<float> &out) {
    out.resize(size_t(rows) * d);
    for (int r = 0; r < rows; ++r) {
        double ss = 0;
        for (int k = 0; k < d; ++k) ss += double(x[size_t(r) * d + k]) * x[size_t(r) * d + k];
        const float inv = float(1.0 / std::sqrt(ss / d + eps));
        for (int k = 0; k < d; ++k)
            out[size_t(r) * d + k] = f16r(x[size_t(r) * d + k] * inv * w[k]);
    }
}

// C[r][c] = sum_k A[r][k]*W[k][c] + b[c], double, host
double ref_gemm_row(const std::vector<float> &A, const std::vector<uint16_t> &W, int row, int k,
        int n, int c, float b) {
    double s = 0;
    const float *a = &A[size_t(row) * k];
    for (int kk = 0; kk < k; ++kk) s += double(a[kk]) * double(h2f(W[size_t(kk) * n + c]));
    return s + double(b);
}

void report(const char *name, const std::vector<uint8_t> &a, const std::vector<uint8_t> &b,
        int cols, int es) {
    const size_t n = a.size() / es;
    size_t nd = 0, first = SIZE_MAX;
    std::vector<size_t> rowcnt;
    double maxd = 0;
    size_t rmin = SIZE_MAX, rmax = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::memcmp(&a[i * es], &b[i * es], es)) continue;
        ++nd;
        if (first == SIZE_MAX) first = i;
        const size_t r = i / cols;
        if (rowcnt.size() <= r) rowcnt.resize(r + 1, 0);
        ++rowcnt[r];
        rmin = std::min(rmin, r);
        rmax = std::max(rmax, r);
        const double va = es == 2 ? h2f(*reinterpret_cast<const uint16_t *>(&a[i * 2]))
                                  : *reinterpret_cast<const float *>(&a[i * 4]);
        const double vb = es == 2 ? h2f(*reinterpret_cast<const uint16_t *>(&b[i * 2]))
                                  : *reinterpret_cast<const float *>(&b[i * 4]);
        if (std::isfinite(va) && std::isfinite(vb)) maxd = std::max(maxd, std::fabs(va - vb));
    }
    int nrow = 0;
    for (size_t cc : rowcnt) nrow += cc != 0;
    logf("    %s: %zu/%zu elems differ, rows %zu..%zu (%d touched), first (row %zu col %zu), "
         "max|d| %.4g", name, nd, n, rmin, rmax, nrow, first / cols, first % cols, maxd);
}

}  // namespace

int main(int argc, char **argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 100;
    const int rows = argc > 2 ? atoi(argv[2]) : 1824;
    const int mode = argc > 3 ? atoi(argv[3]) : 0;
    const int nblk = argc > 4 ? atoi(argv[4]) : 2;   // blocks per iteration (mode 3)

    Ze z;
    z.init(1);
    Card &c = z.cards[0];
    Gemm g;
    g.init(c, z.driver, z.ctx);
    Module mod;
    mod.load(z, c.dev, "build/kernels/vae_dg2.bin");
    Kernel k_norm{mod.kernel("vae_rms_norm")};
    Kernel k_silu{mod.kernel("vae_silu_mul")};
    Kernel k_res{mod.kernel("vae_res_scale")};
    Kernel k_res_rms{mod.kernel("vae_res_rms")};

    // VAE_PAD_MB: allocate and touch a pad *before* the activations, which shifts
    // every activation address.  If the race is address/aliasing dependent, some
    // offsets will hit and others will not.
    const int pad_mb = getenv("VAE_PAD_MB") ? atoi(getenv("VAE_PAD_MB")) : 0;
    if (pad_mb > 0) {
        Buf pad;
        pad.dev_alloc(z, c.dev, size_t(pad_mb) << 20, "pad");
        fill_zero(c, pad.p, size_t(pad_mb) << 20);
        submit_wait(c);
        logf("  pad %d MiB touched before the activations", pad_mb);
    }

    Rng rng(1234);
    Buf h, norm, normcp, wn1, wn2, wq, bq, q, w1, b1, ff1, sw, w2, b2, ff2;
    Buf o, sc1, sc2;
    const size_t hn = size_t(rows) * kD;
    const bool bigbuf = getenv("VAE_BIGBUF") != nullptr;
    const size_t mult = bigbuf ? 2 : 1;   // the Runner sizes h/norm/q/o with kMaxRows
    h.dev_alloc(z, c.dev, hn * 4 * mult, "h");
    norm.dev_alloc(z, c.dev, hn * 2 * mult, "norm");
    normcp.dev_alloc(z, c.dev, hn * 2 * mult, "normcp");
    wn1.dev_alloc(z, c.dev, size_t(kD) * 4, "wn1");
    wn2.dev_alloc(z, c.dev, size_t(kD) * 4, "wn2");
    wq.dev_alloc(z, c.dev, size_t(kD) * kD * 2, "wq");
    bq.dev_alloc(z, c.dev, size_t(kD) * 4, "bq");
    q.dev_alloc(z, c.dev, hn * 4 * mult, "q");
    w1.dev_alloc(z, c.dev, size_t(kD) * kFF * 2, "w1");
    b1.dev_alloc(z, c.dev, size_t(kFF) * 2, "b1");
    ff1.dev_alloc(z, c.dev, size_t(rows) * kFF * 2, "ff1");
    sw.dev_alloc(z, c.dev, size_t(rows) * kFFDown * 2, "sw");
    w2.dev_alloc(z, c.dev, size_t(kFFDown) * kD * 2, "w2");
    b2.dev_alloc(z, c.dev, size_t(kD) * 4, "b2");
    ff2.dev_alloc(z, c.dev, size_t(rows) * kD * 4, "ff2");
    o.dev_alloc(z, c.dev, hn * 4 * mult, "o");            // a stale, constant "o GEMM" output
    sc1.dev_alloc(z, c.dev, size_t(kD) * 4, "sc1"); // scale1 (per column)
    sc2.dev_alloc(z, c.dev, size_t(kD) * 4, "sc2"); // scale2

    // ---- random host images -------------------------------------------------
    std::vector<float> hh(hn), wn1h(kD), wn2h(kD), b2h(kD), bqh(kD), oh(hn), sc1h(kD), sc2h(kD);
    for (auto &v : oh) v = 0.05f * (rng.uni() - 0.5f);
    for (auto &v : sc1h) v = 1.0f + 0.1f * (rng.uni() - 0.5f);
    for (auto &v : sc2h) v = 1.0f + 0.1f * (rng.uni() - 0.5f);
    for (auto &v : hh) v = 0.3f * (rng.uni() - 0.5f);
    for (auto &v : wn1h) v = 0.6f + 0.6f * rng.uni();
    for (auto &v : wn2h) v = 0.6f + 0.6f * rng.uni();
    for (auto &v : b2h) v = 0.01f * (rng.uni() - 0.5f);
    for (auto &v : bqh) v = 0.01f * (rng.uni() - 0.5f);
    auto to16 = [](float v) {
        const uint32_t u = f32_bits(v);
        const uint32_t e = ((u >> 23) & 0xff) - 127 + 15;
        return uint16_t(((u >> 16) & 0x8000) | (e << 10) | ((u >> 13) & 0x3ff));
    };
    std::vector<uint16_t> w1h(size_t(kD) * kFF), b1h(kFF), w2h(size_t(kFFDown) * kD),
            wqh(size_t(kD) * kD);
    for (auto &v : w1h) v = to16(0.02f * (rng.uni() - 0.5f));
    for (auto &v : b1h) v = to16(0.01f * (rng.uni() - 0.5f));
    for (auto &v : w2h) v = to16(0.02f * (rng.uni() - 0.5f));
    for (auto &v : wqh) v = to16(0.02f * (rng.uni() - 0.5f));

    // VAE_WEIGHTS=<vae_dir>: use the *real* w1/w2/bias/norm/scale of block 0 instead
    // of random ones (only one block is built: ~256 MB, not the 4.84 GB image).
    // This separates "the race needs the real data distribution" from "it needs the
    // Runner's allocation set".
    if (const char *wdir = getenv("VAE_WEIGHTS")) {
        vae::VaeWeights vw;
        std::string err;
        const double t0 = now_ms();
        if (!vae::build(wdir, vw, 1, 8, err)) die("weights: %s", err.c_str());
        const float *f = vw.s.data();
        std::memcpy(w1h.data(), vw.w.data() + vae::off_w1(0) / 2, w1h.size() * 2);
        std::memcpy(w2h.data(), vw.w.data() + vae::off_w2(0) / 2, w2h.size() * 2);
        std::memcpy(b1h.data(), vw.b_ff1_f16.data(), b1h.size() * 2);
        std::memcpy(b2h.data(), f + vae::soff_bff2(0) / 4, size_t(kD) * 4);
        std::memcpy(wn1h.data(), f + vae::soff_norm1(0) / 4, size_t(kD) * 4);
        std::memcpy(wn2h.data(), f + vae::soff_norm2(0) / 4, size_t(kD) * 4);
        std::memcpy(sc1h.data(), f + vae::soff_scale1(0) / 4, size_t(kD) * 4);
        std::memcpy(sc2h.data(), f + vae::soff_scale2(0) / 4, size_t(kD) * 4);
        logf("  real weights: block 0 of %s built in %.1f s (w1/w2/bias/norm/scale)", wdir,
                (now_ms() - t0) / 1000.0);
    }

    copy_h2d(c, h.p, hh.data(), hn * 4);
    copy_h2d(c, wn1.p, wn1h.data(), size_t(kD) * 4);
    copy_h2d(c, wn2.p, wn2h.data(), size_t(kD) * 4);
    copy_h2d(c, wq.p, wqh.data(), wqh.size() * 2);
    copy_h2d(c, bq.p, bqh.data(), size_t(kD) * 4);
    copy_h2d(c, w1.p, w1h.data(), w1h.size() * 2);
    copy_h2d(c, b1.p, b1h.data(), b1h.size() * 2);
    copy_h2d(c, w2.p, w2h.data(), w2h.size() * 2);
    copy_h2d(c, b2.p, b2h.data(), size_t(kD) * 4);
    copy_h2d(c, o.p, oh.data(), hn * 4);
    copy_h2d(c, sc1.p, sc1h.data(), size_t(kD) * 4);
    copy_h2d(c, sc2.p, sc2h.data(), size_t(kD) * 4);
    submit_wait(c);
    logf("ffn_race: rows=%d iters=%d mode=%d (random weights, no model dir)", rows, iters, mode);

    // VAE_FILL_GIB: push the card into the memory-pressure regime the real
    // pipeline lives in (6.7 GiB of fixed buffers on an 8 GiB A750).  The driver
    // then has to migrate/evict pages, which is a plausible source of a stale RAW.
    {
        const int fill = getenv("VAE_FILL_GIB") ? atoi(getenv("VAE_FILL_GIB")) : 0;
        size_t got = 0;
        for (int g = 0; g < fill; ++g) {
            ze_device_mem_alloc_desc_t dd = {ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
            void *p = nullptr;
            const size_t n = size_t(1) << 30;
            if (zeMemAllocDevice(z.ctx, &dd, n, 4096, c.dev, &p) != ZE_RESULT_SUCCESS) {
                logf("  fill: stopped at %zu GiB (out of device memory)", got >> 30);
                break;
            }
            fill_zero(c, p, n);
            submit_wait(c);
            got += n;
        }
        if (got) logf("  fill: %zu GiB of dummy device memory touched", got >> 30);
    }

    // VAE_H_FILE=<file>: use a real post-set_z h (dumped by vae_jit_probe) instead
    // of random activations -- the last difference to the Runner's minimal chain.
    if (const char *hp = getenv("VAE_H_FILE")) {
        if (FILE *f = fopen(hp, "rb")) {
            const size_t got = fread(hh.data(), 4, hh.size(), f);
            fclose(f);
            const double t0 = now_ms();
            copy_h2d(c, h.p, hh.data(), hn * 4);
            submit_wait(c);
            logf("  real h: %zu/%zu floats from %s (%.0f ms)", got, hh.size(), hp, now_ms() - t0);
        } else {
            logf("  VAE_H_FILE=%s: cannot open, keeping random h", hp);
        }
    }

    // the two candidate A images, on the host
    std::vector<float> a_n1, a_n2;
    ref_rms_norm(hh, wn1h, rows, kD, 1e-5f, a_n1);
    ref_rms_norm(hh, wn2h, rows, kD, 1e-5f, a_n2);

    // mode 3: the minimal block chain found by bisection (RESEARCH §16.9.7):
    //   res_rms / rms_norm -> k_res -> rms_norm(norm2) -> w1 -> silu -> w2
    // i.e. residual + norm + FFN, with qkv / attention / o GEMMs removed (they only
    // add cache pressure; they are not needed to reproduce).
    std::vector<uint8_t> base_ff1, base_sw, base_ff2;
    int events = 0, hits = 0;
    if (mode == 6 || mode == 7) {
        // ff2 is the fused producer's delta; with no w2 in this chain it stays
        // constant, so give it a defined value (it is the h update).
        std::vector<float> d(hn);
        for (auto &v : d) v = 0.02f * (rng.uni() - 0.5f);
        copy_h2d(c, ff2.p, d.data(), hn * 4);
        submit_wait(c);
        std::vector<uint8_t> base;
        for (int it = 0; it < iters; ++it) {
            copy_h2d(c, h.p, hh.data(), hn * 4);
            submit_wait(c);
            k_res_rms.group_size(256);
            k_res_rms.arg_ptr(0, h.p);
            k_res_rms.arg_ptr(1, ff2.p);
            k_res_rms.arg_ptr(2, sc2.p);
            k_res_rms.arg_ptr(3, wn1.p);
            k_res_rms.arg_ptr(4, norm.p);
            k_res_rms.arg_i32(5, kD);
            k_res_rms.arg_f32(6, 1e-5f);
            launch(c, k_res_rms, uint32_t(rows));
            submit_wait(c);
            if (mode == 6) {
                k_res.group_size(256);
                k_res.arg_ptr(0, h.p);
                k_res.arg_ptr(1, o.p);
                k_res.arg_ptr(2, sc1.p);
                k_res.arg_i32(3, rows * kD);
                k_res.arg_i32(4, kD);
                launch(c, k_res, uint32_t((size_t(rows) * kD / 8 + 255) / 256));
                submit_wait(c);
            }
            k_norm.group_size(256);
            k_norm.arg_ptr(0, h.p);
            k_norm.arg_ptr(1, wn2.p);
            k_norm.arg_ptr(2, norm.p);
            k_norm.arg_i32(3, kD);
            k_norm.arg_f32(4, 1e-5f);
            launch(c, k_norm, uint32_t(rows));
            submit_wait(c);
            g.run_plain(norm.p, w1.p, ff1.p, rows, kD, kFF, 2, 2, 2, 0, b1.p);
            std::vector<uint8_t> f1(size_t(rows) * kFF * 2);
            copy_d2h(c, f1.data(), ff1.p, f1.size());
            submit_wait(c);
            if (it == 0) { base = f1; continue; }
            if (fnv(f1.data(), f1.size()) == fnv(base.data(), base.size())) continue;
            ++events; ++hits;
            logf("  iter %d: ff1 DIFF", it);
            report("ff1", base, f1, kFF, 2);
        }
        logf("%s: %d/%d iterations diverged (%s: res_rms -> %s -> norm2 -> w1)",
                events ? "RACE SEEN" : "clean this run", events, iters - 1,
                mode == 6 ? "5 dispatch" : "4 dispatch", mode == 6 ? "k_res" : "nothing");
        return events ? 1 : 0;
    }
    if (mode == 4) {
        std::vector<uint8_t> base;
        for (int it = 0; it < iters; ++it) {
            copy_h2d(c, h.p, hh.data(), hn * 4);
            submit_wait(c);
            k_norm.group_size(256);
            k_norm.arg_ptr(0, h.p);
            k_norm.arg_ptr(1, wn1.p);
            k_norm.arg_ptr(2, norm.p);
            k_norm.arg_i32(3, kD);
            k_norm.arg_f32(4, 1e-5f);
            launch(c, k_norm, uint32_t(rows));
            submit_wait(c);
            k_res.group_size(256);
            k_res.arg_ptr(0, h.p);
            k_res.arg_ptr(1, o.p);
            k_res.arg_ptr(2, sc1.p);
            k_res.arg_i32(3, rows * kD);
            k_res.arg_i32(4, kD);
            launch(c, k_res, uint32_t((size_t(rows) * kD / 8 + 255) / 256));
            submit_wait(c);
            k_norm.arg_ptr(1, wn2.p);
            launch(c, k_norm, uint32_t(rows));
            submit_wait(c);
            g.run_plain(norm.p, w1.p, ff1.p, rows, kD, kFF, 2, 2, 2, 0, b1.p);
            std::vector<uint8_t> f1(size_t(rows) * kFF * 2);
            copy_d2h(c, f1.data(), ff1.p, f1.size());
            submit_wait(c);
            if (it == 0) { base = f1; continue; }
            if (fnv(f1.data(), f1.size()) == fnv(base.data(), base.size())) continue;
            ++events; ++hits;
            logf("  iter %d: ff1 DIFF", it);
            report("ff1", base, f1, kFF, 2);
        }
        logf("%s: %d/%d iterations diverged (4 dispatch chain: norm1 -> h+=o*sc1 -> norm2 -> w1)",
                events ? "RACE SEEN" : "clean this run", events, iters - 1);
        return events ? 1 : 0;
    }
    if (mode == 3) {
        const bool hash_each = getenv("VAE_HASH_EACH") != nullptr;
        std::map<std::pair<int, int>, std::vector<uint8_t>> base_blk;
        std::vector<uint8_t> base;
        for (int it = 0; it < iters; ++it) {
            copy_h2d(c, h.p, hh.data(), hn * 4);
            submit_wait(c);
            for (int b = 0; b < nblk; ++b) {
                if (b) {   // fused residual + norm1
                    k_res_rms.group_size(256);
                    k_res_rms.arg_ptr(0, h.p);
                    k_res_rms.arg_ptr(1, ff2.p);
                    k_res_rms.arg_ptr(2, sc2.p);
                    k_res_rms.arg_ptr(3, wn1.p);
                    k_res_rms.arg_ptr(4, norm.p);
                    k_res_rms.arg_i32(5, kD);
                    k_res_rms.arg_f32(6, 1e-5f);
                    launch(c, k_res_rms, uint32_t(rows));
                    submit_wait(c);
                } else {
                    k_norm.group_size(256);
                    k_norm.arg_ptr(0, h.p);
                    k_norm.arg_ptr(1, wn1.p);
                    k_norm.arg_ptr(2, norm.p);
                    k_norm.arg_i32(3, kD);
                    k_norm.arg_f32(4, 1e-5f);
                    launch(c, k_norm, uint32_t(rows));
                    submit_wait(c);
                }
                // res1: h += o*scale1 (o is a constant stand-in for the o GEMM)
                k_res.group_size(256);
                k_res.arg_ptr(0, h.p);
                k_res.arg_ptr(1, o.p);
                k_res.arg_ptr(2, sc1.p);
                k_res.arg_i32(3, rows * kD);
                k_res.arg_i32(4, kD);
                launch(c, k_res, uint32_t((size_t(rows) * kD / 8 + 255) / 256));
                submit_wait(c);
                // norm2 -> w1's A
                k_norm.group_size(256);
                k_norm.arg_ptr(0, h.p);
                k_norm.arg_ptr(1, wn2.p);
                k_norm.arg_ptr(2, norm.p);
                k_norm.arg_i32(3, kD);
                k_norm.arg_f32(4, 1e-5f);
                launch(c, k_norm, uint32_t(rows));
                submit_wait(c);
                g.run_plain(norm.p, w1.p, ff1.p, rows, kD, kFF, 2, 2, 2, 0, b1.p);
                k_silu.group_size(256);
                k_silu.arg_ptr(0, ff1.p);
                k_silu.arg_ptr(1, sw.p);
                k_silu.arg_i32(2, kFFDown);
                launch(c, k_silu, uint32_t((kFFDown / 4 + 255) / 256), uint32_t(rows));
                submit_wait(c);
                g.run_plain(sw.p, w2.p, ff2.p, rows, kFFDown, kD, 2, 2, 0, 0, b2.p);
                if (hash_each) {
                    std::vector<uint8_t> hb(size_t(rows) * kFF * 2);
                    copy_d2h(c, hb.data(), ff1.p, hb.size());
                    submit_wait(c);
                    auto key = std::make_pair(it, b);
                    if (it == 0) base_blk[key] = hb;
                    else {
                        auto f = base_blk.find(key);
                        if (f != base_blk.end()
                                && fnv(hb.data(), hb.size()) != fnv(f->second.data(), f->second.size())) {
                            ++events;
                            ++hits;
                            logf("  iter %d block %d: ff1 DIFF (per-block hash)", it, b);
                            report("ff1", f->second, hb, kFF, 2);
                        }
                    }
                }
            }
            std::vector<uint8_t> f1(size_t(rows) * kFF * 2);
            copy_d2h(c, f1.data(), ff1.p, f1.size());
            submit_wait(c);
            if (it == 0) { base = f1; continue; }
            if (fnv(f1.data(), f1.size()) == fnv(base.data(), base.size())) continue;
            ++events;
            ++hits;
            logf("  iter %d: ff1 DIFF", it);
            report("ff1", base, f1, kFF, 2);
        }
        logf("%s: %d/%d iterations diverged (minimal chain: %d block(s)/iter)", events ? "RACE SEEN"
                : "clean this run", events, iters - 1, nblk);
        return events ? 1 : 0;
    }
    for (int it = 0; it < iters; ++it) {
        // producer #1: norm1 contents
        k_norm.group_size(256);
        k_norm.arg_ptr(0, h.p);
        k_norm.arg_ptr(1, wn1.p);
        k_norm.arg_ptr(2, norm.p);
        k_norm.arg_i32(3, kD);
        k_norm.arg_f32(4, 1e-5f);
        launch(c, k_norm, uint32_t(rows));
        submit_wait(c);
        if (mode != 1) {
            // a GEMM reads norm (the q/k/v stage), so the lines are hot in cache
            g.run_plain(norm.p, wq.p, q.p, rows, kD, kD, 2, 2, 0, 0, bq.p);
            // ... and then the same buffer is rewritten with norm2 weights
            k_norm.arg_ptr(1, wn2.p);
            launch(c, k_norm, uint32_t(rows));
            submit_wait(c);
        } else {
            k_norm.arg_ptr(1, wn2.p);   // no read in between, no qkv GEMM
            launch(c, k_norm, uint32_t(rows));
            submit_wait(c);
        }
        void *a_w1 = norm.p;
        if (mode == 2) {
            copy_d2d(c, normcp.p, norm.p, hn * 2);
            submit_wait(c);
            a_w1 = normcp.p;
        }
        // the GEMM under test
        g.run_plain(a_w1, w1.p, ff1.p, rows, kD, kFF, 2, 2, 2, 0, b1.p);
        if (mode != 1) {
            k_silu.group_size(256);
            k_silu.arg_ptr(0, ff1.p);
            k_silu.arg_ptr(1, sw.p);
            k_silu.arg_i32(2, kFFDown);
            launch(c, k_silu, uint32_t((kFFDown / 4 + 255) / 256), uint32_t(rows));
            submit_wait(c);
            g.run_plain(sw.p, w2.p, ff2.p, rows, kFFDown, kD, 2, 2, 0, 0, b2.p);
        }

        std::vector<uint8_t> f1(size_t(rows) * kFF * 2), s1(size_t(rows) * kFFDown * 2),
                d1(size_t(rows) * kD * 4);
        copy_d2h(c, f1.data(), ff1.p, f1.size());
        submit_wait(c);
        if (mode != 1) {
            copy_d2h(c, s1.data(), sw.p, s1.size());
            submit_wait(c);
            copy_d2h(c, d1.data(), ff2.p, d1.size());
            submit_wait(c);
        }
        if (it == 0) {
            base_ff1 = f1;
            base_sw = s1;
            base_ff2 = d1;
            continue;
        }
        const bool d_ff1 = fnv(f1.data(), f1.size()) != fnv(base_ff1.data(), base_ff1.size());
        const bool d_sw = mode != 1 && fnv(s1.data(), s1.size()) != fnv(base_sw.data(), base_sw.size());
        const bool d_ff2 = mode != 1 && fnv(d1.data(), d1.size()) != fnv(base_ff2.data(), base_ff2.size());
        if (!(d_ff1 || d_sw || d_ff2)) continue;
        ++events;
        logf("  iter %d: ff1 %s sw %s ff2 %s", it, d_ff1 ? "DIFF" : "=", d_sw ? "DIFF" : "=",
                d_ff2 ? "DIFF" : "=");
        if (d_ff1) report("ff1", base_ff1, f1, kFF, 2);
        if (d_sw) report("sw", base_sw, s1, kFFDown, 2);
        if (d_ff2) report("ff2", base_ff2, d1, kD, 4);
        // fingerprint: does the wrong ff1 match the norm1-based GEMM?  (the A that
        // was in the buffer *before* the rewrite)
        if (d_ff1) {
            const uint16_t *cur = reinterpret_cast<const uint16_t *>(f1.data());
            const uint16_t *bas = reinterpret_cast<const uint16_t *>(base_ff1.data());
            int shown = 0;
            for (int r = 0; r < rows && shown < 4; ++r) {
                int cols_shown = 0;
                for (int cc = 0; cc < kFF && cols_shown < 2; ++cc) {
                    const size_t idx = size_t(r) * kFF + cc;
                    if (cur[idx] == bas[idx]) continue;
                    const double p1 = ref_gemm_row(a_n1, w1h, r, kD, kFF, cc, h2f(b1h[cc]));
                    const double p2 = ref_gemm_row(a_n2, w1h, r, kD, kFF, cc, h2f(b1h[cc]));
                    logf("      [fingerprint] (r%d c%d) got %.6g base %.6g | norm1-ref %.6g "
                         "(d %.2e) norm2-ref %.6g (d %.2e) -> %s", r, cc, h2f(cur[idx]),
                            h2f(bas[idx]), p1, std::fabs(p1 - h2f(cur[idx])), p2,
                            std::fabs(p2 - h2f(cur[idx])),
                            std::fabs(p1 - h2f(cur[idx])) < std::fabs(p2 - h2f(cur[idx]))
                                    ? "read the PRE-REWRITE (norm1) A"
                                    : "read the new (norm2) A");
                    ++cols_shown;
                }
                shown += cols_shown != 0;
            }
            ++hits;
        }
    }
    logf("%s: %d/%d iterations diverged (%d ff1 hits)", events ? "RACE SEEN" : "clean this run",
            events, iters - 1, hits);
    return events ? 1 : 0;
}
