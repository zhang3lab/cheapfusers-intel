// vae_jit_probe.cpp -- where exactly does the VAE block chain stop being
// bit-reproducible, and how big is the difference?  (RESEARCH §16.8)
//
// vae_det_test answers "does it jitter / which buffer".  This probe is the next
// level down: it hashes *every* activation buffer after *every* block of an
// n-block chain, compares each iteration against the first one per (block,
// buffer), and for a mismatch prints the row/column structure and the magnitude
// of the difference -- that is what separates a stale row band from a rounding
// flip.
//
//   ./build/vae_jit_probe <vae_dir> <x_out_48.npy> [iters] [nblocks] [block0]
//     VAE_JIT_ONLY=h,ff1      hash only these buffers (cheaper observation)
//     VAE_JIT_RESTORE_ALL=1   restore every buffer (not just h) at iteration start
//     VAE_JIT_RESTORE_FF2=1   restore ff2 too (isolates "carried pending residual")
//     VAE_JIT_NOZERO=1        keep the warm-up contents of the non-h buffers
//     VAE_JIT_NODIFF=1        hashes only (no per-element diff report)
//     VAE_JIT_DUMP=<file>     one line per (iter, block, buffer) hash
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "gemm.h"
#include "l0.h"
#include "real_io.h"
#include "rt.h"
#include "vae_run.h"

namespace {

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

struct B {
    const char *name;
    Buf *buf;
    size_t bytes;    // live bytes
    int f16;
    int cols;
};

double eval(const B &b, const uint8_t *p, size_t i) {
    if (b.f16) {
        uint16_t h;
        std::memcpy(&h, p + i * 2, 2);
        return h2f(h);
    }
    float v;
    std::memcpy(&v, p + i * 4, 4);
    return v;
}

void report_diff(const B &b, const std::vector<uint8_t> &base, const std::vector<uint8_t> &cur) {
    const int es = b.f16 ? 2 : 4;
    const size_t n = b.bytes / es;
    size_t first = SIZE_MAX, nd = 0, maxi = 0;
    double maxabs = 0, maxrel = 0;
    int nonfinite = 0;
    std::vector<size_t> rowcnt;   // differing elements per row
    size_t cmin = SIZE_MAX, cmax = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::memcmp(&base[i * es], &cur[i * es], es)) continue;
        if (first == SIZE_MAX) first = i;
        ++nd;
        const size_t r = i / b.cols;
        if (rowcnt.size() <= r) rowcnt.resize(r + 1, 0);
        ++rowcnt[r];
        if (r == first / b.cols) {
            const size_t c = i % b.cols;
            if (c < cmin) cmin = c;
            if (c > cmax) cmax = c;
        }
        const double va = eval(b, cur.data(), i), vb = eval(b, base.data(), i);
        if (!std::isfinite(va) || !std::isfinite(vb)) { ++nonfinite; continue; }
        const double d = std::fabs(va - vb);
        const double rel = d / std::max(1e-30, std::fabs(vb));
        if (d > maxabs) { maxabs = d; maxi = i; }
        maxrel = std::max(maxrel, rel);
    }
    if (first == SIZE_MAX) return;
    logf("      %s: %zu/%zu elems differ (%.3f%%), first (row %zu col %zu) got %.9g want %.9g",
            b.name, nd, n, 100.0 * double(nd) / double(n), first / b.cols, first % b.cols,
            eval(b, cur.data(), first), eval(b, base.data(), first));
    logf("         max|d| %.4g (rel %.3g) at (row %zu col %zu); nonfinite %d; row %zu cols "
         "%zu..%zu differ",
            maxabs, maxrel, maxi / b.cols, maxi % b.cols, nonfinite, first / b.cols, cmin, cmax);
    // the row structure: a stale-A read is a band of whole rows, a rounding flip
    // is scattered single elements
    size_t nrow_full = 0, nrow_part = 0, nrow_any = 0;
    std::string rl;
    for (size_t r = 0; r < rowcnt.size(); ++r) {
        if (!rowcnt[r]) continue;
        ++nrow_any;
        if (rowcnt[r] == size_t(b.cols)) ++nrow_full; else ++nrow_part;
        if (nrow_any <= 8) rl += fmt(" r%zu:%zu", r, rowcnt[r]);
    }
    logf("         rows touched %zu (%zu full, %zu partial)%s%s", nrow_any, nrow_full, nrow_part,
            rl.c_str(), nrow_any > 8 ? " ..." : "");
}

inline float f16r(float v) { return float(_Float16(v)); }

// emulate vae_rms_norm: y_i = f16(x_i * rsqrt(mean(x^2)+eps) * w_i)
std::vector<float> ref_norm(const float *x, const float *w, int K, float eps) {
    double ss = 0;
    for (int i = 0; i < K; ++i) ss += double(x[i]) * x[i];
    const float inv = float(1.0 / std::sqrt(ss / K + eps));
    std::vector<float> y(K);
    for (int i = 0; i < K; ++i) y[i] = f16r(x[i] * inv * w[i]);
    return y;
}

// one w1 output element: sum_k A[k]*W[k][c] + bias, in double (order is not the
// GPU's, but 1e-7 relative is far below the difference we are fingerprinting)
double ref_gemm(const std::vector<float> &A, const uint16_t *W, int N, int K, int c, float bias) {
    double s = 0;
    for (int k = 0; k < K; ++k) s += double(A[k]) * double(h2f(W[size_t(k) * N + c]));
    return s + double(bias);
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <vae_dir> <x_out_48.npy> [iters] [nblocks] [block0]\n", argv[0]);
        return 2;
    }
    const std::string vae_dir = argv[1], npy_path = argv[2];
    const int iters = argc > 3 ? atoi(argv[3]) : 6;
    const int nblocks = argc > 4 ? atoi(argv[4]) : 2;
    const int block0 = argc > 5 ? atoi(argv[5]) : 0;
    const bool restore_all = getenv("VAE_JIT_RESTORE_ALL") != nullptr;
    const bool restore_ff2 = getenv("VAE_JIT_RESTORE_FF2") != nullptr;
    const bool nozero = getenv("VAE_JIT_NOZERO") != nullptr;
    const bool nodiff = getenv("VAE_JIT_NODIFF") != nullptr;
    const int double_read = getenv("VAE_JIT_DOUBLEREAD") ? atoi(getenv("VAE_JIT_DOUBLEREAD")) : 0;
    // VAE_JIT_VERIFY=1: when ff1 differs, fingerprint *which* A the GEMM read, by
    // recomputing the w1 GEMM on the host from the candidate A images:
    //   cur  = the norm2 the GEMM should have read (dumped after the block)
    //   prev = the previous block's norm2 (= rmsnorm(h at this block's start))
    //   n1   = this block's norm1, i.e. the content of `norm` right before k_norm
    const bool verify = getenv("VAE_JIT_VERIFY") != nullptr;
    // VAE_JIT_CONFIRM=1: when a buffer differs, read it a *second* way -- copy it on
    // the GPU with a compute kernel, then D2H the copy.  If the kernel's view equals
    // the baseline while the direct D2H did not, the first read was premature and
    // the buffer itself is fine; if both views agree on the "different" content, the
    // writer really produced that content.
    const bool confirm = getenv("VAE_JIT_CONFIRM") != nullptr;
    // VAE_JIT_HASH_INPUTS=1: when ff1 differs, hash every input of that GEMM (A =
    // norm, W = w1[b], bias = b1[b]) and recompute the differing element on the
    // host from the A that is in memory *now*.  If A/W/bias all hash to the same
    // values as in iteration 0 but the host reference reproduces iteration 0's ff1
    // while the GEMM wrote something else, the GEMM did not read this A.
    const bool hash_inputs = getenv("VAE_JIT_HASH_INPUTS") != nullptr;
    std::map<std::pair<int, int>, uint64_t> in_base;   // (block, which) -> hash
    const std::string only = getenv("VAE_JIT_ONLY") ? getenv("VAE_JIT_ONLY") : "";
    std::string err;

    NpyArray rows;
    if (!npy_read(npy_path, rows, err)) die("%s: %s", npy_path.c_str(), err.c_str());
    Ze ze;
    ze.init(1);
    Card &card = ze.cards[0];
    Gemm g;
    g.init(card, ze.driver, ze.ctx);
    vae::Runner R;
    if (!R.init(ze, card, g, vae_dir, "build/kernels/vae_dg2.bin", 16, err))
        die("runner: %s", err.c_str());
    R.warmup();
    // minimal-chain bisection: VAE_SKIP = the dbg_skip mask of Runner::block()
    // (1 norm1, 2 qkv, 8 pad+attn, 16 o, 32 res1+norm2, 64 w1, 128 silu, 256 w2)
    R.dbg_skip = getenv("VAE_SKIP") ? atoi(getenv("VAE_SKIP")) : 0;
    R.dbg_stop = getenv("VAE_STOP") ? atoi(getenv("VAE_STOP")) : -1;
    if (R.dbg_skip) logf("dbg_skip = %d", R.dbg_skip);

    std::vector<float> z(size_t(vae::kLatent) * vae::kLatFrames * vae::kLatH * vae::kLatW);
    vae::unpatchify(rows.f32(), z.data());
    R.set_z(z.data(), 0, 0, 0, 1);   // one clip: rows = kClipRows = 1824

    const size_t nrows = size_t(R.rows), kD = vae::Runner::kD;
    std::vector<B> bv = {
            {"h", &R.h, nrows * kD * 4, 0, int(kD)},
            {"norm", &R.norm, nrows * kD * 2, 1, int(kD)},
            {"q", &R.q, nrows * kD * 4, 0, int(kD)},
            {"k", &R.k, nrows * kD * 4, 0, int(kD)},
            {"v", &R.v, nrows * kD * 4, 0, int(kD)},
            {"attn", &R.attn, nrows * kD * 2, 1, int(kD)},
            {"o", &R.o, nrows * kD * 4, 0, int(kD)},
            {"ff1", &R.ff1, nrows * vae::Runner::kFF * 2, 1, int(vae::Runner::kFF)},
            {"sw", &R.sw, nrows * vae::Runner::kFFDown * 2, 1, int(vae::Runner::kFFDown)},
            {"ff2", &R.ff2, nrows * kD * 4, 0, int(kD)},
    };
    const int nb = int(bv.size());
    auto wanted = [&](const B &b) {
        return only.empty()
                || ("," + only + ",").find(std::string(",") + b.name + ",") != std::string::npos;
    };

    if (!nozero)
        for (int i = 0; i < nb; ++i)
            if (bv[i].buf != &R.h) fill_zero(card, bv[i].buf->p, bv[i].bytes);
    submit_wait(card);

    std::vector<std::vector<uint8_t>> snap(nb);
    for (int i = 0; i < nb; ++i) {
        const bool need = restore_all || bv[i].buf == &R.h
                || (restore_ff2 && bv[i].buf == &R.ff2);
        if (!need) continue;
        snap[i].resize(bv[i].bytes);
        copy_d2h(card, snap[i].data(), bv[i].buf->p, bv[i].bytes);
        submit_wait(card);
    }

    // VAE_DUMP_H=<file>: write the real post-set_z h so that
    // test/vae_ffn_race.cpp mode 3 can run the minimal chain on real activations
    if (const char *hp = getenv("VAE_DUMP_H")) {
        std::vector<float> h0(nrows * kD);
        copy_d2h(card, h0.data(), R.h.p, h0.size() * 4);
        submit_wait(card);
        if (FILE *f = fopen(hp, "wb")) {
            fwrite(h0.data(), 4, h0.size(), f);
            fclose(f);
            logf("wrote %zu h floats to %s", h0.size(), hp);
        }
    }

    // baseline images of iteration 0, one per (block, buffer); keep them only if
    // that fits in ~1.2 GB, otherwise report hashes only
    size_t base_bytes = 0;
    for (int i = 0; i < nb; ++i)
        if (wanted(bv[i])) base_bytes += bv[i].bytes * nblocks;
    const bool keep_base = !nodiff && base_bytes <= (size_t(1200) << 20);
    std::map<std::pair<int, int>, std::vector<uint8_t>> base;
    if (!keep_base && !nodiff)
        logf("(baseline images would need %.1f GB -> hashes only)", base_bytes / 1073741824.0);

    FILE *dump = nullptr;
    if (const char *p = getenv("VAE_JIT_DUMP")) dump = fopen(p, "w");

    std::vector<std::vector<uint64_t>> hash(iters * nblocks, std::vector<uint64_t>(nb, 0));
    int n_events = 0;     // (iteration, block, buffer) hashes that differ from iteration 0
    const size_t hn = nrows * kD;                       // floats in h / ff2
    std::vector<std::vector<float>> hpre(nblocks, std::vector<float>(hn));
    std::vector<float> ff2prev(hn, 0.0f), normcur(nrows * kD);   // normcur: f16 as raw halves
    const float eps = 1e-5f;
    logf("probe: %d iters x %d blocks (blocks %d..%d), rows=%zu, restore_all=%d ff2=%d nozero=%d "
         "only='%s'",
            iters, nblocks, block0, block0 + nblocks - 1, nrows, int(restore_all), int(restore_ff2),
            int(nozero), only.c_str());

    for (int it = 0; it < iters; ++it) {
        for (int i = 0; i < nb; ++i) {
            if (snap[i].empty()) continue;
            if (restore_all || bv[i].buf == &R.h || (restore_ff2 && bv[i].buf == &R.ff2))
                copy_h2d(card, bv[i].buf->p, snap[i].data(), bv[i].bytes);
        }
        submit_wait(card);
        R.res_pending = false;
        R.res_b = 0;
        for (int b = 0; b < nblocks; ++b) {
            if (verify) {
                copy_d2h(card, hpre[b].data(), R.h.p, hn * 4);
                submit_wait(card);
                if (b) {
                    copy_d2h(card, ff2prev.data(), R.ff2.p, hn * 4);
                    submit_wait(card);
                }
            }
            R.block(block0 + b);
            const int idx = it * nblocks + b;
            for (int i = 0; i < nb; ++i) {
                if (!wanted(bv[i])) continue;
                std::vector<uint8_t> img(bv[i].bytes);
                copy_d2h(card, img.data(), bv[i].buf->p, bv[i].bytes);
                submit_wait(card);
                // is the *observation* itself stable?  A kernel's stores that are
                // still dirty in a cache would make the back-to-back copy differ.
                for (int rd = 0; rd < double_read; ++rd) {
                    std::vector<uint8_t> again(bv[i].bytes);
                    copy_d2h(card, again.data(), bv[i].buf->p, bv[i].bytes);
                    submit_wait(card);
                    if (std::memcmp(again.data(), img.data(), again.size())) {
                        size_t nd = 0, fr = SIZE_MAX;
                        for (size_t k = 0; k < again.size(); ++k)
                            if (again[k] != img[k]) { ++nd; if (fr == SIZE_MAX) fr = k; }
                        logf("    READ UNSTABLE iter %d block %d %s: %zu/%zu bytes, first at %zu "
                             "(row %zu col %zu) -- the back-to-back D2H reads differ",
                                it, block0 + b, bv[i].name, nd, again.size(), fr,
                                fr / (bv[i].cols * (bv[i].f16 ? 2 : 4)),
                                (fr % (bv[i].cols * (bv[i].f16 ? 2 : 4))) / (bv[i].f16 ? 2 : 4));
                        img = again;
                    }
                }
                hash[idx][i] = fnv(img.data(), img.size());
                if (dump)
                    fprintf(dump, "%d %d %d %s %016llx\n", it, block0 + b, i, bv[i].name,
                            (unsigned long long)hash[idx][i]);
                if (it == 0) {
                    if (keep_base) base[{b, i}] = img;
                    continue;
                }
                if (hash[idx][i] == hash[b][i]) continue;
                ++n_events;
                logf("  iter %d block %d: %s differs from iter 0", it, block0 + b, bv[i].name);
                auto itb = base.find({b, i});
                if (itb != base.end()) report_diff(bv[i], itb->second, img);
                if (hash_inputs && itb != base.end() && bv[i].buf == &R.ff1) {
                    const int bidx = block0 + b;
                    const size_t nA = size_t(nrows) * vae::Runner::kD;   // f16 elements
                    std::vector<uint8_t> a_h(nA * 2), w_h(size_t(vae::Runner::kD) * vae::Runner::kFF * 2),
                            b_h(size_t(vae::Runner::kFF) * 2);
                    copy_d2h(card, a_h.data(), R.norm.p, a_h.size());
                    submit_wait(card);
                    copy_d2h(card, w_h.data(), R.wimg.w16(vae::off_w1(bidx)), w_h.size());
                    submit_wait(card);
                    copy_d2h(card, b_h.data(), R.bff1b.p, b_h.size());
                    submit_wait(card);
                    const uint64_t hA = fnv(a_h.data(), a_h.size());
                    const uint64_t hW = fnv(w_h.data(), w_h.size());
                    const uint64_t hB = fnv(b_h.data(), b_h.size());
                    for (int which = 0; which < 3; ++which) {
                        const uint64_t hv = which == 0 ? hA : (which == 1 ? hW : hB);
                        auto key = std::make_pair(bidx, which);
                        auto f = in_base.find(key);
                        const char *nm = which == 0 ? "A(norm)" : (which == 1 ? "W(w1)" : "bias(w1)");
                        if (f == in_base.end() || it == 1) { in_base[key] = hv; }
                        logf("      [inputs] b%d %-8s %016llx %s", bidx, nm, (unsigned long long)hv,
                                (f == in_base.end() || it == 1) ? "(first seen)"
                                : (f->second == hv ? "== iteration 0" : "!= iteration 0 !!!"));
                    }
                    // Host-side forensics: the GEMM wrote ff1_wrong while the A in
                    // memory explains ff1_iter0.  Solve for which k of A had to be
                    // stale:  d[c] = sum_k dA[k] * W[k][c]   (d = wrong - correct).
                    // corr_k = <d, W[k,:]> / |W[k,:]|^2  ~= dA[k] when the k's are
                    // near-orthogonal (random or generic weights).
                    const uint16_t *cur = reinterpret_cast<const uint16_t *>(img.data());
                    const uint16_t *bas = reinterpret_cast<const uint16_t *>(itb->second.data());
                    const uint16_t *W = R.vw->w.data() + vae::off_w1(bidx) / 2;
                    const int K = int(vae::Runner::kD), N = int(vae::Runner::kFF);
                    size_t first = SIZE_MAX;
                    for (size_t j = 0; j < size_t(nrows) * N; ++j)
                        if (cur[j] != bas[j]) { first = j; break; }
                    if (first != SIZE_MAX) {
                        const int r = int(first / N);
                        std::vector<double> d(N, 0.0);
                        double dn = 0;
                        for (int c = 0; c < N; ++c) {
                            d[c] = double(h2f(cur[size_t(r) * N + c]))
                                    - double(h2f(bas[size_t(r) * N + c]));
                            dn += d[c] * d[c];
                        }
                        std::vector<double> corr(K, 0.0);
                        std::vector<std::pair<double, int>> rank;
                        for (int k = 0; k < K; ++k) {
                            const uint16_t *wk = W + size_t(k) * N;
                            double s = 0, w2 = 0;
                            for (int c = 0; c < N; ++c) {
                                const double wv = double(h2f(wk[c]));
                                s += d[c] * wv;
                                w2 += wv * wv;
                            }
                            corr[k] = w2 > 0 ? s / w2 : 0.0;
                            rank.push_back({-std::fabs(corr[k]), k});
                        }
                        std::sort(rank.begin(), rank.end());
                        // how much of d do the top-T k's explain?
                        auto explain = [&](int T) {
                            std::vector<double> pred(N, 0.0);
                            for (int t = 0; t < T; ++t) {
                                const int k = rank[t].second;
                                const uint16_t *wk = W + size_t(k) * N;
                                for (int c = 0; c < N; ++c) pred[c] += corr[k] * double(h2f(wk[c]));
                            }
                            double res = 0;
                            for (int c = 0; c < N; ++c) res += (d[c] - pred[c]) * (d[c] - pred[c]);
                            return 1.0 - res / std::max(1e-300, dn);
                        };
                        logf("      [forensics] row %d: |d| rms %.3g, top-1 |corr| %.3g, "
                             "explained by top 1/8/32/128 k: %.3f / %.3f / %.3f / %.3f", r,
                                std::sqrt(dn / N), -rank[0].first, explain(1), explain(8),
                                explain(32), explain(128));
                        // forward test: does the *stage-0* norm row (kept in ncopy by
                        // VAE_DBG_KEEP_A1) reproduce what the GEMM wrote?
                        if (getenv("VAE_DBG_KEEP_A1")) {
                            std::vector<uint8_t> a1(size_t(nrows) * vae::Runner::kD * 2);
                            copy_d2h(card, a1.data(), R.ncopy.p, a1.size());
                            submit_wait(card);
                            const uint16_t *a1r = reinterpret_cast<const uint16_t *>(a1.data())
                                    + size_t(r) * K;
                            const uint16_t *anow = reinterpret_cast<const uint16_t *>(a_h.data())
                                    + size_t(r) * K;
                            auto pred = [&](const uint16_t *arow, int c) {
                                double ssum = 0;
                                for (int k = 0; k < K; ++k)
                                    ssum += double(h2f(arow[k])) * double(h2f(W[size_t(k) * N + c]));
                                return ssum;
                            };
                            // rms over the differing columns only
                            double e_cur = 0, e_n1 = 0;
                            int nd = 0;
                            for (int c = 0; c < N; ++c) {
                                const size_t idx = size_t(r) * N + c;
                                if (cur[idx] == bas[idx]) continue;
                                ++nd;
                                const double got = h2f(cur[idx]);
                                e_cur += (pred(anow, c) - got) * (pred(anow, c) - got);
                                e_n1 += (pred(a1r, c) - got) * (pred(a1r, c) - got);
                            }
                            logf("      [forward] row %d, %d differing cols: rms(A_now - got) %.3e, "
                                 "rms(A_stage0 - got) %.3e -> %s", r, nd, std::sqrt(e_cur / nd),
                                    std::sqrt(e_n1 / nd),
                                    std::sqrt(e_n1 / nd) < std::sqrt(e_cur / nd)
                                            ? "the GEMM read the PRE-REWRITE (stage-0) A row"
                                            : "not the stage-0 row either");
                        }
                        std::string ks;
                        for (int t = 0; t < 12; ++t)
                            ks += fmt(" k%d(dA %.2e)", rank[t].second, corr[rank[t].second]);
                        logf("      [forensics] top-|dA| k:%s", ks.c_str());
                    }
                }
                if (confirm && itb != base.end()) {
                    R.k_copy16.group_size(256);
                    R.k_copy16.arg_ptr(0, bv[i].buf->p);
                    R.k_copy16.arg_ptr(1, R.ncopy.p);
                    R.k_copy16.arg_u64(2, bv[i].bytes / 2);
                    launch(card, R.k_copy16, uint32_t((bv[i].bytes / 2 / 8 + 255) / 256));
                    submit_wait(card);
                    std::vector<uint8_t> via(bv[i].bytes);
                    copy_d2h(card, via.data(), R.ncopy.p, bv[i].bytes);
                    submit_wait(card);
                    const bool via_is_base = !std::memcmp(via.data(), itb->second.data(), via.size());
                    const bool via_is_diff = !std::memcmp(via.data(), img.data(), via.size());
                    logf("      [confirm] kernel-copy read: %s (== baseline: %d, == the direct "
                         "D2H: %d)", via_is_base ? "BASELINE" : (via_is_diff ? "diff-D2H" : "third"),
                            int(via_is_base), int(via_is_diff));
                }
                if (verify && bv[i].buf == &R.ff1 && itb != base.end()) {
                    const int bidx = block0 + b;
                    const size_t n1 = nrows * vae::Runner::kD;
                    std::vector<uint16_t> cur16(bv[i].bytes / 2), base16(bv[i].bytes / 2);
                    std::memcpy(cur16.data(), img.data(), bv[i].bytes);
                    std::memcpy(base16.data(), itb->second.data(), bv[i].bytes);
                    // the norm2 the GEMM should have read, for the fingerprint
                    std::vector<uint16_t> ncur(n1);
                    copy_d2h(card, ncur.data(), R.norm.p, n1 * 2);
                    submit_wait(card);
                    const uint16_t *W = R.vw->w.data() + vae::off_w1(bidx) / 2;
                    const float *n2w = R.vw->s.data() + vae::soff_norm2(bidx) / 4;
                    const float *n1w = R.vw->s.data() + vae::soff_norm1(bidx) / 4;
                    const float *sc2 = R.vw->s.data() + vae::soff_scale2(bidx) / 4;
                    const uint16_t *bias = R.vw->b_ff1_f16.data() + size_t(bidx) * vae::Runner::kFF;
                    std::vector<float> a_n1(n1), a_prev(n1);
                    for (size_t r = 0; r < nrows; ++r) {
                        std::vector<float> x1(n1 / nrows), xh(n1 / nrows);
                        for (int k = 0; k < int(vae::Runner::kD); ++k) {
                            xh[k] = hpre[b][r * kD + k];
                            x1[k] = xh[k] + ff2prev[r * kD + k] * sc2[0];
                        }
                        auto y1 = ref_norm(x1.data(), n1w, int(kD), eps);
                        auto yp = ref_norm(xh.data(), n2w, int(kD), eps);
                        for (int k = 0; k < int(kD); ++k) {
                            a_n1[r * kD + k] = y1[k];
                            a_prev[r * kD + k] = yp[k];
                        }
                    }
                    // pick up to 5 differing columns of the first differing row
                    size_t r0 = 0;
                    for (size_t j = 0; j < cur16.size(); ++j)
                        if (cur16[j] != base16[j]) { r0 = j / vae::Runner::kFF; break; }
                    int shown = 0;
                    for (size_t j = 0; j < cur16.size() && shown < 5; ++j) {
                        if (cur16[j] == base16[j] || j / vae::Runner::kFF != r0) continue;
                        const int c = int(j % vae::Runner::kFF);
                        const double got = h2f(cur16[j]), base_v = h2f(base16[j]);
                        std::vector<float> a_cur(static_cast<size_t>(kD));
                        for (int k = 0; k < int(kD); ++k) a_cur[k] = h2f(ncur[r0 * kD + k]);
                        const double p_cur = ref_gemm(a_cur, W, int(vae::Runner::kFF), int(kD), c,
                                h2f(bias[c]));
                        logf("      [verify] (r %zu c %d) iter0 %g  this %g  || cur %g (d %.2e)  "
                             "norm1 %g (d %.2e)  prev %g (d %.2e)",
                                r0, c, base_v, got, p_cur, std::fabs(p_cur - base_v),
                                ref_gemm(a_n1, W, int(vae::Runner::kFF), int(kD), c, h2f(bias[c])),
                                std::fabs(ref_gemm(a_n1, W, int(vae::Runner::kFF), int(kD), c,
                                                h2f(bias[c])) - got),
                                ref_gemm(a_prev, W, int(vae::Runner::kFF), int(kD), c,
                                        h2f(bias[c])),
                                std::fabs(ref_gemm(a_prev, W, int(vae::Runner::kFF), int(kD), c,
                                                h2f(bias[c])) - got));
                        ++shown;
                    }
                }
            }
        }
    }
    if (dump) fclose(dump);

    logf("---- stability per block ('!' = the hash differs across iterations) ----");
    for (int b = 0; b < nblocks; ++b) {
        std::string line = fmt("  block %2d:", block0 + b);
        for (int i = 0; i < nb; ++i) {
            if (!wanted(bv[i])) continue;
            bool same = true;
            for (int it = 1; it < iters; ++it)
                if (hash[it * nblocks + b][i] != hash[b][i]) same = false;
            line += fmt(" %s%s", same ? "" : "!", bv[i].name);
        }
        logf("%s", line.c_str());
    }
    // A second, more robust count: for every (block, buffer) take the hash that
    // most iterations agree on and count the outliers.  The per-diff report above
    // compares against iteration 0, which can itself be the unlucky one.
    int n_minority = 0;
    for (int b = 0; b < nblocks; ++b)
        for (int i = 0; i < nb; ++i) {
            if (!wanted(bv[i])) continue;
            std::map<uint64_t, int> cnt;
            for (int it = 0; it < iters; ++it) ++cnt[hash[it * nblocks + b][i]];
            int best = 0;
            for (auto &kv : cnt) best = std::max(best, kv.second);
            n_minority += iters - best;
        }
    logf("PROBE: majority-baseline outlier block-executions = %d / %d (buffer-weighted %d / %d)",
            n_minority, iters * nblocks, n_events, iters * nblocks);
    // verdict: the baseline is iteration 0, so "a clean run" only says this sample
    // did not hit the race -- the hit rate is ~5-25 per 60 block-executions
    logf("%s: %d diverged (block, buffer) hashes in %d block-executions "
         "(%d iterations x %d blocks, baseline = iteration 0)",
            n_events ? "PROBE: nondeterminism seen" : "PROBE: clean this run",
            n_events, iters * nblocks, iters, nblocks);
    return n_events ? 1 : 0;
}
