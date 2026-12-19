// vae_det_test.cpp -- is the VAE block bit-reproducible, and if not, in which stage?
//
// RESEARCH §16.7: two runs of the same binary disagree from a random block onward
// (~1e-4 relative in h), which breaks the "same decode twice, bitwise" acceptance.
// The GEMM was ruled out (test/gemm_det_test.cpp: 40 iterations with varying GPU
// state are bit-identical), so this probe repeats ONE truncated block in-process and
// compares every intermediate buffer bitwise -- an in-process repro is what makes
// bisection possible at all.
//
//   ./build/vae_det_test <vae_dir> <x_out_48.npy> [iters] [dbg_stop] [clip]
//     dbg_stop: -1 = whole block, 0 = after norm1, 1 = after qkv GEMMs, 2 = after pad,
//               3 = after attention, 4 = after the o GEMM, 5 = after res1+norm2,
//               6 = after w1, 7 = after silu (i.e. before the w2 GEMM)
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

uint64_t fnv(const void *p, size_t n) {
    const uint8_t *b = static_cast<const uint8_t *>(p);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <vae_dir> <x_out_48.npy> [iters] [dbg_stop] [clip]\n", argv[0]);
        return 2;
    }
    const std::string vae_dir = argv[1], npy_path = argv[2];
    const int iters = argc > 3 ? atoi(argv[3]) : 8;
    const int stop = argc > 4 ? atoi(argv[4]) : -1;
    const int clip = argc > 5 ? atoi(argv[5]) : 0;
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
    R.dbg_stop = stop;
    R.dbg_skip = getenv("VAE_SKIP") ? atoi(getenv("VAE_SKIP")) : 0;

    std::vector<float> z(size_t(vae::kLatent) * vae::kLatFrames * vae::kLatH * vae::kLatW);
    vae::unpatchify(rows.f32(), z.data());

    // every buffer a block touches, with its per-clip size in floats
    struct B { const char *name; Buf *buf; size_t n; };
    // hash only the live rows: the tail of each buffer is warmup leftovers, and a
    // divergence there could only come from an out-of-bounds write
    const size_t rows_f = getenv("VAE_DET_ALLROWS") ? size_t(vae::kMaxRows) : size_t(R.rows);
    std::vector<B> bv = {
        {"h", &R.h, rows_f * vae::Runner::kD},
        {"norm", &R.norm, rows_f * vae::Runner::kD / 2},          // f16
        {"q", &R.q, rows_f * vae::Runner::kD},
        {"k", &R.k, rows_f * vae::Runner::kD},
        {"v", &R.v, rows_f * vae::Runner::kD},
        {"attn", &R.attn, rows_f * vae::Runner::kD / 2},          // f16
        {"o", &R.o, rows_f * vae::Runner::kD},
        {"ff1", &R.ff1, rows_f * vae::Runner::kFF / 2},           // f16
        {"sw", &R.sw, rows_f * vae::Runner::kFFDown / 2},         // f16
        {"ff2", &R.ff2, rows_f * vae::Runner::kD},
    };
    std::vector<B> &bufs = bv;
    // NOTE: dbg16 is hooked in after init (its size depends on the runner)
    const int nb = int(bufs.size());
    std::vector<std::vector<uint8_t>> host(nb);
    std::vector<std::vector<uint64_t>> hist(iters, std::vector<uint64_t>(nb, 0));
    std::vector<std::vector<uint8_t>> first_img(nb);   // iteration 0, for byte diffs
    std::vector<std::vector<uint64_t>> block_h(iters, std::vector<uint64_t>(64, 0));

    // baseline h so every iteration starts from the same state
    R.set_z(z.data(), 0, 0, clip, 1);
    std::vector<float> h0(size_t(R.rows) * vae::Runner::kD);
    copy_d2h(card, h0.data(), R.h.p, h0.size() * 4);
    submit_wait(card);

    // `VAE_DET_BLOCKS` chains that many blocks per iteration (the pipeline runs 36)
    const int nblocks = getenv("VAE_DET_BLOCKS") ? atoi(getenv("VAE_DET_BLOCKS")) : 1;
    logf("probe: %d iters, %d block(s)/iter, dbg_stop=%d, rows=%d", iters, nblocks, stop, R.rows);
    for (int it = 0; it < iters; ++it) {
        copy_h2d(card, R.h.p, h0.data(), h0.size() * 4);
        submit_wait(card);
        R.res_pending = false;
        for (int b = 0; b < nblocks; ++b) {
            R.block(b);
            if (getenv("VAE_DET_PERBLOCK")) {
                const size_t n = size_t(R.rows) * vae::Runner::kD * 4;
                std::vector<uint8_t> hb(n);
                copy_d2h(card, hb.data(), R.h.p, n);
                submit_wait(card);
                block_h[it][b] = fnv(hb.data(), n);
            }
        }
        for (int i = 0; i < nb; ++i) {
            host[i].resize(bufs[i].n * 4);
            copy_d2h(card, host[i].data(), bufs[i].buf->p, host[i].size());
            submit_wait(card);
            hist[it][i] = fnv(host[i].data(), host[i].size());
            // is the *observation* itself stable? (a second D2H of the same buffer)
            if (getenv("VAE_DET_DOUBLEREAD")) {
                std::vector<uint8_t> again(host[i].size());
                copy_d2h(card, again.data(), bufs[i].buf->p, again.size());
                submit_wait(card);
                if (std::memcmp(again.data(), host[i].data(), again.size()))
                    logf("    READ UNSTABLE: %s (two back-to-back D2H differ)", bufs[i].name);
            }
            // where exactly does a divergence sit? (first/last differing byte, count)
            if (it > 0 && hist[it][i] != hist[0][i]) {
                size_t first = host[i].size(), last = 0, nd = 0;
                for (size_t k = 0; k < host[i].size(); ++k)
                    if (host[i][k] != first_img[i][k]) {
                        if (first == host[i].size()) first = k;
                        last = k;
                        ++nd;
                    }
                logf("    %s differs: %zu/%zu bytes, first at %zu (%.2f%% of %.1f MB), last %zu",
                     bufs[i].name, nd, host[i].size(), first,
                     100.0 * double(first) / double(host[i].size()),
                     double(host[i].size()) / 1048576.0, last);
            }
            if (it == 0) first_img[i] = host[i];
        }
        if (getenv("VAE_DET_VERBOSE")) logf("    iter %d  h %016llx  ff2 %016llx", it,
                                            (unsigned long long)hist[it][0],
                                            (unsigned long long)hist[it][9]);
    }
    if (getenv("VAE_DET_PERBLOCK")) {
        for (int it = 1; it < iters; ++it) {
            int first = -1;
            for (int b = 0; b < nblocks; ++b)
                if (block_h[it][b] != block_h[0][b]) { first = b; break; }
            logf("  iter %d: first differing block %d", it, first);
        }
    }
    int bad_stages = 0;
    for (int i = 0; i < nb; ++i) {
        int first = -1;
        for (int it = 1; it < iters; ++it)
            if (hist[it][i] != hist[0][i]) { first = it; break; }
        if (first >= 0) ++bad_stages;
        logf("  %-5s %s  fnv %016llx%s", bufs[i].name,
             first < 0 ? "stable  " : "VARIES  ", (unsigned long long)hist[0][i],
             first < 0 ? "" : fmt("  first differs at iter %d", first).c_str());
    }
    logf("%s", bad_stages ? "PROBE: nondeterminism reproduced in-process"
                          : "PROBE: all buffers bit-stable in-process");
    return bad_stages ? 1 : 0;
}
