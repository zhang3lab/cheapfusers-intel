// vae_attn_bench.cpp -- how fast is the VAE's (naive) full-attention kernel?
// One clip = 36 blocks x one attention; the decode budget for attention is ~3 s
// per card, i.e. ~30 TF/s over 36*110 calls of 2.64e10 FLOP.
#include <cmath>
#include <cstdio>
#include <vector>

#include "l0.h"
#include "rt.h"

int main(int argc, char **argv) {
    const int rows = argc > 1 ? atoi(argv[1]) : 1797;
    const int heads = argc > 2 ? atoi(argv[2]) : 32;
    const int dh = argc > 3 ? atoi(argv[3]) : 64;
    const int iters = argc > 4 ? atoi(argv[4]) : 10;
    Ze z;
    z.init(1);
    Card &c = z.cards[0];
    Module mod;
    mod.load(z, c.dev, "build/kernels/vae_dg2.bin");
    Kernel k{mod.kernel("vae_attn")};
    const size_t n = size_t(rows) * heads * dh;
    Buf q, kk, v, o;
    q.dev_alloc(z, c.dev, n * 2, "q");
    kk.dev_alloc(z, c.dev, n * 2, "k");
    v.dev_alloc(z, c.dev, n * 2, "v");
    o.dev_alloc(z, c.dev, n * 2, "o");
    std::vector<uint16_t> h(n);
    Rng rng(3);
    for (auto &x : h) x = f32_to_bf16(0.1f * (rng.uni() - 0.5f));
    copy_h2d(c, q.p, h.data(), n * 2);
    copy_h2d(c, kk.p, h.data(), n * 2);
    copy_h2d(c, v.p, h.data(), n * 2);
    submit_wait(c);
    k.group_size(64);
    k.arg_ptr(0, q.p);
    k.arg_ptr(1, kk.p);
    k.arg_ptr(2, v.p);
    k.arg_ptr(3, o.p);
    k.arg_i32(4, rows);
    k.arg_i32(5, heads);
    k.arg_i32(6, dh);
    k.arg_f32(7, 1.0f / std::sqrt(float(dh)));
    double best = 1e30;
    for (int i = 0; i < iters + 2; ++i) {
        const double t0 = now_ms();
        launch(c, k, rows, heads);
        submit_wait(c);
        const double ms = now_ms() - t0;
        if (i >= 2 && ms < best) best = ms;
    }
    const double flop = 4.0 * double(rows) * rows * dh * heads;   // QK + PV
    logf("vae_attn rows=%d heads=%d dh=%d: %.3f ms -> %.2f TF/s (%.2f GFLOP/call)", rows, heads, dh,
         best, flop / (best * 1e-3) / 1e12, flop / 1e9);
    return 0;
}
