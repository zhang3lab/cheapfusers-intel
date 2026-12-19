// vae_attn_prod_bench.cpp -- can the denoiser's D128/bf16 attention kernel cover
// the VAE's attention if the VAE's 64-dim heads are zero-padded to 128?
//
// One VAE block = 32 heads x 1797 tokens (57 key tiles, 29 query panels).  The
// kernel is unchanged: per-head q/k/v planes, 64 queries x 32 keys, `whole`
// variant (full attention, no checkpoint).  Only the shapes fed to it differ.
#include <cmath>
#include <cstdio>

#include "attn.h"
#include "l0.h"
#include "rt.h"

int main(int argc, char **argv) {
    const int rows = argc > 1 ? atoi(argv[1]) : 1797;
    const int heads = argc > 2 ? atoi(argv[2]) : 32;
    const int iters = argc > 3 ? atoi(argv[3]) : 20;
    const char *bins = argc > 4 ? argv[4] : "build/den";
    const int dh = 128;                       // prod kernel is D128
    const int blocks = (rows + 63) / 64;      // 64-query panels
    const int tiles = (rows + 31) / 32;       // 32-key tiles
    const size_t panel = size_t(64) * dh * 2; // 16 KiB
    const size_t kv_plane = size_t(1024) * 32 * dh * 2;  // 8 MiB
    Ze z;
    z.init(1);
    Card &c = z.cards[0];
    Attn a;
    a.load(z, c, bins, Kernel{});
    Buf q, k, v, o, state, ml, den;
    q.dev_alloc(z, c.dev, size_t(blocks) * panel, "q");
    k.dev_alloc(z, c.dev, kv_plane, "k");
    v.dev_alloc(z, c.dev, kv_plane, "v");
    o.dev_alloc(z, c.dev, size_t(blocks) * panel, "o");
    state.dev_alloc(z, c.dev, size_t(blocks) * 4096 * 4, "state");
    ml.dev_alloc(z, c.dev, size_t(blocks) * 64 * 4, "ml");
    den.dev_alloc(z, c.dev, size_t(blocks) * 64 * 4, "den");
    AttnHead h;
    h.q = q.p;
    h.k = k.p;
    h.v = v.p;
    h.o = o.p;
    h.state = state.p;
    h.ml = ml.p;
    h.den = den.p;
    double best = 1e30;
    for (int it = 0; it < iters + 2; ++it) {
        const double t0 = now_ms();
        // all heads are independent: issue them back-to-back on one command list
        // (no barrier, no host wait between) so the GPU can overlap the small
        // 29-workgroup dispatches; one wait at the end.
        for (int hd = 0; hd < heads; ++hd) a.whole(c, h, blocks, tiles);
        submit_wait(c);
        const double ms = now_ms() - t0;
        if (it >= 2 && ms < best) best = ms;
    }
    // useful FLOPs = 2*N^2*dh*heads for QK + the same for PV (d=64, not 128)
    const double flop = 4.0 * double(rows) * rows * 64.0 * heads;
    logf("prod_whole D128 rows=%d heads=%d blocks=%d tiles=%d: %.2f ms/block  "
         "-> %.2f TF/s (useful)  %.1f s/card for 36 blocks x 110 clips",
         rows, heads, blocks, tiles, best, flop / (best * 1e-3) / 1e12,
         best * 36.0 * 110.0 / 1000.0);
    return 0;
}
