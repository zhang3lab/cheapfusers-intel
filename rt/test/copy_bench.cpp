// copy_bench.cpp -- per-card pinned-host H2D/D2H bandwidth (no oneDNN).
//
// A diagnostic for asymmetric PCIe links: card 3 on this host trains at x1
// Gen3 (~0.7 GB/s) while the other three are x16 Gen3 (~10 GB/s).  The 2026-12-25
// wait investigation is documented in ../RESEARCH_a2a_wait.md.
#include "l0.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

int main() {
    Ze z;
    z.init(4);
    if (z.cards.size() < 4) {
        std::fprintf(stderr, "need 4 cards, found %zu\n", z.cards.size());
        return 1;
    }
    const size_t bytes = 256ull << 20;
    for (int i = 0; i < 4; ++i) {
        Card &card = z.cards[i];
        Buf host, dev;
        host.host_alloc(z, bytes, "copybench_host");
        dev.dev_alloc(z, card.dev, bytes, "copybench_dev");
        std::memset(host.p, 0x5a, bytes);
        copy_h2d(card, dev.p, host.p, bytes);
        submit_wait(card);
        copy_d2h(card, host.p, dev.p, bytes);
        submit_wait(card);
        double best_h = 1e9, best_d = 1e9;
        for (int it = 0; it < 3; ++it) {
            double t0 = now_sec();
            copy_h2d(card, dev.p, host.p, bytes);
            submit_wait(card);
            best_h = std::min(best_h, now_sec() - t0);
            t0 = now_sec();
            copy_d2h(card, host.p, dev.p, bytes);
            submit_wait(card);
            best_d = std::min(best_d, now_sec() - t0);
        }
        std::printf("card %d (%s): H2D %.2f GB/s, D2H %.2f GB/s\n", i, card.name.c_str(),
                bytes / best_h / 1e9, bytes / best_d / 1e9);
    }
    z.shutdown();
    return 0;
}
