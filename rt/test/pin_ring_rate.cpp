// pin_ring_rate.cpp -- what makes PinnedStage's producer slow?
//
// REAL_INPUT.md measures the pinned ring producer at 0.34 GB/s, ~60 % of the
// crd real step, while a plain `memcpy(pinned, pageable, 511 MB)` in
// test/pin_copy_test runs at 9.8 GB/s on the same box.  So the cost is not the
// copy instruction and not the pinned mapping: this program reproduces the ring
// pattern and toggles the suspects one at a time.
//
//   ./build/pin_ring_rate <src_gib> <win_mb> <layers> <cards> <h2d> [thr]
//     src_gib : pageable+THP reservoir size (real run: 26.9 GiB)
//     win_mb  : per-layer miss window, i.e. one ring buffer (real run: 548 MB)
//     layers  : fills (real run: 50, plus one more for the next step)
//     cards   : producer threads, one per card, all reading the SAME reservoir
//               layer (exactly what 3 cards do) - each has its own 2 buffers
//     h2d     : 0 = fill only, 1 = fill then H2D that buffer (real pattern),
//               2 = NO fill: H2D straight from the pageable source (what the ring
//                   is supposed to make faster - the driver pins on the fly)
//     thr     : threads used per fill (default 1, like PinnedStage)
//
// Prints GB/s per fill (and the median), so a run with cards=0/h2d=0 vs
// cards=3/h2d=1 separates "the copy is slow" from "the DMA / other cards make it
// slow".
#include <pthread.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "l0.h"

static void fill_win(uint8_t *dst, const uint8_t *src, size_t bytes, int nthreads) {
    if (nthreads <= 1) {
        std::memcpy(dst, src, bytes);
        return;
    }
    std::vector<std::thread> th;
    const size_t per = (bytes / size_t(nthreads)) & ~size_t(4095);
    for (int t = 0; t < nthreads; ++t) {
        const size_t off = per * size_t(t);
        const size_t n = (t + 1 == nthreads) ? bytes - off : per;
        th.emplace_back([=] { std::memcpy(dst + off, src + off, n); });
    }
    for (auto &x : th) x.join();
}

int main(int argc, char **argv) {
    const double src_gib = argc > 1 ? atof(argv[1]) : 26.9;
    const size_t win_mb = argc > 2 ? (size_t)atol(argv[2]) : 548;
    const int layers = argc > 3 ? atoi(argv[3]) : 50;
    const int cards = argc > 4 ? atoi(argv[4]) : 1;
    const int h2d = argc > 5 ? atoi(argv[5]) : 0;
    const int nthreads = argc > 6 ? atoi(argv[6]) : 1;

    const size_t src_bytes = size_t(src_gib * 1073741824.0);
    const size_t win = win_mb << 20;
    Ze z;
    z.init(std::max(1, cards));
    logf("pin_ring_rate: source %.1f GiB pageable+THP, window %zu MB, %d layers, %d cards, "
         "h2d=%d, %d thread(s)/fill", src_gib, win_mb, layers, cards, h2d, nthreads);

    // the reservoir: 2 MiB aligned + MADV_HUGEPAGE, exactly like real_reservoir()
    Buf src;
    src.page_alloc(src_bytes, "src");
    double t0 = now_ms();
    for (size_t off = 0; off < src_bytes; off += win) {
        const size_t n = std::min(win, src_bytes - off);
        std::memset((uint8_t *)src.p + off, (int)(off >> 20), n);
    }
    logf("pin_ring_rate: source touched (%.2f s, %.2f GB/s write)", (now_ms() - t0) / 1e3,
            src_bytes / (now_ms() - t0) / 1e6);

    struct Ring {
        Card *card = nullptr;
        Buf buf[2];
        Buf dev;
    };
    std::vector<Ring> rings(std::max(1, cards));
    for (int k = 0; k < std::max(1, cards); ++k) {
        rings[k].card = &z.cards[std::min((int)z.cards.size() - 1, k)];
        rings[k].buf[0].host_alloc(z, win, "ring");
        rings[k].buf[1].host_alloc(z, win, "ring");
        for (int b = 0; b < 2; ++b) std::memset(rings[k].buf[b].p, 0, win);
        if (h2d) rings[k].dev.dev_alloc(z, rings[k].card->dev, win, "ring_dev");
    }

    std::vector<double> gbs;
    std::vector<double> h2d_gbs;
    const int slots = std::max(1, (int)(src_bytes / win));
    for (int l = 0; l < layers; ++l) {
        const size_t off = size_t(l % slots) * win;
        const int b = l & 1;
        if (h2d == 2) {
            const double t1 = now_ms();
            copy_h2d(*rings[0].card, rings[0].dev.p, (const uint8_t *)src.p + off, win);
            submit_wait(*rings[0].card);
            const double dt = now_ms() - t1;
            h2d_gbs.push_back(win / (dt * 1e6));
            if (getenv("RT_TRACE") || l < 3 || l + 1 == layers)
                logf("  h2d-paged %2d win %4zu MB: %7.2f ms  %5.2f GB/s", l, win >> 20, dt,
                        h2d_gbs.back());
            continue;
        }
        if (cards <= 1) {
            const size_t t = now_ms();
            fill_win(rings[0].buf[b].as<uint8_t>(), (const uint8_t *)src.p + off, win, nthreads);
            const double dt = now_ms() - t;
            gbs.push_back(win / (dt * 1e6));
            if (h2d) {
                const double t1 = now_ms();
                copy_h2d(*rings[0].card, rings[0].dev.p, rings[0].buf[b].p, win);
                submit_wait(*rings[0].card);
                h2d_gbs.push_back(win / ((now_ms() - t1) * 1e6));
            }
            if (getenv("RT_TRACE") || l < 3 || l + 1 == layers)
                logf("  fill %2d win %4zu MB: %7.2f ms  %5.2f GB/s%s", l, win >> 20, dt, gbs.back(),
                        h2d ? fmt("  (h2d %.2f GB/s)", h2d_gbs.back()).c_str() : "");
        } else {
            // one producer per card, all on the same layer: the real 3-card pattern
            std::vector<std::thread> th;
            std::vector<double> ms(cards, 0.0);
            for (int k = 0; k < cards; ++k)
                th.emplace_back([&, k] {
                    const size_t t = now_ms();
                    fill_win(rings[k].buf[b].as<uint8_t>(), (const uint8_t *)src.p + off, win,
                            nthreads);
                    ms[k] = now_ms() - t;
                });
            for (auto &t : th) t.join();
            const double dt = *std::max_element(ms.begin(), ms.end());
            gbs.push_back(win / (dt * 1e6));
            if (h2d) {
                const double t1 = now_ms();
                for (int k = 0; k < cards; ++k) {
                    copy_h2d(*rings[k].card, rings[k].dev.p, rings[k].buf[b].p, win);
                    submit_wait(*rings[k].card);
                }
                h2d_gbs.push_back(double(cards) * win / ((now_ms() - t1) * 1e6));
            }
            if (getenv("RT_TRACE") || l < 3 || l + 1 == layers)
                logf("  fill %2d x%d cards: %7.2f ms  %5.2f GB/s/card%s", l, cards, dt, gbs.back(),
                        h2d ? fmt("  (h2d %.2f GB/s aggregate)", h2d_gbs.back()).c_str() : "");
        }
    }

    auto stat = [](const char *what, std::vector<double> v) {
        if (v.empty()) return;
        std::sort(v.begin(), v.end());
        logf("%-22s median %6.2f GB/s   min %6.2f   max %6.2f   (n=%zu)", what,
                v[v.size() / 2], v.front(), v.back(), v.size());
    };
    stat("ring fill", gbs);
    stat("h2d after fill", h2d_gbs);
    return 0;
}
