// vision_gather_bench.cpp -- host-staged all-gather of vision features.
//
// The tDP path ends with every rank needing the full pooler + 3 deepstack
// output.  This bench measures the simple host-staged all-gather pattern:
//   each rank D2H its 1/P shard -> host concatenation -> each rank H2D the full
//   tensor.
// Total bytes = tokens * 4 streams * 5120 * 2 (BF16).  Per-card host traffic is
// total/P (D2H) + total (H2D).
//
//   ./build/vision_gather_bench [tokens] [iters] [shared|separate]
//
// shared: all ranks H2D the full tensor from the same host buffer.
// separate: copy the full tensor to per-rank host buffers first, then H2D.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "l0.h"
#include "rt.h"

int main(int argc, char **argv) {
    int tokens = argc > 1 ? std::atoi(argv[1]) : 24192;
    int iters = argc > 2 ? std::atoi(argv[2]) : 3;
    std::string mode = argc > 3 ? argv[3] : "shared";
    if (tokens <= 0 || iters <= 0) die("tokens/iters must be > 0");
    if (mode != "shared" && mode != "separate") die("mode must be shared|separate");
    const int P = 4;
    const size_t total = size_t(tokens) * 4 * 5120 * 2;
    const size_t shard = total / P;
    if (total % P) die("total bytes not divisible by P");
    Ze z;
    z.init(P);
    if ((int)z.cards.size() < P) die("need %d cards", P);
    std::vector<Buf> out(P), shard_dev(P);
    for (int i = 0; i < P; ++i) {
        out[i].dev_alloc(z, z.cards[i].dev, total, "gather_out");
        shard_dev[i].dev_alloc(z, z.cards[i].dev, shard, "gather_shard");
    }
    Buf host;
    host.host_alloc(z, total, "gather_host");
    std::memset(host.p, 0x3c, total);
    std::vector<Buf> host_sep(P);
    for (int i = 0; i < P; ++i) {
        if (mode == "separate") {
            host_sep[i].host_alloc(z, total, "gather_host_sep");
            std::memcpy(host_sep[i].p, host.p, total);
        }
        copy_h2d(z.cards[i], shard_dev[i].p, (char *)host.p + i * shard, shard);
        copy_h2d(z.cards[i], out[i].p, host.p, total);
    }
    for (int i = 0; i < P; ++i) submit_wait(z.cards[i]);

    struct Times { double total, d2h, hcopy, h2d; };
    auto run = [&]() {
        Times r{};
        double t0 = now_ms();
        std::vector<std::thread> th;
        for (int i = 0; i < P; ++i)
            th.emplace_back([&, i]() {
                copy_d2h(z.cards[i], (char *)host.p + i * shard, shard_dev[i].p, shard);
                submit_wait(z.cards[i]);
            });
        for (auto &t : th) t.join();
        double t1 = now_ms();
        if (mode == "separate") {
            for (int i = 0; i < P; ++i) std::memcpy(host_sep[i].p, host.p, total);
        }
        double t2 = now_ms();
        std::vector<std::thread> th2;
        for (int i = 0; i < P; ++i)
            th2.emplace_back([&, i]() {
                void *src = (mode == "separate") ? host_sep[i].p : host.p;
                copy_h2d(z.cards[i], out[i].p, src, total);
                submit_wait(z.cards[i]);
            });
        for (auto &t : th2) t.join();
        double t3 = now_ms();
        r.d2h = t1 - t0; r.hcopy = t2 - t1; r.h2d = t3 - t2; r.total = t3 - t0;
        return r;
    };
    run();  // warm-up
    Times best{1e30, 0, 0, 0};
    for (int it = 0; it < iters; ++it) {
        Times t = run();
        if (t.total < best.total) best = t;
    }
    const double per_card = double(shard + total);
    std::printf("vision gather: tokens=%d total=%.2f MB shard=%.2f MB P=%d mode=%s\n",
                tokens, total / 1e6, shard / 1e6, P, mode.c_str());
    std::printf("  total %.3f ms (D2H %.3f, host copy %.3f, H2D %.3f); per-card D2H+H2D %.2f MB, %.2f GB/s per card\n",
                best.total, best.d2h, best.hcopy, best.h2d, per_card / 1e6,
                per_card / (best.total * 1e-3) / 1e9);
    return 0;
}
