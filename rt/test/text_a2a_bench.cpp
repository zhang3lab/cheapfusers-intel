// text_a2a_bench.cpp -- host-staged text Ulysses/A2A microbench.
//
// The A plan splits text tokens across ranks and all-to-alls QKV/O before/after
// attention.  Each rank sends to P-1 peers (self chunk is a device d2d in the
// existing DiT A2A, so it does not touch the host path).  This bench models the
// peer-send volume as one host-staged all-to-all per layer:
//   source i D2H its P-1 chunks directly into each destination's host buffer
//   -> each destination H2D its received buffer.
// Per-card host traffic is 2*B per layer (B D2H + B H2D); the budget's A2A
// column is B (tx only).
//
// The batch volumes are those used in RESEARCH_native_encoder_budgets.md:
//   W2 text A2A = 9.31 - 3.65 = 5.66 GB/card/prompt
//   W1 text A2A = 1.58 - 0.615 = 0.965 GB/card/prompt
//
//   ./build/text_a2a_bench [total_mb] [layers] [iters]
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "l0.h"
#include "rt.h"

int main(int argc, char **argv) {
    const int P = 4;
    double total_mb = argc > 1 ? std::atof(argv[1]) : 5660.0;
    int layers = argc > 2 ? std::atoi(argv[2]) : 50;
    int iters = argc > 3 ? std::atoi(argv[3]) : 3;
    if (total_mb <= 0 || layers <= 0 || iters <= 0) die("bad arguments");
    const size_t total = size_t(total_mb * 1e6);
    const size_t raw_per_layer = total / (size_t)layers;
    const size_t align = size_t(P - 1) * 16;  // chunks stay 16-byte friendly
    const size_t per_layer = raw_per_layer / align * align;
    if (!per_layer) die("per-layer bytes too small");
    const size_t chunk = per_layer / (P - 1);

    Ze z;
    z.init(P);
    if ((int)z.cards.size() < P) die("need %d cards", P);
    std::vector<Buf> send_dev(P), recv_dev(P), host_recv(P);
    for (int i = 0; i < P; ++i) {
        send_dev[i].dev_alloc(z, z.cards[i].dev, per_layer, "a2a_send");
        recv_dev[i].dev_alloc(z, z.cards[i].dev, per_layer, "a2a_recv");
        host_recv[i].host_alloc(z, per_layer, "a2a_host_recv");
        std::memset(host_recv[i].p, 0x5a, per_layer);
    }
    Buf host_send;
    host_send.host_alloc(z, per_layer, "a2a_host_send");
    std::memset(host_send.p, 0x3c, per_layer);
    for (int i = 0; i < P; ++i) {
        copy_h2d(z.cards[i], send_dev[i].p, host_send.p, per_layer);
        copy_h2d(z.cards[i], recv_dev[i].p, host_send.p, per_layer);
    }
    for (int i = 0; i < P; ++i) submit_wait(z.cards[i]);

    auto run = [&]() {
        double t0 = now_ms();
        for (int l = 0; l < layers; ++l) {
            // D2H: source i sends its peer chunk for d directly to d's host buffer.
            std::vector<std::thread> th;
            for (int i = 0; i < P; ++i) {
                th.emplace_back([&, i]() {
                    int k = 0;
                    for (int d = 0; d < P; ++d) {
                        if (d == i) continue;
                        const int slot = (i < d) ? i : (i - 1);
                        copy_d2h(z.cards[i],
                                 (char *)host_recv[d].p + size_t(slot) * chunk,
                                 (char *)send_dev[i].p + size_t(k) * chunk, chunk);
                        ++k;
                    }
                    submit_wait(z.cards[i]);
                });
            }
            for (auto &t : th) t.join();
            // H2D: each destination receives the peer data assembled in its host buffer.
            std::vector<std::thread> th2;
            for (int i = 0; i < P; ++i) {
                th2.emplace_back([&, i]() {
                    copy_h2d(z.cards[i], recv_dev[i].p, host_recv[i].p, per_layer);
                    submit_wait(z.cards[i]);
                });
            }
            for (auto &t : th2) t.join();
        }
        return now_ms() - t0;
    };

    run();  // warm-up
    double best = 1e30;
    for (int it = 0; it < iters; ++it) best = std::min(best, run());
    const double send_bytes = double(per_layer) * layers;
    const double host_bytes = 2.0 * send_bytes;
    std::printf("text A2A: total_arg=%.0f MB, %d layers, per-card send/prompt %.2f MB, "
                "host path %.2f MB\n",
                total_mb, layers, send_bytes / 1e6, host_bytes / 1e6);
    std::printf("  per layer %.3f ms; per prompt %.3f ms; per-card host path %.2f GB/s\n",
                best / layers, best, host_bytes / (best * 1e-3) / 1e9);
    std::printf("  budget tx-only at 9 GB/s: %.3f ms/prompt (host path is 2x tx)\n",
                send_bytes / 9e9 * 1e3);
    return 0;
}
