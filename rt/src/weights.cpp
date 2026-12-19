// weights.cpp -- reservoir generation and cache layout.
#include "weights.h"

#include <atomic>
#include <cstring>
#include <thread>

#include <sys/mman.h>

#include "cinfba/cinfba_schemeB.hpp"
#include "l0.h"

// Allocation granularity of the cached prefix per tensor.  It used to be 4 MiB,
// which truncated each of the four tensors of each of the 50 layers and left
// ~0.4 GiB of the per-card budget unused (4.32 GiB budget, 3.91 GiB cached);
// 64 KiB keeps the loss at ~13 MB and buys back most of the cache.
static const size_t BLK = 64u << 10;

WLayout make_wlayout(const Shapes &s, int resident, size_t cache_budget) {
    WLayout L;
    L.off_qkv = 0;
    L.off_out = s.w_qkv;
    L.off_ff = s.w_qkv + s.w_out;
    L.off_down = s.w_qkv + s.w_out + s.w_ff;
    L.off_adaln = s.w_qkv + s.w_out + s.w_ff + s.w_down;
    double f = double(cache_budget) / double(s.w_total);
    if (f > 1.0) f = 1.0;
    auto cached = [&](size_t bytes) {
        size_t b = size_t(f * double(bytes)) / BLK * BLK;
        return std::min(b, bytes);
    };
    L.cached_qkv = cached(s.w_qkv);
    L.cached_out = cached(s.w_out);
    L.cached_ff = cached(s.w_ff);
    L.cached_down = cached(s.w_down);
    L.cached_adaln = cached(s.w_adaln);
    L.cache_per_layer = L.cached_qkv + L.cached_out + L.cached_ff + L.cached_down + L.cached_adaln;
    L.cache_total = L.cache_per_layer * size_t(resident);
    size_t cached_sum = L.cache_per_layer * size_t(resident);
    L.hit = double(cached_sum) / double(s.w_total);
    return L;
}

void gen_stream(uint8_t *stream, int K, int N, uint32_t seed) {
    // one record = 4 rows (n) x 1 k-pair; H = 64, so E must be in [128,143]
    uint16_t w[4][2];
    int H[4] = {64, 64, 64, 64};
    uint8_t rec[cinfbaB::kRecordBytes];
    for (int n0 = 0; n0 < N; n0 += 4) {
        for (int k0 = 0; k0 < K; k0 += 2) {
            for (int r = 0; r < 4; ++r) {
                for (int j = 0; j < 2; ++j) {
                    // hash of (n,k,seed): per-element sign/exponent/mantissa with
                    // no structure, so the layer stays balanced (silu does not
                    // saturate and the P=1 vs P=3 check is meaningful).
                    uint32_t k = uint32_t(k0 + j), n = uint32_t(n0 + r);
                    uint32_t h = (n * 0x9E3779B1u) ^ (k * 0x85EBCA77u) ^ seed;
                    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12;
                    uint32_t sg = (h >> 31) & 1u;
                    uint32_t e = 128u + ((h >> 8) & 3u);      // 2^1 .. 2^4, q in 0..1
                    uint32_t mant = (h >> 16) & 0x7Fu;
                    w[r][j] = uint16_t((sg << 15) | (e << 7) | mant);
                }
            }
            if (!cinfbaB::packRecord(w, H, rec)) {
                // cannot happen: E in [128,143] -> q in [0,7]
                std::memset(rec, 0, sizeof rec);
            }
            cinfbaB::storeRecordSoA(stream, n0, k0, K, rec);
        }
    }
}

void Reservoir::alloc(Ze &z, size_t total, size_t pin_limit, const char *what) {
    if (total && total <= pin_limit) {
        host.host_alloc(z, total, what);
        pinned = true;
    } else {
        // 2 MiB aligned + MADV_HUGEPAGE: 4 KiB pages make the driver's
        // get_user_pages() path dominate DMA from host memory.
        void *q = nullptr;
        if (posix_memalign(&q, 2u << 20, total)) die("posix_memalign");
        madvise(q, total, MADV_HUGEPAGE);
        host.adopt_pageable(q, total);
        pinned = false;
    }
    logf("weights: %d resident layers, %.2f GiB %s, cache hit %.1f%% (%.2f GiB cached)",
            resident, total / 1073741824.0, pinned ? "pinned" : "pageable+THP",
            layout.hit * 100.0, layout.cache_total / 1073741824.0);
}

void Reservoir::build(Ze &z, const Shapes &s, int resident, size_t cache_budget, uint32_t seed,
        size_t pin_limit) {
    layout = make_wlayout(s, resident, cache_budget);
    this->resident = resident;
    layer_bytes = s.w_layer;
    size_t total = s.w_layer * size_t(resident);
    alloc(z, total, pin_limit, "weights");
    // generate layers in parallel
    std::atomic<int> next{0};
    int nthreads = std::min((int)std::thread::hardware_concurrency(), resident);
    if (nthreads < 1) nthreads = 1;
    double t0 = now_sec();
    std::vector<std::thread> th;
    uint8_t *base = host.as<uint8_t>();
    for (int t = 0; t < nthreads; ++t) {
        th.emplace_back([&, t]() {
            for (;;) {
                int l = next.fetch_add(1);
                if (l >= resident) break;
                uint8_t *p = base + size_t(l) * s.w_layer;
                uint32_t sd = seed + uint32_t(l) * 2654435761u;
                gen_stream(p + layout.off_qkv, s.d, s.qkv_n, sd);
                gen_stream(p + layout.off_out, s.di, s.d, sd + 1);
                gen_stream(p + layout.off_ff, s.d, s.ff_n, sd + 2);
                gen_stream(p + layout.off_down, s.F, s.d, sd + 3);
                if (s.w_adaln) gen_stream(p + layout.off_adaln, s.temb_dim, s.adaln_n, sd + 4);
            }
        });
    }
    for (auto &x : th) x.join();
    logf("weights: generated in %.1f s (%.1f GB/s)", now_sec() - t0,
            total / (now_sec() - t0) / 1e9);
}

// ---------------------------------------------------------------------------
// pinned staging ring for the per-layer fetch
// ---------------------------------------------------------------------------
bool PinnedStage::init(Ze &z, const Shapes &s, const WLayout &L, const Reservoir &r,
        const char *tag) {
    res = r.host.as<uint8_t>();
    layer_bytes = r.layer_bytes;
    resident = r.resident;
    const size_t bytes4[5] = {s.w_qkv, s.w_out, s.w_ff, s.w_down, s.w_adaln};
    const size_t cached4[5] = {L.cached_qkv, L.cached_out, L.cached_ff, L.cached_down, L.cached_adaln};
    const size_t off4[5] = {L.off_qkv, L.off_out, L.off_ff, L.off_down, L.off_adaln};
    total = 0;
    for (int i = 0; i < 5; ++i) {
        src_off[i] = off4[i];
        cached[i] = std::min(cached4[i], bytes4[i]);
        miss[i] = bytes4[i] - cached[i];
        off[i] = total;
        total += miss[i];
    }
    if (!total) return false;
    if (r.pinned) {
        logf("pin ring %s: reservoir already pinned, no staging needed", tag);
        return false;
    }
    if (getenv("RT_NO_PIN_RING")) {
        logf("pin ring %s: disabled by RT_NO_PIN_RING", tag);
        return false;
    }
    // two buffers of the miss window: <3 GiB each (driver per-alloc limit) and
    // ~1 GiB per card total, which fits the 8 GiB memlock next to the A2A ring
    for (int b = 0; b < 2; ++b) {
        if (!buf[b].try_host_alloc(z, total, "pin_ring")) {
            logf("pin ring %s: cannot pin 2 x %.0f MB, falling back to pageable fetch", tag,
                    total / 1e6);
            buf[0].free();
            buf[1].free();
            total = 0;
            return false;
        }
    }
    th = std::thread([this] { producer(); });
    logf("pin ring %s: 2 x %.1f MB pinned, staging %.1f MB of each %.1f MB layer", tag,
            total / 1e6, total / 1e6, s.w_layer / 1e6);
    return true;
}

void PinnedStage::fill(int layer, uint8_t *dst) {
    const uint8_t *src = res + size_t(layer % resident) * layer_bytes;
    for (int i = 0; i < 5; ++i)
        if (miss[i]) std::memcpy(dst + off[i], src + src_off[i] + cached[i], miss[i]);
}

void PinnedStage::producer() {
    // Fault both buffers in before the first request: the first fill of a
    // freshly mapped 1 GB region costs ~170 ms of page faults (vs ~50 ms warm),
    // and that lands on the first layer's critical path otherwise.  This runs
    // while the caller is warming the VRAM cache, concurrently with the other
    // cards' producers.
    for (int b = 0; b < 2; ++b) std::memset(buf[b].as<uint8_t>(), 0, total);
    {
        std::lock_guard<std::mutex> lk(mu);
        faulted = true;
    }
    cv.notify_all();
    std::unique_lock<std::mutex> lk(mu);
    for (;;) {
        cv.wait(lk, [&] { return stop || pending[0] != ready[0] || pending[1] != ready[1]; });
        if (stop) break;
        int b = -1, l = -1;
        for (int i = 0; i < 2; ++i)
            if (pending[i] != ready[i]) { b = i; l = pending[i]; break; }
        ready[b] = -2;   // filling
        lk.unlock();
        double t0 = now_ms();
        fill(l, buf[b].as<uint8_t>());
        const double dt = now_ms() - t0;
        if (getenv("RT_TRACE")) logf("pin fill layer %d -> buf %d: %.1f ms", l, b, dt);
        lk.lock();
        copy_ms += dt;
        copies++;
        ready[b] = l;
        cv.notify_all();
    }
}

void PinnedStage::request(int layer) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lk(mu);
    pending[layer & 1] = layer;
    cv.notify_all();
}

uint8_t *PinnedStage::wait(int layer) {
    if (!enabled()) return nullptr;
    std::unique_lock<std::mutex> lk(mu);
    const int b = layer & 1;
    pending[b] = layer;
    cv.notify_all();
    cv.wait(lk, [&] { return ready[b] == layer; });
    return buf[b].as<uint8_t>();
}

bool PinnedStage::warm_buffers(uint8_t *&a, uint8_t *&b, size_t &bytes) {
    if (!enabled()) return false;
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return faulted || !th.joinable(); });
    if (!faulted) return false;
    // The producer only touches a buffer after request()/wait() moved pending;
    // no layer has run yet in the prelude, so both buffers are idle.
    for (int i = 0; i < 2; ++i)
        if (pending[i] != ready[i]) return false;
    a = buf[0].as<uint8_t>();
    b = buf[1].as<uint8_t>();
    bytes = total;
    return true;
}

void PinnedStage::stats(double &ms, int &n) {
    std::lock_guard<std::mutex> lk(mu);
    ms = copy_ms;
    n = copies;
}

void PinnedStage::shutdown() {
    if (!th.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(mu);
        stop = true;
    }
    cv.notify_all();
    th.join();
    buf[0].free();
    buf[1].free();
    total = 0;
}
