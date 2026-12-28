// weights.cpp -- reservoir cache layout and pinned staging.
#include "weights.h"

#include <thread>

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
}// ---------------------------------------------------------------------------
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
