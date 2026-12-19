// weights.h -- host-resident cinfba scheme-B weight reservoir + per-card cache.
//
// The reservoir holds `resident` complete 50-layer-style weight sets, each one
// [W-QKV | W-out | W-gate/up | W-down] of cinfba scheme-B streams.  Every card
// caches a fixed fraction f of *every* tensor (a contiguous prefix, in 4 MiB
// blocks) for every layer, so each layer misses exactly (1-f) of its bytes.
// A layer is materialised into a full VRAM "w_scratch" stream before its GEMMs
// run: the cached part is a D2D copy, the rest is fetched from host memory.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include "l0.h"
#include "rt.h"

struct WLayout {
    size_t off_qkv = 0, off_out = 0, off_ff = 0, off_down = 0, off_adaln = 0;
    size_t cached_qkv = 0, cached_out = 0, cached_ff = 0, cached_down = 0, cached_adaln = 0;
    size_t cache_per_layer = 0;   // sum of cached_*
    size_t cache_total = 0;
    double hit = 0.0;
};

// Build the cache layout for a budget and the stream sizes.
WLayout make_wlayout(const Shapes &s, int resident, size_t cache_budget);

// Fill a scheme-B stream with encodeable synthetic weights (parallel).
void gen_stream(uint8_t *stream, int K, int N, uint32_t seed);

// Host reservoir (pageable) of `resident` layers.
struct Reservoir {
    Buf host;             // pinned when it fits, pageable (THP) otherwise
    WLayout layout;
    int resident = 0;
    size_t layer_bytes = 0;
    bool pinned = false;
    // Set for a mapped cinfba weight package; used to page-cache/PTE-warm the
    // file before step0 (real_weight_pkg_warm).
    std::string pkg_path;
    void build(Ze &z, const Shapes &s, int resident, size_t cache_budget, uint32_t seed,
            size_t pin_limit);
    // allocate the host buffer only (the real-input path encodes it itself)
    void alloc(Ze &z, size_t total, size_t pin_limit, const char *what);
    const uint8_t *layer(int l) const { return host.as<uint8_t>() + size_t(l) * layer_bytes; }
};

// Pinned staging ring for the per-layer weight fetch.
//
// The 27 GiB reservoir cannot be pinned (8 GiB memlock, and one zeMemAllocHost
// above ~3 GiB is refused), and the driver's get_user_pages() path on pageable
// memory only gives 5.5-6.2 GB/s against 9.6 GB/s from pinned memory (see
// TODO_03_txrx_overlap.md).  This class keeps just the *miss window* of a layer
// (494 MB at the 14.5 % cache hit) in a two-buffer pinned ring: a host thread
// copies layer l+1's missing bytes out of the pageable reservoir while layer l
// computes, and the DMA then reads the pinned copy.  The copy costs ~60-80 ms
// of one core per layer, which fits inside a ~450 ms layer.
//
// Handshake: `request(l)` says "buffer l&1 should hold layer l"; `wait(l)`
// blocks until it does.  A buffer is only refilled when the request differs
// from what it already holds, so a repeated layer (e.g. --layers 1) is free.
struct PinnedStage {
    Buf buf[2];
    size_t off[5] = {0, 0, 0, 0, 0};     // ring offset of each tensor's miss window
    size_t miss[5] = {0, 0, 0, 0, 0};    // staged bytes per tensor
    size_t src_off[5] = {0, 0, 0, 0, 0}; // tensor offset inside a reservoir layer
    size_t cached[5] = {0, 0, 0, 0, 0};
    size_t total = 0;
    const uint8_t *res = nullptr;
    size_t layer_bytes = 0;
    int resident = 0;

    std::mutex mu;
    std::condition_variable cv;
    int pending[2] = {-1, -1};   // layer the buffer should hold
    int ready[2] = {-1, -1};     // layer it holds (-2 while filling)
    bool stop = false;
    bool faulted = false;    // producer has pre-faulted both ring buffers
    std::thread th;
    double copy_ms = 0;      // producer time, guarded by mu
    int copies = 0;

    bool init(Ze &z, const Shapes &s, const WLayout &L, const Reservoir &r, const char *tag);
    void request(int layer);
    uint8_t *wait(int layer);
    // Cache warm borrows the ring before the first request: the producer has
    // faulted both buffers and is idle until request(), so the prelude can
    // stream the cached prefixes through them without allocating more pinned
    // memory.  Returns false if the ring is disabled or already in use.
    bool warm_buffers(uint8_t *&a, uint8_t *&b, size_t &bytes);
    void shutdown();
    void stats(double &ms, int &n);
    bool enabled() const { return buf[0].p != nullptr; }
    ~PinnedStage() { shutdown(); }

private:
    void fill(int layer, uint8_t *dst);
    void producer();
};
