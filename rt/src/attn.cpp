// attn.cpp -- attention zebin loading and dispatch.
#include "attn.h"

#include <algorithm>
#include <cstdlib>

// `phasecode` was the K/V tile mask; the >= 2026-12-11 kernel (build/den) retires it and
// wraps the tile counter with an explicit `tile mod n` taken from `iters`, so any segment
// length works.  We still fill it with a power-of-two-minus-one covering mask, because an
// older zebin does wrap with `tile & mask`: that keeps n <= 1024 working on either kernel.
// For n > 1024 only the new kernel is right, and 0 is passed (old: aliases, new: ignored).
static uint32_t covering_mask(int period) {
    if (period <= 0 || period > 1024) return 0;
    uint32_t m = 1;
    while (int(m) < period) m <<= 1;
    return m - 1;
}

// Two kernel dispatches on one Level Zero command list are *not* ordered against
// each other on Xe-HPG: the workgroups of the next dispatch start running while
// the previous one is still draining.  The checkpointed attention hands an fp32
// O accumulator plus the m/l statistics from one segment to the next, so
//   * chain scheme: every inter-segment boundary needs a real pipeline barrier,
//     which also removes the overlap (this is what v1.1 did after the
//     non-determinism was found), and
//   * split scheme: nothing is handed over at all - `segments` independent
//     `first` dispatches write their own checkpoint slot and a follow-up
//     reduce kernel combines them - so the dispatches need no ordering at all.
// RT_ATTN_SCHEME=chain selects the chained scheme (A/B only).
static bool attn_use_barrier() {
    static int m = -1;
    if (m < 0) {
        const char *e = std::getenv("RT_ATTN_BARRIER");
        m = e ? std::atoi(e) : 1;
    }
    return m != 0;
}

void Attn::load(Ze &z, Card &c, const std::string &bins, Kernel combine) {
    mods_[0].load(z, c.dev, bins + "/prod_whole_def.bin");
    mods_[1].load(z, c.dev, bins + "/prod_first_uc.bin");
    mods_[2].load(z, c.dev, bins + "/prod_middle_uc.bin");
    mods_[3].load(z, c.dev, bins + "/prod_last_uc.bin");
    k_[0] = Kernel{mods_[0].kernel("joint")};
    k_[1] = Kernel{mods_[1].kernel("joint")};
    k_[2] = Kernel{mods_[2].kernel("joint")};
    k_[3] = Kernel{mods_[3].kernel("joint")};
    kcombine_ = combine;
    loaded_ = true;
}

void Attn::destroy() {
    for (auto &m : mods_) m.destroy();
    loaded_ = false;
}

void Attn::launch_seg(Card &c, Kernel &kk, const AttnHead &h, int blocks, uint32_t iters,
                      uint32_t phasecode) {
    kk.group_size(128);
    kk.arg_ptr(0, h.q);
    kk.arg_ptr(1, h.k);
    kk.arg_ptr(2, h.v);
    kk.arg_ptr(3, h.o);
    kk.arg_ptr(4, h.state);
    kk.arg_ptr(5, h.ml);
    kk.arg_ptr(6, h.den);
    kk.arg_u32(7, iters);
    kk.arg_u32(8, phasecode);
    launch(c, kk, (uint32_t)blocks);
}

void Attn::whole(Card &c, const AttnHead &h, int blocks, int tiles) {
    if (!loaded_) die("attention modules not loaded");
    const uint32_t mask = covering_mask(tiles);
    launch_seg(c, k_[0], h, blocks, uint32_t(tiles), mask | (mask << 16));
}

void Attn::split_partial(Card &c, const AttnHead &h, int blocks, int seg_tiles, int first_tile,
                         int slot, int tile_mask) {
    if (!loaded_) die("attention modules not loaded");
    AttnHead s = h;
    s.state = (uint8_t *)h.state + (size_t)slot * blocks * 32768;
    s.ml = (uint8_t *)h.ml + (size_t)slot * blocks * 1024;
    s.den = (uint8_t *)h.den + (size_t)slot * blocks * 64 * sizeof(float);
    const uint32_t mask = tile_mask ? uint32_t(tile_mask) : covering_mask(seg_tiles);
    launch_seg(c, k_[1], s, blocks, uint32_t(seg_tiles) | (uint32_t(first_tile) << 16),
            mask | (mask << 16));
}

void Attn::split_combine(Card &c, const AttnHead &h, int blocks, int segments,
                         uint32_t pad_keys) {
    if (!loaded_) die("attention modules not loaded");
    kcombine_.group_size(128);
    kcombine_.arg_ptr(0, h.state);
    kcombine_.arg_ptr(1, h.ml);
    kcombine_.arg_ptr(2, h.den);
    kcombine_.arg_ptr(3, h.o);
    kcombine_.arg_u32(4, uint32_t(blocks));
    kcombine_.arg_u32(5, uint32_t(segments));
    kcombine_.arg_u32(6, pad_keys);
    launch(c, kcombine_, (uint32_t)blocks);
}

void Attn::chain(Card &c, const AttnHead &h, int blocks, int tiles, int segments, bool fence_last) {
    if (!loaded_) die("attention modules not loaded");
    const int seg_tiles = tiles / segments;
    const uint32_t mask = covering_mask(seg_tiles);
    const uint32_t phasecode = mask | (mask << 16);
    for (int seg = 0; seg < segments; ++seg) {
        const uint32_t iters = uint32_t(seg_tiles) | (uint32_t(seg * seg_tiles) << 16);
        int which = (segments == 1) ? 0 : (seg == 0 ? 1 : (seg == segments - 1 ? 3 : 2));
        launch_seg(c, k_[which], h, blocks, iters, phasecode);
        // `last` of this head reads the checkpoint, `first` of the next head
        // overwrites it: the head boundary needs the barrier too.
        if (segments > 1 && attn_use_barrier() && (seg + 1 < segments || fence_last))
            dev_barrier(c);
    }
}
