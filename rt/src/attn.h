// attn.h -- production H3 attention zebin (nGEN native) loaded through L0.
#pragma once

#include <string>

#include "l0.h"
#include "rt.h"

// One head's attention planes plus its checkpoint slots.
struct AttnHead {
    void *q = nullptr;
    void *k = nullptr;
    void *v = nullptr;
    void *o = nullptr;       // bf16 O plane, [token][d]
    void *state = nullptr;   // slot 0 of the fp32 O checkpoint
    void *ml = nullptr;      // slot 0 of the (max, l) checkpoint
    void *den = nullptr;     // slot 0 of the raw per-token denominator (fp32[blocks*64])
};

class Attn {
public:
    // `bins`: prod_*_{def,uc}.bin;  `combine`: the attn_combine kernel out of
    // the caller's kernel module (the runtime loads pack_dg2.bin once per card)
    void load(Ze &z, Card &c, const std::string &bins, Kernel combine);
    void destroy();

    // Scheme A ("split", the default): `segments` independent partials, each a
    // `first` dispatch over its own key range writing its own checkpoint slot,
    // then one combine dispatch per head.  No dispatch depends on another, so
    // they need no ordering and overlap freely.
    // `tile_mask` must be a power-of-two-minus-one >= seg_tiles: the kernel wraps
    // its tile counter with `tile & mask`, so a mask smaller than the segment would
    // fold tiles onto each other.  0 = the old `seg_tiles - 1` (power-of-two only).
    void split_partial(Card &c, const AttnHead &h, int blocks, int seg_tiles, int first_tile,
                       int slot, int tile_mask = 0);
    // The bf16 O write is round-to-nearest-even (TODO_10): the denoiser and the
    // VAE share one rounding convention, so there is no rounding-mode argument.
    void split_combine(Card &c, const AttnHead &h, int blocks, int segments,
                       uint32_t pad_keys = 0);

    // Scheme B ("chain", the old behaviour): first/middle/middle/last, every
    // segment loading the checkpoint the previous one stored.  Requires a
    // pipeline barrier between the dispatches (they are not ordered otherwise);
    // `fence_last` covers the head boundary, where the next `first` overwrites
    // the checkpoint the previous `last` is still reading.
    void chain(Card &c, const AttnHead &h, int blocks, int tiles, int segments, bool fence_last);

    // one `whole` dispatch: no checkpoint at all, writes O directly
    void whole(Card &c, const AttnHead &h, int blocks, int tiles);

private:
    void launch_seg(Card &c, Kernel &k, const AttnHead &h, int blocks, uint32_t iters,
                    uint32_t phasecode);

    Module mods_[4];   // whole, first, middle, last
    Kernel k_[4];
    Kernel kcombine_;  // owned by the caller's module
    bool loaded_ = false;
};
