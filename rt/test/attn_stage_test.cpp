// attn_stage_test.cpp -- E1/E2 for TODO_01: is each checkpointed segment
// deterministic given a *fixed* checkpoint?
//
//   ./attn_stage_test <refdir> [attn_bins] [S]
//
// For every segment s = 1..3:
//   * restore state/ml from the snapshot written by segment s-1,
//   * dispatch segment s, dump o and the new state/ml,
//   * restore again, dispatch again, dump o',
//   * compare o vs o'  -> "deterministic given fixed checkpoint?"
// The state/ml snapshots are written to <out>/stage_<s>_*.bin so two processes
// can be compared (E2).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "../src/l0.h"
#include "../src/rt.h"

Ze *g_ze = nullptr;

static std::vector<uint8_t> slurp(const std::string &p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) die("cannot open %s", p.c_str());
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

struct Ze;
extern Ze *g_ze;

static void dump(const std::string &p, Buf &dev, Card &c, size_t bytes) {
    Buf h;
    h.host_alloc(*g_ze, bytes, "dump");
    copy_d2h(c, h.p, dev.p, bytes);
    submit_wait(c);
    FILE *f = std::fopen(p.c_str(), "wb");
    if (!f) die("cannot write %s", p.c_str());
    std::fwrite(h.p, 1, bytes, f);
    std::fclose(f);
}

static void upload(Buf &dev, Card &c, const std::string &p, size_t bytes) {
    auto d = slurp(p);
    if (d.size() != bytes) die("%s: %zu != %zu", p.c_str(), d.size(), bytes);
    copy_h2d(c, dev.p, d.data(), bytes);
    submit_wait(c);
}

int main(int argc, char **argv) {
    std::string ref = argc > 1 ? argv[1] : "/tmp/attn8k";
    std::string bins = argc > 2 ? argv[2]
            : (getenv("ATTN_BINS") ? getenv("ATTN_BINS")
                                   : "../third_party/cheapattention-intel/xe_hpg/out");
    const int S = argc > 3 ? atoi(argv[3]) : 8192;
    const int blocks = S / 64, tiles = S / 32, segs = 4, seg_tiles = tiles / segs;
    const size_t q_bytes = size_t(blocks) * 16384, kv_bytes = size_t(tiles) * 8192;
    const size_t state_bytes = size_t(blocks) * 32768, ml_bytes = size_t(blocks) * 1024;
    const size_t den_bytes = size_t(blocks) * 64 * sizeof(float);

    auto qp = slurp(ref + "/q_plane.bin"), kp = slurp(ref + "/k_plane.bin"),
         vp = slurp(ref + "/v_plane.bin");

    Ze z;
    z.init(1);
    g_ze = &z;
    Card &c = z.cards[0];
    Buf dq, dk, dv, dov, dstate, dml, dden, ho;
    dq.dev_alloc(z, c.dev, q_bytes, "q");
    dk.dev_alloc(z, c.dev, kv_bytes, "k");
    dv.dev_alloc(z, c.dev, kv_bytes, "v");
    dov.dev_alloc(z, c.dev, q_bytes, "o");
    dstate.dev_alloc(z, c.dev, state_bytes, "state");
    dml.dev_alloc(z, c.dev, ml_bytes, "ml");
    dden.dev_alloc(z, c.dev, den_bytes, "den");
    ho.host_alloc(z, q_bytes, "ho");

    Module whole, first, middle, last;
    whole.load(z, c.dev, bins + "/prod_whole_def.bin");
    first.load(z, c.dev, bins + "/prod_first_uc.bin");
    middle.load(z, c.dev, bins + "/prod_middle_uc.bin");
    last.load(z, c.dev, bins + "/prod_last_uc.bin");
    Kernel kw{whole.kernel("joint")}, kf{first.kernel("joint")},
        km{middle.kernel("joint")}, kl{last.kernel("joint")};

    copy_h2d(c, dq.p, qp.data(), q_bytes);
    copy_h2d(c, dk.p, kp.data(), kv_bytes);
    copy_h2d(c, dv.p, vp.data(), kv_bytes);
    fill_zero(c, dstate.p, state_bytes);
    fill_zero(c, dml.p, ml_bytes);
    fill_zero(c, dov.p, q_bytes);
    submit_wait(c);

    const uint32_t mask = uint32_t(seg_tiles - 1);
    const uint32_t phasecode = mask | (mask << 16);
    auto dispatch = [&](int s) {
        uint32_t iters = uint32_t(seg_tiles) | (uint32_t(s * seg_tiles) << 16);
        Kernel &k = s == 0 ? kf : (s == 3 ? kl : km);
        k.group_size(128);
        k.arg_ptr(0, dq.p);
        k.arg_ptr(1, dk.p);
        k.arg_ptr(2, dv.p);
        k.arg_ptr(3, dov.p);
        k.arg_ptr(4, dstate.p);
        k.arg_ptr(5, dml.p);
        k.arg_ptr(6, dden.p);
        k.arg_u32(7, iters);
        k.arg_u32(8, phasecode);
        launch(c, k, blocks);
        submit_wait(c);
    };

    std::string out = getenv("STAGE_OUT") ? getenv("STAGE_OUT") : "/tmp/stage";

    // Sanity: one `first` dispatch over ALL tiles vs one `whole` dispatch.
    // Checks that (state, ml) alone reproduce O, i.e. that ml.l is the full
    // denominator -- the prerequisite for the combine kernel.
    if (getenv("STAGE_FIRST_ALL")) {
        fill_zero(c, dov.p, q_bytes);
        fill_zero(c, dstate.p, state_bytes);
        fill_zero(c, dml.p, ml_bytes);
        submit_wait(c);
        kf.group_size(128);
        kf.arg_ptr(0, dq.p); kf.arg_ptr(1, dk.p); kf.arg_ptr(2, dv.p); kf.arg_ptr(3, dov.p);
        kf.arg_ptr(4, dstate.p); kf.arg_ptr(5, dml.p); kf.arg_ptr(6, dden.p);
        kf.arg_u32(7, uint32_t(tiles));
        kf.arg_u32(8, uint32_t(tiles - 1) | (uint32_t(tiles - 1) << 16));
        launch(c, kf, blocks);
        submit_wait(c);
        dump(out + "_firstall_state.bin", dstate, c, state_bytes);
        dump(out + "_firstall_ml.bin", dml, c, ml_bytes);
        fill_zero(c, dov.p, q_bytes);
        submit_wait(c);
        kw.group_size(128);
        kw.arg_ptr(0, dq.p); kw.arg_ptr(1, dk.p); kw.arg_ptr(2, dv.p); kw.arg_ptr(3, dov.p);
        kw.arg_ptr(4, dstate.p); kw.arg_ptr(5, dml.p); kw.arg_ptr(6, dden.p);
        kw.arg_u32(7, uint32_t(tiles));
        kw.arg_u32(8, uint32_t(tiles - 1) | (uint32_t(tiles - 1) << 16));
        launch(c, kw, blocks);
        submit_wait(c);
        dump(out + "_whole_o.bin", dov, c, q_bytes);
        std::printf("first-all + whole dumped\n");
        return 0;
    }

    // Independent segments: all four run as `first` (no restore) into their own
    // (state, ml) slot; then the sequential chain runs as ground truth.
    if (getenv("STAGE_INDEP")) {
        const int nslot = segs;
        std::vector<Buf> st(nslot), ml(nslot);
        for (int i = 0; i < nslot; ++i) {
            st[i].dev_alloc(z, c.dev, state_bytes, "st");
            ml[i].dev_alloc(z, c.dev, ml_bytes, "ml");
            fill_zero(c, st[i].p, state_bytes);
            fill_zero(c, ml[i].p, ml_bytes);
        }
        fill_zero(c, dov.p, q_bytes);
        submit_wait(c);
        double t0 = now_ms();
        for (int s = 0; s < nslot; ++s) {
            uint32_t iters = uint32_t(seg_tiles) | (uint32_t(s * seg_tiles) << 16);
            kf.group_size(128);
            kf.arg_ptr(0, dq.p);
            kf.arg_ptr(1, dk.p);
            kf.arg_ptr(2, dv.p);
            kf.arg_ptr(3, dov.p);
            kf.arg_ptr(4, st[s].p);
            kf.arg_ptr(5, ml[s].p);
            kf.arg_ptr(6, dden.p);
            kf.arg_u32(7, iters);
            kf.arg_u32(8, phasecode);
            launch(c, kf, blocks);
        }
        submit_wait(c);
        double t1 = now_ms();
        for (int s = 0; s < nslot; ++s) {
            dump(fmt("%s_indep_s%d_state.bin", out.c_str(), s), st[s], c, state_bytes);
            dump(fmt("%s_indep_s%d_ml.bin", out.c_str(), s), ml[s], c, ml_bytes);
        }
        std::printf("independent: %d x first, %.3f ms\n", nslot, t1 - t0);
        // ground truth: the sequential chain (with the barrier fix)
        dispatch(0);
        for (int s = 1; s < segs; ++s) dispatch(s);
        dump(out + "_chain_o.bin", dov, c, q_bytes);
        dump(out + "_chain_state.bin", dstate, c, state_bytes);
        dump(out + "_chain_ml.bin", dml, c, ml_bytes);
        std::printf("chain dumped\n");
        return 0;
    }

    // Full in-place sequence (no host round trip), optionally with a device
    // copy of state/ml between segments to force the checkpoint out of the
    // write path -- this is the candidate fix.
    if (getenv("STAGE_FULL")) {
        // mode: batch = all segments in one submission (what the runtime does)
        //       barrier = one device barrier between segment launches
        //       wait = host wait between segment launches
        std::string mode = getenv("STAGE_MODE") ? getenv("STAGE_MODE") : "batch";
        Buf sc, mc;
        sc.dev_alloc(z, c.dev, state_bytes, "scratch_state");
        mc.dev_alloc(z, c.dev, ml_bytes, "scratch_ml");
        const bool d2d = getenv("STAGE_D2D") != nullptr;
        int reps = getenv("STAGE_REPS") ? atoi(getenv("STAGE_REPS")) : 1;
        double t0 = now_ms();
        for (int rep = 0; rep < reps; ++rep)
        for (int s = 0; s < segs; ++s) {
            uint32_t iters = uint32_t(seg_tiles) | (uint32_t(s * seg_tiles) << 16);
            Kernel &k = s == 0 ? kf : (s == 3 ? kl : km);
            k.group_size(128);
            k.arg_ptr(0, dq.p);
            k.arg_ptr(1, dk.p);
            k.arg_ptr(2, dv.p);
            k.arg_ptr(3, dov.p);
            k.arg_ptr(4, dstate.p);
            k.arg_ptr(5, dml.p);
            k.arg_ptr(6, dden.p);
            k.arg_u32(7, iters);
            k.arg_u32(8, phasecode);
            launch(c, k, blocks);
            if (s + 1 < segs) {
                if (d2d) {
                    copy_d2d(c, sc.p, dstate.p, state_bytes);
                    copy_d2d(c, dstate.p, sc.p, state_bytes);
                    copy_d2d(c, mc.p, dml.p, ml_bytes);
                    copy_d2d(c, dml.p, mc.p, ml_bytes);
                }
                if (mode == "barrier") dev_barrier(c);
                if (mode == "wait" || d2d) submit_wait(c);
            }
        }
        submit_wait(c);
        double t1 = now_ms();
        dump(out + "_full_o.bin", dov, c, q_bytes);
        std::printf("full: mode=%s d2d=%d  %.3f ms / %d reps = %.3f ms\n", mode.c_str(), (int)d2d,
                t1 - t0, reps, (t1 - t0) / reps);
        return 0;
    }

    // segment 0: produce the first checkpoint
    dispatch(0);
    dump(out + "_s0_state.bin", dstate, c, state_bytes);
    dump(out + "_s0_ml.bin", dml, c, ml_bytes);
    dump(out + "_s0_o.bin", dov, c, q_bytes);

    for (int s = 1; s < segs; ++s) {
        // restore the checkpoint written by s-1, run s, dump
        upload(dstate, c, fmt("%s_s%d_state.bin", out.c_str(), s - 1), state_bytes);
        upload(dml, c, fmt("%s_s%d_ml.bin", out.c_str(), s - 1), ml_bytes);
        dispatch(s);
        dump(fmt("%s_s%d_state.bin", out.c_str(), s), dstate, c, state_bytes);
        dump(fmt("%s_s%d_ml.bin", out.c_str(), s), dml, c, ml_bytes);
        dump(fmt("%s_s%d_o.bin", out.c_str(), s), dov, c, q_bytes);

        // again from the same checkpoint
        upload(dstate, c, fmt("%s_s%d_state.bin", out.c_str(), s - 1), state_bytes);
        upload(dml, c, fmt("%s_s%d_ml.bin", out.c_str(), s - 1), ml_bytes);
        dispatch(s);
        Buf h2;
        h2.host_alloc(z, q_bytes, "h2");
        copy_d2h(c, h2.p, dov.p, q_bytes);
        submit_wait(c);
        auto a = slurp(fmt("%s_s%d_o.bin", out.c_str(), s));
        size_t diff = 0;
        const uint16_t *x = (const uint16_t *)a.data(), *y = (const uint16_t *)h2.p;
        for (size_t i = 0; i < q_bytes / 2; ++i) diff += x[i] != y[i];
        // and the checkpoint it writes
        Buf hs, hm;
        hs.host_alloc(z, state_bytes, "hs");
        hm.host_alloc(z, ml_bytes, "hm");
        copy_d2h(c, hs.p, dstate.p, state_bytes);
        copy_d2h(c, hm.p, dml.p, ml_bytes);
        submit_wait(c);
        auto sa = slurp(fmt("%s_s%d_state.bin", out.c_str(), s));
        auto ma = slurp(fmt("%s_s%d_ml.bin", out.c_str(), s));
        size_t sd = 0, md = 0;
        for (size_t i = 0; i < state_bytes; i += 4) sd += std::memcmp(&sa[i], (char *)hs.p + i, 4) != 0;
        for (size_t i = 0; i < ml_bytes; i += 4) md += std::memcmp(&ma[i], (char *)hm.p + i, 4) != 0;
        std::printf("seg %d: o %zu/%zu differ, state %zu/%zu words, ml %zu/%zu words\n", s, diff,
                q_bytes / 2, sd, state_bytes / 4, md, ml_bytes / 4);
    }
    return 0;
}
