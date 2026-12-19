// attn_ck_test.cpp -- run ONE segment of the production attention kernel with an
// explicit checkpoint in/out, so a 4-segment chain can be replayed stage by stage.
//
//   ./attn_ck_test <refdir> <bins> <S> <seg> <ck> <state_in|-> <ml_in|-> <out>
//
// <seg> is 0..3 (first/middle/middle/last) or -1 for the `whole` kernel.
// <state_in>/<ml_in> are raw checkpoint files ("-" = start from zeros).
// <out> is a prefix; it writes <out>.state, <out>.ml and <out>.o.
//
// Two runs of the same stage from the same checkpoint must be bit-identical; this
// is the E1/E2 harness from rt/TODO_01_attn_checkpoint.md.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "../src/l0.h"
#include "../src/rt.h"

static std::vector<uint8_t> slurp(const std::string &p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) die("cannot open %s", p.c_str());
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static void spit(const std::string &p, const void *q, size_t n) {
    FILE *f = std::fopen(p.c_str(), "wb");
    if (!f) die("cannot write %s", p.c_str());
    if (std::fwrite(q, 1, n, f) != n) die("short write %s", p.c_str());
    std::fclose(f);
}

int main(int argc, char **argv) {
    if (argc < 9) {
        die("usage: %s <refdir> <bins> <S> <seg:-1..3> <ck> <state_in|-> <ml_in|-> <out_prefix>",
                argv[0]);
    }
    const std::string ref = argv[1], bins = argv[2];
    const int S = atoi(argv[3]);
    const int seg = atoi(argv[4]);
    const std::string ck = argv[5];
    const std::string state_in = argv[6], ml_in = argv[7], out = argv[8];

    const int blocks = S / 64, tiles = S / 32;
    const int segments = 4, seg_tiles = tiles / segments;
    const size_t q_bytes = size_t(blocks) * 16384;
    const size_t kv_bytes = size_t(tiles) * 8192;
    const size_t state_bytes = size_t(blocks) * 32768;
    const size_t ml_bytes = size_t(blocks) * 1024;
    const size_t den_bytes = size_t(blocks) * 64 * sizeof(float);

    auto qp = slurp(ref + "/q_plane.bin");
    auto kp = slurp(ref + "/k_plane.bin");
    auto vp = slurp(ref + "/v_plane.bin");
    if (qp.size() != q_bytes || kp.size() != kv_bytes || vp.size() != kv_bytes)
        die("plane sizes do not match S=%d", S);

    Ze z;
    z.init(1);
    Card &c = z.cards[0];
    Buf dq, dk, dv, do_, dstate, dml, dden;
    Buf hq, hk, hv, hstate, hml, ho;
    dq.dev_alloc(z, c.dev, q_bytes, "q");
    dk.dev_alloc(z, c.dev, kv_bytes, "k");
    dv.dev_alloc(z, c.dev, kv_bytes, "v");
    do_.dev_alloc(z, c.dev, q_bytes, "o");
    dstate.dev_alloc(z, c.dev, state_bytes, "state");
    dml.dev_alloc(z, c.dev, ml_bytes, "ml");
    dden.dev_alloc(z, c.dev, den_bytes, "den");
    ho.host_alloc(z, q_bytes, "ho");
    hstate.host_alloc(z, state_bytes, "hstate");
    hml.host_alloc(z, ml_bytes, "hml");
    (void)hq; (void)hk; (void)hv;

    Module whole, first, middle, last;
    whole.load(z, c.dev, bins + "/prod_whole_def.bin");
    first.load(z, c.dev, bins + "/prod_first_" + ck + ".bin");
    middle.load(z, c.dev, bins + "/prod_middle_" + ck + ".bin");
    last.load(z, c.dev, bins + "/prod_last_" + ck + ".bin");
    Kernel kw{whole.kernel("joint")}, kf{first.kernel("joint")},
        km{middle.kernel("joint")}, kl{last.kernel("joint")};

    copy_h2d(c, dq.p, qp.data(), q_bytes);
    copy_h2d(c, dk.p, kp.data(), kv_bytes);
    copy_h2d(c, dv.p, vp.data(), kv_bytes);
    // the copies are asynchronous, so the staging vectors must outlive submit_wait
    std::vector<uint8_t> st_in, ml_in_buf;
    if (state_in != "-") {
        st_in = slurp(state_in);
        if (st_in.size() != state_bytes) die("state file %s is %zu B, expected %zu",
                state_in.c_str(), st_in.size(), state_bytes);
        copy_h2d(c, dstate.p, st_in.data(), state_bytes);
    } else {
        fill_zero(c, dstate.p, state_bytes);
    }
    if (ml_in != "-") {
        ml_in_buf = slurp(ml_in);
        if (ml_in_buf.size() != ml_bytes) die("ml file %s is %zu B, expected %zu", ml_in.c_str(),
                ml_in_buf.size(), ml_bytes);
        copy_h2d(c, dml.p, ml_in_buf.data(), ml_bytes);
    } else {
        fill_zero(c, dml.p, ml_bytes);
    }
    fill_zero(c, do_.p, q_bytes);
    submit_wait(c);

    const uint32_t mask = uint32_t(seg_tiles - 1);
    const uint32_t phasecode = mask | (mask << 16);
    // <seg> == -2 runs the whole 4-segment chain in one command list.  ATTN_SYNC
    // selects what happens between the segments:
    //   none    -- nothing (this is what Attn::dispatch does)
    //   barrier -- zeCommandListAppendBarrier
    //   wait    -- submit + host wait
    //   ckdump  -- wait + copy the checkpoint back to the host (E2)
    static const char *syncenv = std::getenv("ATTN_SYNC");
    const std::string sync = syncenv ? syncenv : "none";
    double t0 = now_ms();
    if (seg == -2) {
        for (int s = 0; s < segments; ++s) {
            Kernel &ks = s == 0 ? kf : (s == segments - 1 ? kl : km);
            const uint32_t it = uint32_t(seg_tiles) | (uint32_t(s * seg_tiles) << 16);
            ks.group_size(128);
            ks.arg_ptr(0, dq.p);
            ks.arg_ptr(1, dk.p);
            ks.arg_ptr(2, dv.p);
            ks.arg_ptr(3, do_.p);
            ks.arg_ptr(4, dstate.p);
            ks.arg_ptr(5, dml.p);
            ks.arg_ptr(6, dden.p);
            ks.arg_u32(7, it);
            ks.arg_u32(8, phasecode);
            launch(c, ks, (uint32_t)blocks);
            if (sync == "barrier") dev_barrier(c);
            if (sync != "none" && sync != "barrier") {
                copy_d2h(c, hstate.p, dstate.p, state_bytes);
                copy_d2h(c, hml.p, dml.p, ml_bytes);
                if (sync == "ckdump") {
                    spit(fmt("%s.mid%d.state", out.c_str(), s), hstate.p, state_bytes);
                    spit(fmt("%s.mid%d.ml", out.c_str(), s), hml.p, ml_bytes);
                }
                submit_wait(c);
            }
        }
        submit_wait(c);
    } else {
        Kernel &k = seg < 0 ? kw : (seg == 0 ? kf : (seg == segments - 1 ? kl : km));
        const uint32_t iters = seg < 0 ? uint32_t(tiles)
            : uint32_t(seg_tiles) | (uint32_t(seg * seg_tiles) << 16);
        k.group_size(128);
        k.arg_ptr(0, dq.p);
        k.arg_ptr(1, dk.p);
        k.arg_ptr(2, dv.p);
        k.arg_ptr(3, do_.p);
        k.arg_ptr(4, dstate.p);
        k.arg_ptr(5, dml.p);
        k.arg_ptr(6, dden.p);
        k.arg_u32(7, iters);
        k.arg_u32(8, phasecode);
        launch(c, k, (uint32_t)blocks);
        submit_wait(c);
    }
    double t1 = now_ms();

    copy_d2h(c, hstate.p, dstate.p, state_bytes);
    copy_d2h(c, hml.p, dml.p, ml_bytes);
    copy_d2h(c, ho.p, do_.p, q_bytes);
    submit_wait(c);
    spit(out + ".state", hstate.p, state_bytes);
    spit(out + ".ml", hml.p, ml_bytes);
    spit(out + ".o", ho.p, q_bytes);
    std::printf("seg %d sync=%s S=%d blocks=%d  %.3f ms\n", seg, sync.c_str(), S, blocks, t1 - t0);
    return 0;
}
