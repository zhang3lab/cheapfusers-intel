// attn_test.cpp -- run the production attention zebin through Level Zero the way
// the runtime does (same Attn code), and check it four ways:
//
//   1. the same planes twice in one process  -> bit-identical `o` plane;
//   2. cross-process: compare the ATTN_DUMP files of two runs;
//   3. every query block in <refdir>/ref_blocks.txt against packer.py's fp64
//      reference, band 2e-3 + 6e-3|v| and cos > 0.9999 (verify_real.py's test);
//   4. the segmented dispatch against the `whole` kernel on the same planes.
//
//   ./attn_test <refdir> [bins] [S] [ck]
//               [--segments N] [--scheme split|chain|whole] [--barrier 0|1]
//               [--kernels DIR]
//
// --scheme split (default): N independent `first` dispatches + attn_combine.
// --scheme chain: the old first/middle/middle/last chain (needs --barrier 1 to
//   be correct; --barrier 0 is the A/B control that reproduces the original
//   non-determinism, see TODO_01_attn_checkpoint.md).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "../src/attn.h"
#include "../src/l0.h"
#include "../src/rt.h"

static std::vector<uint8_t> slurp(const std::string &p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) die("cannot open %s", p.c_str());
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main(int argc, char **argv) {
    std::string ref = argc > 1 ? argv[1] : "/tmp/attnref";
    std::string bins = getenv("ATTN_BINS")
            ? getenv("ATTN_BINS")
            : "../third_party/cheapattention-intel/xe_hpg/out";
    int S = 2048;
    std::string ck = "uc";
    std::string kernels = "build/kernels";
    std::string scheme = getenv("ATTN_SCHEME") ? getenv("ATTN_SCHEME") : "split";
    int segs = getenv("ATTN_SEG") ? atoi(getenv("ATTN_SEG")) : 4;
    if (getenv("ATTN_BARRIER")) setenv("RT_ATTN_BARRIER", getenv("ATTN_BARRIER"), 1);
    int pos = 0;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--segments") segs = atoi(argv[++i]);
        else if (a == "--scheme") scheme = argv[++i];
        else if (a == "--barrier") setenv("RT_ATTN_BARRIER", argv[++i], 1);
        else if (a == "--kernels") kernels = argv[++i];
        else if (a.rfind("--", 0) == 0) die("unknown option %s", a.c_str());
        else if (pos++ == 0) bins = a;
        else if (pos == 2) S = atoi(a.c_str());
        else if (pos == 3) ck = a;
        else die("too many positional arguments (%s)", a.c_str());
    }
    if (scheme == "whole") segs = 1;
    if (segs < 1 || (segs & (segs - 1))) die("--segments must be a power of two, got %d", segs);

    const int blocks = S / 64, tiles = S / 32, seg_tiles = tiles / segs;
    if (tiles % segs || (seg_tiles & (seg_tiles - 1)))
        die("S=%d does not split into %d power-of-two segments", S, segs);
    const size_t q_bytes = size_t(blocks) * 16384;
    const size_t kv_bytes = size_t(tiles) * 8192;
    const size_t state_bytes = size_t(blocks) * 32768;
    const size_t ml_bytes = size_t(blocks) * 1024;
    const size_t den_bytes = size_t(blocks) * 64 * sizeof(float);
    const int slots = segs > 1 && scheme == "split" ? 2 * segs : 1;

    auto qp = slurp(ref + "/q_plane.bin");
    auto kp = slurp(ref + "/k_plane.bin");
    auto vp = slurp(ref + "/v_plane.bin");
    if (qp.size() != q_bytes || kp.size() != kv_bytes || vp.size() != kv_bytes)
        die("plane sizes: q %zu/%zu k %zu/%zu v %zu/%zu", qp.size(), q_bytes, kp.size(), kv_bytes,
                vp.size(), kv_bytes);

    Ze z;
    z.init(1);
    Card &c = z.cards[0];
    Buf dq, dk, dv, do_, dstate, dml, dden, ho;
    dq.dev_alloc(z, c.dev, q_bytes, "q");
    dk.dev_alloc(z, c.dev, kv_bytes, "k");
    dv.dev_alloc(z, c.dev, kv_bytes, "v");
    do_.dev_alloc(z, c.dev, q_bytes, "o");
    dstate.dev_alloc(z, c.dev, state_bytes * slots, "state");
    dml.dev_alloc(z, c.dev, ml_bytes * slots, "ml");
    dden.dev_alloc(z, c.dev, den_bytes * slots, "den");
    ho.host_alloc(z, q_bytes, "ho");

    Module packmod;
    packmod.load(z, c.dev, kernels + "/pack_dg2.bin");
    Attn attn;
    attn.load(z, c, bins, Kernel{packmod.kernel("attn_combine")});
    AttnHead head;
    head.q = dq.p;
    head.k = dk.p;
    head.v = dv.p;
    head.o = do_.p;
    head.state = dstate.p;
    head.ml = dml.p;
    head.den = dden.p;

    copy_h2d(c, dq.p, qp.data(), q_bytes);
    copy_h2d(c, dk.p, kp.data(), kv_bytes);
    copy_h2d(c, dv.p, vp.data(), kv_bytes);
    fill_zero(c, do_.p, q_bytes);
    submit_wait(c);

    // one head, exactly as CardRun::attention() does it
    auto run = [&](const char *tag) {
        fill_zero(c, do_.p, q_bytes);
        submit_wait(c);
        double t0 = now_ms();
        if (segs == 1) {
            attn.whole(c, head, blocks, tiles);
        } else if (scheme == "split") {
            for (int s = 0; s < segs; ++s)
                attn.split_partial(c, head, blocks, seg_tiles, s * seg_tiles, s);
            dev_barrier(c);
            attn.split_combine(c, head, blocks, segs);
        } else {
            attn.chain(c, head, blocks, tiles, segs, false);
        }
        submit_wait(c);
        double t1 = now_ms();
        copy_d2h(c, ho.p, do_.p, q_bytes);
        submit_wait(c);
        std::printf("%s: S=%d blocks=%d segments=%d scheme=%s  %.3f ms\n", tag, S, blocks, segs,
                segs == 1 ? "whole" : scheme.c_str(), t1 - t0);
    };

    if (getenv("ATTN_TIMING")) {   // isolate the partials from the reduce
        double t0 = now_ms();
        for (int s = 0; s < segs; ++s)
            attn.split_partial(c, head, blocks, seg_tiles, s * seg_tiles, s);
        submit_wait(c);
        const double tp = now_ms() - t0;
        t0 = now_ms();
        for (int r = 0; r < 10; ++r) attn.split_combine(c, head, blocks, segs);
        submit_wait(c);
        const double tc = (now_ms() - t0) / 10.0;
        std::printf("timing: %d partials %.3f ms (%.3f/segment), combine %.3f ms "
                    "(%.3f GB/s)\n", segs, tp, tp / segs, tc,
                (double)segs * (state_bytes + ml_bytes) / (tc * 1e6));
    }

    run("pass 1");
    std::vector<uint8_t> o1((uint8_t *)ho.p, (uint8_t *)ho.p + q_bytes);
    if (getenv("ATTN_DUMP")) {
        FILE *f = std::fopen(getenv("ATTN_DUMP"), "wb");
        if (!f) die("cannot write %s", getenv("ATTN_DUMP"));
        std::fwrite(o1.data(), 1, q_bytes, f);
        std::fclose(f);
    }
    run("pass 2");
    size_t diff12 = 0;
    {
        const uint16_t *a = (const uint16_t *)o1.data(), *b = (const uint16_t *)ho.p;
        for (size_t i = 0; i < q_bytes / 2; ++i) diff12 += a[i] != b[i];
    }
    std::printf("repeat pass: %zu/%zu values differ  %s\n", diff12, q_bytes / 2,
            diff12 ? "NOT DETERMINISTIC" : "deterministic");

    std::vector<int> ref_blocks;
    {
        std::ifstream f(ref + "/ref_blocks.txt");
        for (int b; f >> b;) ref_blocks.push_back(b);
    }
    if (ref_blocks.empty()) ref_blocks = {0, 1};
    auto band_ok = [&](const uint16_t *o, int block, const std::vector<uint8_t> &refbuf,
                       const char *what) {
        const float *r = (const float *)refbuf.data();
        double dot = 0, na = 0, nb = 0, maxabs = 0, maxrel = 0;
        size_t out_band = 0;
        for (int q = 0; q < 64; ++q) {
            for (int d = 0; d < 128; ++d) {
                const float got = bf16_to_f32(o[(size_t)block * 64 * 128 + q * 128 + d]);
                const float want = r[q * 128 + d];
                dot += (double)got * want;
                na += (double)got * got;
                nb += (double)want * want;
                const double e = std::fabs((double)got - want);
                maxabs = std::max(maxabs, e);
                maxrel = std::max(maxrel, e / (std::fabs((double)want) + 1e-3));
                if (e > 2e-3 + 6e-3 * std::fabs((double)want)) ++out_band;
            }
        }
        const double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
        const bool ok = cos > 0.9999 && out_band == 0;
        std::printf("  %-5s block %3d: cos=%.7f  max|diff|=%.3g  maxrel=%.3g  out-of-band=%zu  %s\n",
                what, block, cos, maxabs, maxrel, out_band, ok ? "PASS" : "FAIL");
        return ok;
    };
    bool ok = diff12 == 0;

    auto o_seg = o1;
    std::printf("fp64 reference (band 2e-3 + 6e-3|v|, cos > 0.9999):\n");
    for (int b : ref_blocks) {
        auto r = slurp(fmt("%s/ref_o_block%d.f32", ref.c_str(), b));
        ok &= band_ok((const uint16_t *)o_seg.data(), b, r, segs == 1 ? "whole" : scheme.c_str());
    }

    // `whole` on the same planes: same band, plus the segmented-vs-whole difference
    {
        fill_zero(c, do_.p, q_bytes);
        submit_wait(c);
        double t0 = now_ms();
        attn.whole(c, head, blocks, tiles);
        submit_wait(c);
        double t1 = now_ms();
        copy_d2h(c, ho.p, do_.p, q_bytes);
        submit_wait(c);
        std::printf("whole: S=%d blocks=%d  %.3f ms\n", S, blocks, t1 - t0);
    }
    size_t diff_whole = 0;
    double max_abs = 0;
    {
        const uint16_t *a = (const uint16_t *)o_seg.data(), *b = (const uint16_t *)ho.p;
        for (size_t i = 0; i < q_bytes / 2; ++i) {
            diff_whole += a[i] != b[i];
            max_abs = std::max(max_abs, std::fabs((double)bf16_to_f32(a[i]) - bf16_to_f32(b[i])));
        }
    }
    std::printf("%d segments (%s) vs whole: %zu/%zu values differ, max|diff|=%.3g\n",
            segs, scheme.c_str(), diff_whole, q_bytes / 2, max_abs);
    std::printf("whole kernel vs fp64 reference:\n");
    for (int b : ref_blocks) {
        auto r = slurp(fmt("%s/ref_o_block%d.f32", ref.c_str(), b));
        ok &= band_ok((const uint16_t *)ho.p, b, r, "whole");
    }
    std::printf("%s\n", ok ? "ALL CHECKS PASS" : "CHECKS FAILED");
    return ok ? 0 : 1;
}
