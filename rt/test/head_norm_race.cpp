// head_norm_race.cpp -- does this driver order two dependent kernel dispatches?
//
// `CardRun::real_heads()` normalises the block output for the output heads with
// two dispatches on one Level Zero command list:
//
//     rms_ada_rows  : x[rows][d] bf16 -> o_tok_[rows][d] bf16
//     bf16_to_f32   : o_tok_[rows][d]    -> proj_c[rows][d] f32
//
// The second kernel reads what the first one wrote.  This program runs exactly
// that pair (the same zebin, the same arguments) `iters` times with a fresh
// input every iteration and compares the f32 result against a host reference.
// A stale observation means the cast read the *previous* iteration's o_tok_,
// i.e. the two dispatches were not ordered against each other.
//
//   ./build/head_norm_race [rows_csv] [iters]
//     barrier=0 (default) reproduces the hazard, barrier=1 inserts
//     zeCommandListAppendBarrier between the two dispatches (what the runtime now
//     does) and must be clean at every row count.
//
// REAL_INPUT.md: at rows=112 one wave covers the whole grid, the cast workgroups
// start together with the norm workgroups, and the last output-head chunk
// reverts to the previous chunk.  Larger grids overlap only in the tail, where
// the cast reads rows the norm wrote long before, so the defect becomes rare -
// which is exactly why the 640-row audio head showed it only ~1 run in 20.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "l0.h"
#include "rt.h"

int main(int argc, char **argv) {
    const std::string csv = argc > 1 ? argv[1] : "64,112,448,640,1024,2048";
    const int iters = argc > 2 ? atoi(argv[2]) : 20;
    const int barrier = argc > 3 ? atoi(argv[3]) : 0;
    const int d = 5376;

    Ze z;
    z.init(1);
    Card &c = z.cards[0];
    Module pack;
    pack.load(z, c.dev, "build/kernels/pack_dg2.bin");
    Kernel krms{pack.kernel("rms_ada_rows")};
    Kernel kb2f{pack.kernel("bf16_to_f32")};
    Kernel kzero{pack.kernel("zero_bf16")};

    // a = 1, b = 0, idx = 0: the chain is then a pure rmsnorm, so the expected
    // value of every element is computable on the host.
    long maxrows = 1;
    for (size_t i = 0; i < csv.size();) {
        const long r = std::strtol(csv.c_str() + i, nullptr, 10);
        maxrows = std::max(maxrows, r);
        i = csv.find(',', i);
        if (i == std::string::npos) break;
        ++i;
    }
    const size_t nd = size_t(maxrows) * d;
    Buf x, tmp, outc, htab, hidx, hx, hout;
    x.dev_alloc(z, c.dev, nd * 2, "x");
    tmp.dev_alloc(z, c.dev, nd * 2, "tmp");
    outc.dev_alloc(z, c.dev, nd * 4, "out");
    htab.host_alloc(z, size_t(d) * 4 * 2, "tab");
    std::vector<float> tabv(size_t(d), 1.0f);
    copy_h2d(c, htab.p, tabv.data(), tabv.size() * 4);        // a = 1
    Buf htab2;
    htab2.host_alloc(z, size_t(d) * 4, "tab2");
    std::vector<float> zerov(size_t(d), 0.0f);
    copy_h2d(c, htab2.p, zerov.data(), zerov.size() * 4);     // b = 0
    hidx.host_alloc(z, size_t(maxrows) * 2, "idx");
    std::memset(hidx.p, 0, size_t(maxrows) * 2);
    hx.host_alloc(z, nd * 2, "hx");
    hout.host_alloc(z, nd * 4, "hout");
    (void)kzero;
    submit_wait(c);

    std::printf("%6s %6s %8s %s\n", "rows", "iters", "stale", "worst rel err (stale rows only)");
    for (size_t i = 0; i < csv.size();) {
        const int rows = int(std::strtol(csv.c_str() + i, nullptr, 10));
        i = csv.find(',', i);
        if (i == std::string::npos) i = csv.size();
        else ++i;
        if (rows <= 0) continue;
        uint16_t *hxb = hx.as<uint16_t>();
        std::vector<double> ref(size_t(rows) * d);
        int stale = 0;
        double worst = 0;
        for (int it = 0; it < iters; ++it) {
            // a fresh input every iteration: a stale read is then unmistakable
            const float scale = 1.0f + 0.5f * float(it + 1);
            for (int r = 0; r < rows; ++r) {
                double ss = 0;
                for (int j = 0; j < d; ++j) {
                    const float v = scale * bf16_to_f32(f32_to_bf16(
                            0.5f + 0.5f * float(((j * 1103515245u + r * 12345u + it) % 1000)) / 1000.0f));
                    hxb[size_t(r) * d + j] = f32_to_bf16(v);
                    ss += double(v) * double(v);
                }
                const double inv = 1.0 / std::sqrt(ss / d + 1e-5);
                for (int j = 0; j < d; ++j) {
                    const float v = bf16_to_f32(hxb[size_t(r) * d + j]);
                    // the kernel stores bf16, then the cast widens it again
                    ref[size_t(r) * d + j] = bf16_to_f32(f32_to_bf16(float(double(v) * inv)));
                }
            }
            copy_h2d(c, x.p, hxb, size_t(rows) * d * 2);
            submit_wait(c);

            krms.group_size(256);
            krms.arg_ptr(0, x.p);
            krms.arg_ptr(1, htab.p);
            krms.arg_ptr(2, htab2.p);
            krms.arg_ptr(3, hidx.p);
            krms.arg_ptr(4, tmp.p);
            krms.arg_i32(5, d);
            krms.arg_f32(6, 1e-5f);
            launch(c, krms, uint32_t(rows));
            if (barrier) dev_barrier(c);
            const size_t n = size_t(rows) * d;
            kb2f.group_size(256);
            kb2f.arg_ptr(0, tmp.p);
            kb2f.arg_ptr(1, outc.p);
            kb2f.arg_u32(2, uint32_t(n));
            launch(c, kb2f, uint32_t((n + 255) / 256));
            submit_wait(c);

            copy_d2h(c, hout.p, outc.p, n * 4);
            submit_wait(c);
            const float *o = hout.as<float>();
            int bad = 0;
            double wr = 0;
            for (size_t k = 0; k < n; ++k) {
                const double want = ref[k];
                const double got = o[k];
                if (want == 0.0 && got == 0.0) continue;
                const double rel = std::fabs(got - want) / std::max(1e-30, std::fabs(want));
                if (rel > 2e-2) {
                    ++bad;
                    wr = std::max(wr, std::min(rel, 1e3));
                }
            }
            if (bad) {
                ++stale;
                worst = std::max(worst, wr);
            }
        }
        std::printf("%6d %6d %8d %14.3g   (barrier=%d)\n", rows, iters, stale, worst, barrier);
        std::fflush(stdout);
    }
    std::printf("head_norm_race: barrier=%d - a non-zero `stale` column means the second dispatch "
                "read the previous iteration's producer output\n", barrier);
    return 0;
}
