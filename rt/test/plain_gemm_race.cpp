// plain_gemm_race.cpp -- is the plain oneDNN matmul's wrong-row a race or the GEMM?
//
// OUTCOME (2026-12-10): neither.  The real defect was one stage upstream of the
// matmul - the output head's norm (rms_ada_rows) and the bf16->f32 cast that
// feeds the GEMM are two dispatches on one command list that this driver does not
// order, and for a one-wave grid the cast converted the previous chunk.  This
// program cannot see that: its producer (mode 1, the same bf16_to_f32 kernel)
// re-converts an UNCHANGED bf16 buffer, so a stale read converts the same bytes.
// The mechanism and the fix are in REAL_INPUT.md ("Interlude: the last head
// chunk"); test/head_norm_race.cpp is the reproducer that does see it.  Keeping
// this file: it is what rules the matmul out, and it is a useful A/B harness for
// the GEMM itself.
//
// The real path feeds the output heads like this:
//   o_tok_ (bf16, written by rms_ada_rows) --bf16_to_f32 kernel--> proj_c (f32)
//   --plain oneDNN matmul--> head_c (f32) --D2H--> host
// With N=32 (the audio head) one run in two had a *single* audio row wrong by
// |dx| ~ 2.0 on |x| ~ 0.9, and the P=1 video head's last partial chunk (112 rows)
// was wrong as well.  This program runs the same sequence and counts wrong rows,
// so the defect can be characterised (race vs. tile/tail) and later fixed.
//
//   ./build/plain_gemm_race <M> <N> <iters> <mode>
//     mode 0: A is uploaded from the host once, GEMM repeated (no producer kernel)
//     mode 1: A is produced by bf16_to_f32 from a bf16 buffer before every GEMM
//             (exactly what real_heads does)
//     mode 2: like 1 but with the video head's shape run first (M=2048, N=96)
//     mode 3: like 1 but a --fill-gib dummy device buffer is touched first, i.e.
//             the card is pushed into the spilling regime the real run lives in
//             (6.7 GiB of fixed buffers on an 8 GiB card)
//
// Every wrong row is printed with its index and the first few values, so a
// repeated failure gives the address/row pattern.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gemm.h"
#include "l0.h"
#include "rt.h"

static int g_wrong_rows = 0, g_runs = 0;

int main(int argc, char **argv) {
    const int M = argc > 1 ? atoi(argv[1]) : 640;
    const int K = 5376;
    const int N = argc > 2 ? atoi(argv[2]) : 32;
    const int iters = argc > 3 ? atoi(argv[3]) : 100;
    const int mode = argc > 4 ? atoi(argv[4]) : 1;
    const int fill_gib = argc > 5 ? atoi(argv[5]) : 0;

    Ze z;
    z.init(1);
    Card &c = z.cards[0];
    Gemm g;
    g.init(c, z.driver, z.ctx);
    Module pack;
    pack.load(z, c.dev, "build/kernels/pack_dg2.bin");
    Kernel kb2f{pack.kernel("bf16_to_f32")};

    // A: random f32, exactly representable in bf16 so the two paths compare
    std::vector<float> A(size_t(M) * K), W(size_t(K) * N), ref(size_t(M) * N);
    Rng rng(11);
    std::vector<uint16_t> Ab(size_t(M) * K);
    for (size_t i = 0; i < A.size(); ++i) {
        const float v = float(rng.uni() - 0.5f);
        A[i] = bf16_to_f32(f32_to_bf16(v));      // make it bf16-exact
        Ab[i] = f32_to_bf16(A[i]);
    }
    for (auto &v : W) v = float(rng.uni() - 0.5f);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += double(A[size_t(m) * K + k]) * W[size_t(k) * N + n];
            ref[size_t(m) * N + n] = float(s);
        }

    Buf dA, dAb, dW, dC, hC;
    dA.dev_alloc(z, c.dev, A.size() * 4, "A");
    dAb.dev_alloc(z, c.dev, Ab.size() * 2, "Ab");
    dW.dev_alloc(z, c.dev, W.size() * 4, "W");
    dC.dev_alloc(z, c.dev, size_t(M) * N * 4, "C");
    hC.host_alloc(z, size_t(M) * N * 4, "hC");
    copy_h2d(c, dAb.p, Ab.data(), Ab.size() * 2);
    copy_h2d(c, dW.p, W.data(), W.size() * 4);
    if (mode == 0) copy_h2d(c, dA.p, A.data(), A.size() * 4);
    submit_wait(c);

    if (fill_gib > 0) {
        // touch every page so the driver has to back (and, past 8 GiB, spill) it.
        // A single >4 GiB zeMemAllocDevice fails with OUT_OF_DEVICE_MEMORY even on
        // an empty card, so allocate in 2 GiB chunks like the real path does.
        std::vector<Buf *> dummy;
        for (int g = 0; g < fill_gib; g += 2) {
            Buf *b = new Buf;
            b->dev_alloc(z, c.dev, size_t(2) << 30, "fill");
            dummy.push_back(b);
        }
        const size_t chunk = size_t(256) << 20;
        std::vector<uint8_t> hbuf(chunk, 0x5A);
        Buf hpin;
        hpin.host_alloc(z, chunk, "hfill");
        std::memcpy(hpin.p, hbuf.data(), chunk);
        for (Buf *b : dummy)
            for (size_t off = 0; off < (size_t(2) << 30); off += chunk) {
                copy_h2d(c, (uint8_t *)b->p + off, hpin.p, chunk);
                submit_wait(c);
            }
        logf("plain_gemm_race: %d GiB dummy device buffer touched", fill_gib);
    }

    // the video head's shape, run first in mode 2 (as the real path does)
    Buf dA2, dC2;
    const int M2 = 2048, N2 = 96;
    std::vector<float> A2(size_t(M2) * K, 0.01f);
    if (mode == 2) {
        dA2.dev_alloc(z, c.dev, A2.size() * 4, "A2");
        dC2.dev_alloc(z, c.dev, size_t(M2) * N2 * 4, "C2");
        copy_h2d(c, dA2.p, A2.data(), A2.size() * 4);
        submit_wait(c);
    }

    for (int it = 0; it < iters; ++it) {
        if (mode >= 1) {
            kb2f.group_size(256);
            kb2f.arg_ptr(0, dAb.p);
            kb2f.arg_ptr(1, dA.p);
            kb2f.arg_u32(2, (uint32_t)(size_t(M) * K));
            launch(c, kb2f, (uint32_t)((size_t(M) * K + 255) / 256));
            submit_wait(c);
        }
        if (mode == 2) g.run_plain(dA2.p, dW.p, dC2.p, M2, K, N2, 0, 0, 0);
        g.run_plain(dA.p, dW.p, dC.p, M, K, N, 0, 0, 0);
        copy_d2h(c, hC.p, dC.p, size_t(M) * N * 4);
        submit_wait(c);
        const float *C = hC.as<float>();
        ++g_runs;
        for (int m = 0; m < M; ++m) {
            double num = 0, den = 0;
            for (int n = 0; n < N; ++n) {
                const double d = double(C[size_t(m) * N + n]) - ref[size_t(m) * N + n];
                num += d * d;
                den += double(ref[size_t(m) * N + n]) * ref[size_t(m) * N + n];
            }
            const double rel = std::sqrt(num / (den + 1e-300));
            if (rel > 1e-3) {
                ++g_wrong_rows;
                if (g_wrong_rows <= 12)
                    logf("  it %3d row %4d rel %.3e  got %.6f %.6f  want %.6f %.6f", it, m, rel,
                            C[size_t(m) * N + 0], C[size_t(m) * N + 1], ref[size_t(m) * N + 0],
                            ref[size_t(m) * N + 1]);
            }
        }
    }
    logf("plain_gemm_race M=%d N=%d iters=%d mode=%d: %d wrong rows in %d GEMMs -> %s", M, N,
            iters, mode, g_wrong_rows, g_runs, g_wrong_rows ? "REPRODUCED" : "clean");
    return g_wrong_rows ? 1 : 0;
}
