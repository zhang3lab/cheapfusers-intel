// gemm_test.cpp -- cinfba scheme-B GEMM through oneDNN ZE + our L0 buffers.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../src/gemm.h"
#include "../src/l0.h"
#include "../src/rt.h"
#include "cinfba/cinfba_schemeB.hpp"

int main(int argc, char **argv) {
    const int M = argc > 1 ? atoi(argv[1]) : 128;
    const int K = argc > 2 ? atoi(argv[2]) : 5376;
    const int N = argc > 3 ? atoi(argv[3]) : 21504;
    // optional cinfba exponent base (the `ch` token): 0 = env / default 64
    const int HARG = argc > 4 ? atoi(argv[4]) : 0;
    logf("gemm_test M=%d K=%d N=%d  token=%s", M, K, N, cinfba_token(K, N).c_str());

    std::vector<uint16_t> A(size_t(M) * K), W(size_t(K) * N);
    std::vector<uint8_t> stream(size_t(N) / 4 * (size_t(K) / 2) * 12, 0);
    Rng rng(7);
    for (size_t i = 0; i < A.size(); ++i) {
        float v = 0.5f + rng.uni() * 0.5f;
        A[i] = f32_to_bf16(v);
    }
    // encodeable bf16: E in [128,143] -> q in [0,7] with H=64
    int bad = 0;
    const int HB = HARG ? HARG : 64;
    for (int n0 = 0; n0 < N; n0 += 4)
        for (int k0 = 0; k0 < K; k0 += 2) {
            uint16_t w[4][2];
            int H[4] = {HB, HB, HB, HB};
            for (int r = 0; r < 4; ++r)
                for (int j = 0; j < 2; ++j) {
                    int k = k0 + j, n = n0 + r;
                    uint16_t e = uint16_t(2 * HB + ((k * 7 + n * 3) % 16));
                    uint16_t s = uint16_t((n + k) & 1);
                    uint16_t mant = uint16_t((n * 11 + k * 5) & 0x7F);
                    w[r][j] = uint16_t((s << 15) | (e << 7) | mant);
                    W[size_t(k) * N + n] = w[r][j];
                }
            uint8_t rec[cinfbaB::kRecordBytes];
            if (!cinfbaB::packRecord(w, H, rec)) { ++bad; continue; }
            cinfbaB::storeRecordSoA(stream.data(), n0, k0, K, rec);
        }
    if (bad) die("%d weights not encodeable", bad);

    Ze z; z.init(1); Card &c = z.cards[0];
    Buf dA, dW, dC, hC;
    dA.dev_alloc(z, c.dev, A.size() * 2, "A");
    dW.dev_alloc(z, c.dev, stream.size(), "W");
    dC.dev_alloc(z, c.dev, size_t(M) * N * 4, "C");
    hC.host_alloc(z, size_t(M) * N * 4, "hC");
    copy_h2d(c, dA.p, A.data(), A.size() * 2);
    copy_h2d(c, dW.p, stream.data(), stream.size());
    submit_wait(c);

    Gemm g;
    g.init(c, z.driver, z.ctx);
    // RT_GEMM_PRE_M: run one extra GEMM of the same K,N with a different M first
    // (the real runtime interleaves M=2048 chunk GEMMs with the M=T AdaLN one)
    if (getenv("RT_GEMM_PRE_PLAIN")) {
        // mimic the real runtime: a plain bf16 matmul (norm_out) on the same
        // immediate list right before the cinfba AdaLN projection
        Buf dAp, dWb, dCp;
        dAp.dev_alloc(z, c.dev, size_t(M) * 2688 * 2, "Ap");
        dWb.dev_alloc(z, c.dev, size_t(2688) * 10752 * 2, "Wb");
        dCp.dev_alloc(z, c.dev, size_t(M) * 10752 * 4, "Cp");
        copy_h2d(c, dAp.p, A.data(), A.size() * 2);
        submit_wait(c);
        g.run_plain(dAp.p, dWb.p, dCp.p, M, 2688, 10752, 1, 1, 0);
        logf("pre-plain M=%d done", M);
    }
    if (getenv("RT_GEMM_PRE_M")) {
        const int pm = atoi(getenv("RT_GEMM_PRE_M"));
        Buf dAp, dCp;
        dAp.dev_alloc(z, c.dev, size_t(pm) * K * 2, "Ap");
        dCp.dev_alloc(z, c.dev, size_t(pm) * N * 4, "Cp");
        copy_h2d(c, dAp.p, A.data(), A.size() * 2);
        submit_wait(c);
        g.run(dAp.p, dW.p, dCp.p, pm, K, N, 1, HARG);
        logf("pre-GEMM M=%d done", pm);
    }
    if (!g.enabled()) die("oneDNN ZE engine not available");
    for (int it = 0; it < 5; ++it) {
        g.run(dA.p, dW.p, dC.p, M, K, N, -1, HARG);
        logf("gemm[%d]: %.3f ms -> %.2f TF/s", it, g.last_ms(),
                2.0 * M * K * N / (g.last_ms() * 1e-3) / 1e12);
    }
    copy_d2h(c, hC.p, dC.p, size_t(M) * N * 4);
    submit_wait(c);

    const float *C = (const float *)hC.p;
    double worst = 0; int nbad = 0;
    for (int t = 0; t < 32; ++t) {
        int m = int(rng.next() % M), n = int(rng.next() % N);
        if (M <= 32) { m = t % M; n = int(rng.next() % N); }
        double s = 0;
        for (int k = 0; k < K; ++k)
            s += double(bf16_to_f32(A[size_t(m) * K + k])) * double(bf16_to_f32(W[size_t(k) * N + n]));
        double rel = std::fabs(C[size_t(m) * N + n] - s) / (std::fabs(s) + 1e-6);
        worst = std::max(worst, rel);
        if (rel > 5e-2) ++nbad;
    }
    logf("check: max rel err %.3e, %d/32 bad -> %s", worst, nbad, nbad ? "FAIL" : "PASS");
    {
        // row 0 and row 1 of the output, always (the first row of a GEMM is the
        // one a tail-handling bug drops)
        for (int m = 0; m < std::min(M, 4); ++m) {
            double s = 0;
            for (int k = 0; k < K; ++k)
                s += double(bf16_to_f32(A[size_t(m) * K + k])) * double(bf16_to_f32(W[size_t(k) * N + 7]));
            logf("  row %d col 7: got %.6g want %.6g", m, C[size_t(m) * N + 7], s);
            double rel = std::fabs(C[size_t(m) * N + 7] - s) / (std::fabs(s) + 1e-6);
            if (rel > 5e-2) { logf("  row %d IS WRONG (rel %.2e)", m, rel); ++nbad; }
        }
    }
    return nbad ? 1 : 0;
}
