// adaln_gemm.cpp -- is the pre-denoise AdaLN projection viable as one GPU GEMM?
//
// The AdaLN projection is a matrix-vector product per (layer, timestep):
//     out[t][n] = sum_k W_l[n][k] * silu(temb[t])[k]      n < 96768 = 6*d*3
// Today it runs on the CPU once per step for the step's 2..3 timesteps (78 GFLOP
// and 26 GiB of checkpoint reads per step, 2.2 s).  Because W_l is static, the
// whole ladder's tables can be computed ONCE before the denoise loop: batch the
// schedule's distinct timesteps into M and one GEMM per layer does the lot.
//
// This checks the two things that decide whether that is viable:
//   * does oneDNN's plain bf16 matmul write every row (the cinfba kernel's
//     small-M first-row defect is what pushed this projection onto the CPU), and
//   * what does the shape cost, including the 520 MB weight upload per layer.
//
//   ./build/adaln_gemm <M> <K> <N>
// Default shape: M = 99 (a 49-step ladder's distinct timesteps), K = 2688
// (temb_dim), N = 96768 (6*d*3, d = 5376).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gemm.h"
#include "l0.h"
#include "rt.h"

int main(int argc, char **argv) {
    const int M = argc > 1 ? atoi(argv[1]) : 99;
    const int K = argc > 2 ? atoi(argv[2]) : 2688;
    const int N = argc > 3 ? atoi(argv[3]) : 96768;
    // transposed=1: the orientation the checkpoint actually allows without a transpose.
    // The checkpoint stores W as [N][K] = [96768][2688], so use it as the A operand and
    // the (tiny) silu(temb) matrix, transposed, as B:
    //     C[N][T] = W[N][K] * X^T[K][T]
    const int transposed = argc > 4 ? atoi(argv[4]) : 0;

    Ze z;
    z.init(1);
    Card &c = z.cards[0];
    Gemm g;
    g.init(c, z.driver, z.ctx);

    // a bf16 "weight" [K][N] and a bf16 "silu(temb)" [M][K], both bf16-exact
    std::vector<uint16_t> W(size_t(K) * N), X(size_t(M) * K);
    Rng rng(23);
    for (size_t i = 0; i < W.size(); ++i)
        W[i] = f32_to_bf16(float(rng.uni() - 0.5f) * 0.01f);
    for (size_t i = 0; i < X.size(); ++i) X[i] = f32_to_bf16(float(rng.uni() - 0.5f));
    // the transposed orientation needs X^T[K][M] as the B operand (527 KB - trivial to
    // build on the host, unlike the 520 MB weight matrix)
    // the checkpoint stores the weight as [N][K]; the natural orientation reads it
    // directly, so keep a copy in that layout for the transposed experiment
    std::vector<uint16_t> Wnk(size_t(N) * K);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) Wnk[size_t(n) * K + k] = W[size_t(k) * N + n];
    std::vector<uint16_t> XT(size_t(K) * M);
    for (int r = 0; r < M; ++r)
        for (int k = 0; k < K; ++k) XT[size_t(k) * M + r] = X[size_t(r) * K + k];

    Buf dW, dX, dC, hC;
    double t0 = now_ms();
    dW.dev_alloc(z, c.dev, W.size() * 2, "W");
    dX.dev_alloc(z, c.dev, X.size() * 2, "X");
    dC.dev_alloc(z, c.dev, size_t(M) * N * 4, "C");
    hC.host_alloc(z, size_t(M) * N * 4, "hC");
    copy_h2d(c, dW.p, transposed ? Wnk.data() : W.data(), W.size() * 2);
    copy_h2d(c, dX.p, transposed ? XT.data() : X.data(), X.size() * 2);
    submit_wait(c);
    const double t_up = now_ms() - t0;

    double t1 = now_ms();
    if (transposed)
        g.run_plain(dW.p, dX.p, dC.p, /*M=*/N, /*K=*/K, /*N=*/M, 1, 1, 0);  // C[N][M]
    else
        g.run_plain(dX.p, dW.p, dC.p, M, K, N, 1, 1, 0);   // bf16 x bf16 -> f32
    const double t_gemm = now_ms() - t1;
    t1 = now_ms();
    copy_d2h(c, hC.p, dC.p, size_t(M) * N * 4);
    submit_wait(c);
    const double t_down = now_ms() - t1;
    // both orientations produce the same [M][N] matrix; the transposed one arrives as
    // C[n][t], so index through a lambda
    const float *Craw = hC.as<float>();
    auto C = [&](int r, int j) { return transposed ? Craw[size_t(j) * M + r] : Craw[size_t(r) * N + j]; };

    // reference: a few (row, col) pairs in double, including the first and last row
    const int rows[] = {0, 1, M / 2, M - 1};
    const int cols[] = {0, 1, 7, N / 2, N - 2, N - 1};
    double worst = 0;
    int checked = 0;
    for (int r : rows)
        for (int j : cols) {
            double s = 0;
            for (int k = 0; k < K; ++k)
                s += double(bf16_to_f32(W[size_t(k) * N + j])) * double(bf16_to_f32(X[size_t(r) * K + k]));
            const double got = C(r, j);
            const double rel = std::fabs(got - s) / (std::fabs(s) + 1e-30);
            worst = std::max(worst, rel);
            ++checked;
            if (rel > 2e-2)
                logf("  MISMATCH row %d col %d: got %.6g want %.6g (rel %.2e)", r, j, got, s, rel);
        }
    // "every row written?": a row the kernel skipped stays 0 in a fresh buffer, so
    // count all-zero rows and non-finite values over the whole output
    size_t zero_rows = 0, nonfinite = 0;
    for (int r = 0; r < M; ++r) {
        int nz = 0;
        for (int j = 0; j < N; ++j) {
            const float v = C(r, j);
            if (!std::isfinite(v)) ++nonfinite;
            nz += (v != 0.0f);
        }
        zero_rows += (nz == 0);
    }
    logf("adaln_gemm M=%d K=%d N=%d transposed=%d: upload %.1f ms (%.2f GB/s), gemm %.1f ms (%.1f TFLOP/s), "
         "readback %.1f ms (%.2f GB/s)", M, K, N, transposed, t_up, W.size() * 2 / (t_up * 1e6), t_gemm,
         2.0 * M * K * N / (t_gemm * 1e9), t_down, double(M) * N * 4 / (t_down * 1e6));
    logf("  checked %d dot products, worst rel %.2e; all-zero rows %zu/%d, non-finite %zu",
            checked, worst, zero_rows, M, nonfinite);
    logf("  %s", (zero_rows == 0 && nonfinite == 0 && worst < 2e-2) ? "PASS" : "FAIL");
    return (zero_rows == 0 && nonfinite == 0 && worst < 2e-2) ? 0 : 1;
}
