// gemm_f16_bench.cpp -- microbenchmark for the VAE decoder's f16 GEMMs.
//
// The decoder is 36 blocks of four big matmuls plus two per-clip projections.
// With the weights resident (4.83 GB f16) the VAE is compute-bound, so the whole
// decode time is set by how fast oneDNN's Level Zero matmul runs these shapes.
// This bench uses `Gemm::run_plain` (plain oneDNN matmul, no cinfba stream) with
// f16 inputs and compares it against the bf16/f32 variants on the same path.
//
//   ./build/gemm_f16_bench <M> <K> <N> <iters> <dt> <cdt>
//     dt  2 = f16 (default), 1 = bf16, 0 = f32  (A and W)
//     cdt 0 = f32 out (default), 2 = f16 out
//
// Shapes to run (M = tokens per clip; K,N per layer):
//   1792 2048  6144   qkv (fused q/k/v)
//   1792 2048  2048   attn out
//   1792 2048 16384   ffn gate+up   (50 % of the decoder's FLOPs)
//   1792 8192  2048   ffn down
//   1792 2048  3072   proj_out
//   1792   24  2048   proj_in (tiny K; not worth a GEMM)
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gemm.h"
#include "l0.h"
#include "rt.h"

static float hbits_to_f32(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    float v = e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m | 0x400u), int(e) - 25);
    return s ? -v : v;
}

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xff) - 127;
    uint32_t mant = x & 0x7fffffu;
    if (exp == -127) return uint16_t(sign);
    if (exp > 15) return uint16_t(sign | 0x7c00u);
    if (exp < -14) {
        if (exp < -25) return uint16_t(sign);
        const uint32_t m = (0x800000u | mant) >> (uint32_t)(-exp - 14 + 13);
        return uint16_t(sign | m);
    }
    return uint16_t(sign | uint32_t(exp + 15) << 10 | (mant >> 13));
}

int main(int argc, char **argv) {
    const int M = argc > 1 ? atoi(argv[1]) : 1792;
    const int K = argc > 2 ? atoi(argv[2]) : 2048;
    const int N = argc > 3 ? atoi(argv[3]) : 16384;
    const int iters = argc > 4 ? atoi(argv[4]) : 20;
    const int dt = argc > 5 ? atoi(argv[5]) : 2;    // A/W dtype
    const int cdt = argc > 6 ? atoi(argv[6]) : 0;   // C dtype
    const int wlayout = argc > 7 ? atoi(argv[7]) : 0;  // 0 = [K,N] ab, 1 = raw [N,K] ba
    const int use_bias = argc > 8 ? atoi(argv[8]) : 0; // 1 = add an [N] bias via post-op
    const int bytes = dt == 0 ? 4 : 2;

    Ze z;
    z.init(1);
    Card &c = z.cards[0];
    Gemm g;
    g.init(c, z.driver, z.ctx);

    // A: a smooth pattern with unit-ish magnitude; W: small values (a trained
    // decoder's weights are O(1/sqrt(K))).  Exact values do not matter here.
    std::vector<uint8_t> A(size_t(M) * K * bytes), W(size_t(K) * N * bytes);
    Rng rng(7);
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k) {
            float v = 0.5f * float(rng.uni() - 0.5f) + 0.1f * float((m * 7 + k * 3) % 11) - 0.5f;
            if (bytes == 2) {
                uint16_t h = f32_to_f16(v);
                std::memcpy(&A[(size_t(m) * K + k) * 2], &h, 2);
            } else {
                std::memcpy(&A[(size_t(m) * K + k) * 4], &v, 4);
            }
        }
    for (size_t i = 0; i < size_t(K) * N; ++i) {
        float v = 0.02f * float(rng.uni() - 0.5f);
        if (bytes == 2) {
            uint16_t h = f32_to_f16(v);
            std::memcpy(&W[i * 2], &h, 2);
        } else {
            std::memcpy(&W[i * 4], &v, 4);
        }
    }
    if (wlayout) {
        // reinterpret the same bytes as the [N,K] checkpoint layout: transpose
        // the host array so that element (k,n) sits at n*K+k, like safetensors
        std::vector<uint8_t> T(W.size());
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k)
                std::memcpy(&T[(size_t(n) * K + k) * bytes], &W[(size_t(k) * N + n) * bytes], bytes);
        W.swap(T);
    }

    Buf dA, dW, dC, dB;
    dA.dev_alloc(z, c.dev, A.size(), "A");
    dW.dev_alloc(z, c.dev, W.size(), "W");
    dC.dev_alloc(z, c.dev, size_t(M) * N * (cdt == 2 ? 2 : 4), "C");
    copy_h2d(c, dA.p, A.data(), A.size());
    copy_h2d(c, dW.p, W.data(), W.size());
    std::vector<float> bias(static_cast<size_t>(N), 0.0f);
    for (int n = 0; n < N; ++n) bias[n] = 0.001f * float((n * 7) % 13) - 0.006f;
    if (use_bias) {
        if (cdt == 2) {
            std::vector<uint16_t> bh(static_cast<size_t>(N), 0);
            for (int n = 0; n < N; ++n) bh[n] = f32_to_f16(bias[n]);
            dB.dev_alloc(z, c.dev, size_t(N) * 2, "b");
            copy_h2d(c, dB.p, bh.data(), bh.size() * 2);
        } else {
            dB.dev_alloc(z, c.dev, size_t(N) * 4, "b");
            copy_h2d(c, dB.p, bias.data(), bias.size() * 4);
        }
    }
    submit_wait(c);

    const double flop = 2.0 * double(M) * K * N;
    for (int i = 0; i < 3; ++i) g.run_plain(dA.p, dW.p, dC.p, M, K, N, dt, dt, cdt, wlayout, use_bias ? dB.p : nullptr);
    double best = 1e30, sum = 0;
    for (int i = 0; i < iters; ++i) {
        g.run_plain(dA.p, dW.p, dC.p, M, K, N, dt, dt, cdt, wlayout, use_bias ? dB.p : nullptr);
        const double ms = g.last_ms();
        best = std::min(best, ms);
        sum += ms;
    }
    // sanity check: the first few outputs of row 0 against a host f32 reference
    {
        std::vector<uint8_t> crow(size_t(std::min(N, 8)) * (cdt == 2 ? 2 : 4));
        copy_d2h(c, crow.data(), dC.p, crow.size());
        submit_wait(c);
        auto h2f = [cdt](const uint8_t *p8) {
            if (cdt == 2) {
                uint16_t h;
                std::memcpy(&h, p8, 2);
                const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
                float v = e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m | 0x400), int(e) - 25);
                return s ? -v : v;
            }
            float f;
            std::memcpy(&f, p8, 4);
            return f;
        };
        double maxrel = 0;
        for (int n = 0; n < std::min(N, 8); ++n) {
            double ref = 0;
            for (int k = 0; k < K; ++k) {
                auto g = [&](const uint8_t *base, size_t idx) {
                    if (bytes == 2) {
                        uint16_t h;
                        std::memcpy(&h, base + idx * 2, 2);
                        const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
                        float v = e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m | 0x400), int(e) - 25);
                        return s ? -v : v;
                    }
                    float f;
                    std::memcpy(&f, base + idx * 4, 4);
                    return f;
                };
                ref += double(g(A.data(), size_t(0) * K + k)) *
                       double(g(W.data(), wlayout ? size_t(n) * K + k : size_t(k) * N + n));
            }
            if (use_bias) ref += double(cdt == 2 ? hbits_to_f32(f32_to_f16(bias[n])) : bias[n]);
            const double got = h2f(crow.data() + n * (cdt == 2 ? 2 : 4));
            maxrel = std::max(maxrel, std::fabs(got - ref) / std::max(1e-12, std::fabs(ref)));
        }
        logf("  check row0[0:8] vs host dot(K<=256): max rel err %.3e %s", maxrel,
             maxrel < 2e-2 ? "OK" : "*** MISMATCH ***");
    }
    const char *dname = dt == 2 ? "f16" : (dt == 1 ? "bf16" : "f32");
    logf("gemm%s M=%d K=%d N=%d iters=%d  best %.3f ms  avg %.3f ms  -> %.1f TF/s (best), %.1f TF/s (avg)",
         dname, M, K, N, iters, best, sum / iters, flop / (best * 1e-3) / 1e12,
         flop / ((sum / iters) * 1e-3) / 1e12);
    return 0;
}
