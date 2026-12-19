// gemm_det_test.cpp -- is `Gemm::run_plain` bit-reproducible run to run?
//
// The VAE acceptance wants "the same decode twice, bitwise".  oneDNN's Xe matmul
// may split K and reduce with atomics; `run_plain` sets `set_deterministic(true)`
// but the gemmstone kernel override may ignore it.  This test runs one GEMM shape
// twice into two buffers and compares the bytes.
//
//   ./build/gemm_det_test [M K N dt]
#include <cstdio>
#include <cstring>
#include <vector>

#include "gemm.h"
#include "l0.h"
#include "rt.h"

int main(int argc, char **argv) {
    const int M = argc > 1 ? atoi(argv[1]) : 1797;
    const int K = argc > 2 ? atoi(argv[2]) : 2048;
    const int N = argc > 3 ? atoi(argv[3]) : 2048;
    const int dt = argc > 4 ? atoi(argv[4]) : 2;
    const int cdt = argc > 5 ? atoi(argv[5]) : 0;   // 2 = f16 dst (the w1 GEMM)
    const int bias_f16 = cdt == 2;
    Ze z;
    z.init(1);
    Card &c = z.cards[0];
    Gemm g;
    g.init(c, z.driver, z.ctx);
    const size_t es = dt == 0 ? 4 : 2;
    std::vector<uint8_t> A(size_t(M) * K * es), W(size_t(K) * N * es);
    Rng rng(11);
    for (size_t i = 0; i < A.size() / es; ++i) {
        const float v = 0.3f * (rng.uni() - 0.5f);
        if (dt == 0) std::memcpy(&A[i * es], &v, 4);
        else {
            uint16_t h = f32_to_bf16(v);   // fine as a bit pattern for f16 too: no NaN/inf
            std::memcpy(&A[i * es], &h, 2);
        }
    }
    for (size_t i = 0; i < W.size() / es; ++i) {
        const float v = 0.02f * (rng.uni() - 0.5f);
        if (dt == 0) std::memcpy(&W[i * es], &v, 4);
        else {
            uint16_t h = f32_to_bf16(v);
            std::memcpy(&W[i * es], &h, 2);
        }
    }
    Buf dA, dW, c1, c2, b;
    dA.dev_alloc(z, c.dev, A.size(), "A");
    dW.dev_alloc(z, c.dev, W.size(), "W");
    const size_t osz = size_t(cdt == 2 ? 2 : 4);
    c1.dev_alloc(z, c.dev, size_t(M) * N * osz, "c1");
    c2.dev_alloc(z, c.dev, size_t(M) * N * osz, "c2");
    std::vector<float> bias(size_t(N), 0.01f);
    std::vector<uint16_t> bias16(static_cast<size_t>(N), 0);
    for (int n = 0; n < N; ++n) bias16[n] = f32_to_bf16(bias[n]);
    b.dev_alloc(z, c.dev, size_t(N) * osz, "b");
    copy_h2d(c, dA.p, A.data(), A.size());
    copy_h2d(c, dW.p, W.data(), W.size());
    copy_h2d(c, b.p, bias_f16 ? (const void *)bias16.data() : (const void *)bias.data(), bias.size() * osz);
    submit_wait(c);

    std::vector<uint8_t> r1(size_t(M) * N * osz), r2(size_t(M) * N * osz);
    // perturbation buffers: a second GEMM shape run a varying number of times
    // between iterations, so the L2/queue state in front of our GEMM differs
    Buf dA2, dW2, dC2;
    const int Mp = 1024, Kp = 2048, Np = 2048;
    std::vector<uint8_t> A2(size_t(Mp) * Kp * es, 0), W2(size_t(Kp) * Np * es, 0);
    dA2.dev_alloc(z, c.dev, A2.size(), "A2");
    dW2.dev_alloc(z, c.dev, W2.size(), "W2");
    dC2.dev_alloc(z, c.dev, size_t(Mp) * Np * 4, "c2p");
    copy_h2d(c, dA2.p, A2.data(), A2.size());
    copy_h2d(c, dW2.p, W2.data(), W2.size());
    submit_wait(c);
    // GEMM_DET_FRESH_A: rebuild A with *our own compute kernel* (vae_cast_f16) right
    // before each GEMM, i.e. the way the VAE pipeline feeds its matmuls.  If the GEMM
    // becomes unstable only this way, the race is a kernel-write -> imm-list-GEMM
    // visibility problem rather than the GEMM itself (RESEARCH §16.7).
    const bool fresh_a = getenv("GEMM_DET_FRESH_A") != nullptr;
    Module vmod;
    Kernel k_cast;
    Buf dAf, dA2h;
    if (fresh_a) {
        vmod.load(z, c.dev, "build/kernels/vae_dg2.bin");
        k_cast = Kernel{vmod.kernel("vae_cast_f16")};
        dAf.dev_alloc(z, c.dev, size_t(M) * K * 4, "A_f32");
        dA2h.dev_alloc(z, c.dev, size_t(M) * K * 2, "A_f16");
        std::vector<float> af(size_t(M) * K);
        for (size_t i = 0; i < af.size(); ++i) af[i] = 0.3f * (float((i * 2654435761u) % 1000) / 1000.0f - 0.5f);
        copy_h2d(c, dAf.p, af.data(), af.size() * 4);
        submit_wait(c);
    }
    int diff_runs = 0;
    const int kIters = getenv("GEMM_DET_ITERS") ? atoi(getenv("GEMM_DET_ITERS")) : (getenv("GEMM_DET_VARY") ? 40 : 3);
    for (int it = 0; it < kIters; ++it) {
        void *Aptr = dA.p;
        if (fresh_a) {
            k_cast.group_size(256);
            k_cast.arg_ptr(0, dAf.p);
            k_cast.arg_ptr(1, dA2h.p);
            k_cast.arg_i32(2, M * K);
            launch(c, k_cast, uint32_t((size_t(M) * K / 8 + 255) / 256));
            submit_wait(c);
            Aptr = dA2h.p;
        }
        // perturb the state in front of the GEMM by 0..8 runs of another shape
        for (int q = 0; q < it % 9; ++q)
            g.run_plain(dA2.p, dW2.p, dC2.p, Mp, Kp, Np, dt, dt, 0, 0, nullptr);
        g.run_plain(Aptr, dW.p, c1.p, M, K, N, dt, dt, cdt, 0, b.p);
        g.run_plain(Aptr, dW.p, c2.p, M, K, N, dt, dt, cdt, 0, b.p);
        copy_d2h(c, r1.data(), c1.p, r1.size());
        copy_d2h(c, r2.data(), c2.p, r2.size());
        submit_wait(c);
        size_t nd = 0, nz = 0;
        for (size_t i = 0; i < r1.size(); i += osz) {
            if (std::memcmp(&r1[i], &r2[i], osz)) ++nd;
            if (osz == 2 ? r1[i] == 0 && r1[i + 1] == 0 : *(const float *)&r1[i] == 0.0f) ++nz;
        }
        static std::vector<uint8_t> first;
        size_t nd_prev = 0, nd_prev_first = 0;
        if (first.empty()) first = r1;
        for (size_t i = 0; i < r1.size(); i += osz) nd_prev_first += std::memcmp(&first[i], &r1[i], osz) != 0;
        diff_runs += int(nd != 0);
        {
            uint64_t hv = 1469598103934665603ull;
            for (size_t i = 0; i < r1.size(); ++i) hv = (hv ^ r1[i]) * 1099511628211ull;
            logf("iter %d: fnv(r1) %016llx", it, (unsigned long long)hv);
        }
        if (nd || nd_prev || it < 2)
            logf("iter %d (perturb %d): A vs B %zu differ; vs first iter %zu", it, it % 9, nd,
                 nd_prev_first);
    }
    logf("%s", diff_runs ? "GEMM is NOT bit-reproducible" : "GEMM bit-reproducible within a process");
    return 0;
}
