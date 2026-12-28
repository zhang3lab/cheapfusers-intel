// allreduce_bench.cpp -- host-staged all-reduce microbench for the text TP tensor.
//
// The runtime has no device P2P.  The simplest achievable host-staged all-reduce
// is: every rank D2H its full partial tensor -> host sums the 4 tensors -> every
// rank H2D the full sum.  Per-card PCIe traffic is 2*T bytes (T out + T back);
// the report's old ring model assumed 1.5*T one-way.  The host sum reads 4*T and
// writes T, so its host-memory cost is additional.
//
// This probes copy-only, host-sum-only, and the full pattern.  The sum modes are
// intentionally explicit: `u64` is a memory-bandwidth proxy (not BF16 math),
// `f32` converts BF16->f32, sums, and converts back (the accurate scalar path).
// `avx2` is the same math with AVX2; `avx2nt` adds non-temporal output stores.
//
//   ./build/allreduce_bench [tokens] [iters] [mode:none|u64|f32|avx2|avx2nt] [threads]
#include <algorithm>
#include <cstdint>
#include <immintrin.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "l0.h"
#include "rt.h"

static void sum_u64(const void *a, const void *b, const void *c, const void *d,
                    void *out, size_t bytes, int threads) {
    if (bytes % 8) die("u64 sum needs bytes%%8==0");
    const size_t n = bytes / 8;
    const uint64_t *A = (const uint64_t *)a, *B = (const uint64_t *)b;
    const uint64_t *C = (const uint64_t *)c, *D = (const uint64_t *)d;
    uint64_t *O = (uint64_t *)out;
    threads = std::max(1, std::min(threads, 64));
    if (threads == 1) {
        for (size_t i = 0; i < n; ++i) O[i] = A[i] + B[i] + C[i] + D[i];
        return;
    }
    std::vector<std::thread> ts;
    for (int t = 0; t < threads; ++t) {
        const size_t lo = n * (size_t)t / (size_t)threads;
        const size_t hi = n * (size_t)(t + 1) / (size_t)threads;
        ts.emplace_back([=]() {
            for (size_t i = lo; i < hi; ++i) O[i] = A[i] + B[i] + C[i] + D[i];
        });
    }
    for (auto &th : ts) th.join();
}

static void sum_f32(const void *a, const void *b, const void *c, const void *d,
                    void *out, size_t bytes, int threads) {
    if (bytes % 2) die("f32 sum needs even bytes");
    const size_t n = bytes / 2;
    const uint16_t *A = (const uint16_t *)a, *B = (const uint16_t *)b;
    const uint16_t *C = (const uint16_t *)c, *D = (const uint16_t *)d;
    uint16_t *O = (uint16_t *)out;
    threads = std::max(1, std::min(threads, 64));
    auto work = [&](size_t lo, size_t hi) {
        for (size_t i = lo; i < hi; ++i)
            O[i] = f32_to_bf16(bf16_to_f32(A[i]) + bf16_to_f32(B[i]) +
                               bf16_to_f32(C[i]) + bf16_to_f32(D[i]));
    };
    if (threads == 1) {
        work(0, n);
        return;
    }
    std::vector<std::thread> ts;
    for (int t = 0; t < threads; ++t) {
        const size_t lo = n * (size_t)t / (size_t)threads;
        const size_t hi = n * (size_t)(t + 1) / (size_t)threads;
        ts.emplace_back([=]() { work(lo, hi); });
    }
    for (auto &th : ts) th.join();
}

__attribute__((target("avx2")))
static void sum_f32_avx2_chunk(const uint16_t *A, const uint16_t *B,
                               const uint16_t *C, const uint16_t *D,
                               uint16_t *O, size_t begin_block, size_t end_block) {
    for (size_t blk = begin_block; blk < end_block; ++blk) {
        const size_t off = blk * 8;
        __m128i ra = _mm_loadu_si128((const __m128i *)(A + off));
        __m128i rb = _mm_loadu_si128((const __m128i *)(B + off));
        __m128i rc = _mm_loadu_si128((const __m128i *)(C + off));
        __m128i rd = _mm_loadu_si128((const __m128i *)(D + off));
        __m256 fa = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(ra), 16));
        __m256 fb = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(rb), 16));
        __m256 fc = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(rc), 16));
        __m256 fd = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(rd), 16));
        // same left-to-right order as the scalar reference: (((a+b)+c)+d)
        __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(fa, fb), fc), fd);
        // f32 -> bf16 round-to-nearest-even, matching f32_to_bf16().
        __m256i bits = _mm256_castps_si256(s);
        __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16),
                                       _mm256_set1_epi32(1));
        __m256i round = _mm256_add_epi32(_mm256_set1_epi32(0x7fff), lsb);
        __m256i sh = _mm256_srli_epi32(_mm256_add_epi32(bits, round), 16);
        __m256i pk = _mm256_packus_epi32(sh, sh);
        pk = _mm256_permute4x64_epi64(pk, 0xD8);  // low 128 = 8 bf16
        _mm_storeu_si128((__m128i *)(O + off), _mm256_castsi256_si128(pk));
    }
}

__attribute__((target("avx2")))
static void sum_f32_avx2_chunk_nt(const uint16_t *A, const uint16_t *B,
                                  const uint16_t *C, const uint16_t *D,
                                  uint16_t *O, size_t begin_block, size_t end_block) {
    for (size_t blk = begin_block; blk < end_block; ++blk) {
        const size_t off = blk * 8;
        __m128i ra = _mm_loadu_si128((const __m128i *)(A + off));
        __m128i rb = _mm_loadu_si128((const __m128i *)(B + off));
        __m128i rc = _mm_loadu_si128((const __m128i *)(C + off));
        __m128i rd = _mm_loadu_si128((const __m128i *)(D + off));
        __m256 fa = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(ra), 16));
        __m256 fb = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(rb), 16));
        __m256 fc = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(rc), 16));
        __m256 fd = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(rd), 16));
        __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(fa, fb), fc), fd);
        __m256i bits = _mm256_castps_si256(s);
        __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16),
                                       _mm256_set1_epi32(1));
        __m256i round = _mm256_add_epi32(_mm256_set1_epi32(0x7fff), lsb);
        __m256i sh = _mm256_srli_epi32(_mm256_add_epi32(bits, round), 16);
        __m256i pk = _mm256_packus_epi32(sh, sh);
        pk = _mm256_permute4x64_epi64(pk, 0xD8);
        _mm_stream_si128((__m128i *)(O + off), _mm256_castsi256_si128(pk));
    }
}

static void sum_f32_avx2(const void *a, const void *b, const void *c, const void *d,
                         void *out, size_t bytes, int threads, bool nt) {
    if (bytes % 2) die("avx2 sum needs even bytes");
    if (bytes % 16) die("avx2 sum needs bytes%%16==0");
    if (!__builtin_cpu_supports("avx2")) die("host has no AVX2");
    const size_t blocks = bytes / 16;
    threads = std::max(1, std::min(threads, 64));
    std::vector<std::thread> ts;
    for (int t = 0; t < threads; ++t) {
        const size_t lo = blocks * (size_t)t / (size_t)threads;
        const size_t hi = blocks * (size_t)(t + 1) / (size_t)threads;
        if (lo == hi) continue;
        ts.emplace_back([=]() {
            if (nt)
                sum_f32_avx2_chunk_nt((const uint16_t *)a, (const uint16_t *)b,
                                      (const uint16_t *)c, (const uint16_t *)d,
                                      (uint16_t *)out, lo, hi);
            else
                sum_f32_avx2_chunk((const uint16_t *)a, (const uint16_t *)b,
                                   (const uint16_t *)c, (const uint16_t *)d,
                                   (uint16_t *)out, lo, hi);
        });
    }
    for (auto &th : ts) th.join();
    if (nt) _mm_sfence();
}

int main(int argc, char **argv) {
    int tokens = argc > 1 ? std::atoi(argv[1]) : 24000;
    int iters = argc > 2 ? std::atoi(argv[2]) : 3;
    std::string mode = argc > 3 ? argv[3] : "none";
    int threads = argc > 4 ? std::atoi(argv[4]) : 4;
    if (tokens <= 0 || iters <= 0 || threads <= 0) die("bad arguments");
    if (mode != "none" && mode != "u64" && mode != "f32" && mode != "avx2" && mode != "avx2nt")
        die("mode must be none|u64|f32|avx2|avx2nt");

    const int P = 4;
    const size_t T = size_t(tokens) * 5120 * 2;
    Ze z;
    z.init(P);
    if ((int)z.cards.size() < P) die("need %d cards", P);
    std::vector<Buf> dev(P), hin(P);
    for (int i = 0; i < P; ++i) {
        dev[i].dev_alloc(z, z.cards[i].dev, T, "ar_dev");
        hin[i].host_alloc(z, T, "ar_host");
        std::memset(hin[i].p, 0x3c + i, T);
        copy_h2d(z.cards[i], dev[i].p, hin[i].p, T);
    }
    Buf hsum;
    hsum.host_alloc(z, T, "ar_sum");
    std::memset(hsum.p, 0, T);
    for (int i = 0; i < P; ++i) submit_wait(z.cards[i]);

    if (mode == "avx2" || mode == "avx2nt") {
        const size_t cb = std::min<size_t>(T, size_t(1) << 20);
        Buf chk;
        chk.host_alloc(z, cb, "ar_avx2_check");
        sum_f32(hin[0].p, hin[1].p, hin[2].p, hin[3].p, hsum.p, cb, 1);
        sum_f32_avx2(hin[0].p, hin[1].p, hin[2].p, hin[3].p, chk.p, cb, 1,
                     mode == "avx2nt");
        size_t bad = 0;
        const uint16_t *x = (const uint16_t *)hsum.p, *y = (const uint16_t *)chk.p;
        for (size_t i = 0; i < cb / 2; ++i) bad += x[i] != y[i];
        std::printf("AVX2 check (%zu KiB): %zu/%zu bf16 words differ\n",
                    cb >> 10, bad, cb / 2);
        if (bad) die("AVX2 sum differs from scalar f32 sum");
    }

    auto do_sum = [&]() {
        if (mode == "u64")
            sum_u64(hin[0].p, hin[1].p, hin[2].p, hin[3].p, hsum.p, T, threads);
        else if (mode == "f32")
            sum_f32(hin[0].p, hin[1].p, hin[2].p, hin[3].p, hsum.p, T, threads);
        else if (mode == "avx2" || mode == "avx2nt")
            sum_f32_avx2(hin[0].p, hin[1].p, hin[2].p, hin[3].p, hsum.p, T, threads,
                         mode == "avx2nt");
    };
    const void *broadcast = (mode == "none") ? hin[0].p : hsum.p;

    auto run = [&]() {
        double t0 = now_ms();
        std::vector<std::thread> th;
        for (int i = 0; i < P; ++i)
            th.emplace_back([&, i]() {
                copy_d2h(z.cards[i], hin[i].p, dev[i].p, T);
                submit_wait(z.cards[i]);
            });
        for (auto &t : th) t.join();
        do_sum();
        std::vector<std::thread> th2;
        for (int i = 0; i < P; ++i)
            th2.emplace_back([&, i]() {
                copy_h2d(z.cards[i], dev[i].p, broadcast, T);
                submit_wait(z.cards[i]);
            });
        for (auto &t : th2) t.join();
        return now_ms() - t0;
    };

    run();  // warm-up
    double sum_ms = 0;
    if (mode != "none") {
        double best = 1e30;
        for (int it = 0; it < iters; ++it) {
            double t0 = now_ms();
            do_sum();
            best = std::min(best, now_ms() - t0);
        }
        sum_ms = best;
    }
    double best = 1e30;
    for (int it = 0; it < iters; ++it) best = std::min(best, run());

    const double traffic = double(2 * T);  // per-card D2H + H2D
    const double calls = double(50 * 2);    // 2 all-reduces/layer x 50 layers
    std::printf("allreduce: tokens=%d T=%.2f MB P=%d mode=%s threads=%d\n",
                tokens, T / 1e6, P, mode.c_str(), threads);
    std::printf("  per allreduce %.3f ms; 100 calls %.2f s; per-card 2T=%.2f MB, %.2f GB/s\n",
                best, best * calls / 1e3, traffic / 1e6, traffic / (best * 1e-3) / 1e9);
    if (mode != "none")
        std::printf("  host sum only %.3f ms (%.2f s for 100 calls)\n",
                    sum_ms, sum_ms * calls / 1e3);
    std::printf("  report model 1.5T at 9 GB/s per allreduce %.3f ms (100 calls %.2f s)\n",
                (1.5 * T) / 9e9 * 1e3, (1.5 * T) / 9e9 * calls);
    return 0;
}
