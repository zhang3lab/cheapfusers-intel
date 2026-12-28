// qwen3vl_cinfba_test.cpp -- Qwen3-VL cinfba GEMM path on every tower shape.
//
// Two modes per shape:
//   inside   : every exponent is inside [2H,2H+15] -> zero escapes, the
//              encoder/kernel path is the lossless scheme-B decode;
//   escape   : ~1% of records get one out-of-window exponent -> sentinel
//              records + [stream][escval] sidecar, exercising the escape
//              branch that the Qwen package uses.
// Both compare the device cinfba GEMM with the plain BF16 GEMM.  The cinfba
// path is pinned to the gemmstone kernel; the plain BF16 baseline lets oneDNN
// auto-select (JIT Xe for the fc2 N=1152 shape).  The fc2 worddiff is therefore
// the implementation difference, not the encoder.  The final qkv_legacy
// diagnostic compares the native N=3456 cinfba qkv with the old expanded
// N=6144 plain BF16 qkv (real dims), which is the old BF16 tower's qkv shape;
// it is informational.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/gemm.h"
#include "../src/l0.h"
#include "../src/qwen3vl_common.h"
#include "../src/rt.h"

using namespace qwen3vl;

struct Shape { int M, K, N, H; const char *name; };

static uint16_t make_val(Rng &rng, int ebase) {
    const uint32_t sign = rng.uni() < 0.5f ? 0u : 0x8000u;
    const uint32_t e = uint32_t(ebase + int(rng.uni() * 16.0f));
    return uint16_t(sign | (e << 7) | uint32_t(rng.uni() * 128.0f));
}

static uint16_t make_a(Rng &rng) {
    const uint32_t sign = rng.uni() < 0.5f ? 0u : 0x8000u;
    const uint32_t e = 125u + uint32_t(rng.uni() * 3.0f);
    return uint16_t(sign | (e << 7) | uint32_t(rng.uni() * 128.0f));
}

static uint16_t make_bias(Rng &rng) {
    const uint32_t sign = rng.uni() < 0.5f ? 0u : 0x8000u;
    const uint32_t e = 120u + uint32_t(rng.uni() * 3.0f);
    return uint16_t(sign | (e << 7) | uint32_t(rng.uni() * 128.0f));
}

static std::string fmt_mode(bool escape_mode, bool use_bias) {
    std::string m = escape_mode ? "escape" : "inside";
    if (use_bias) m += "+bias";
    return m;
}

static void corrupt_escape_records(std::vector<uint16_t> &W, int N, int K, int H) {
    int recs = 0;
    for (int n0 = 0; n0 < N; n0 += 16)
        for (int g = 0; g < 4; ++g)
            for (int p = 0; p < K / 2; ++p) {
                uint32_t hsh = uint32_t(n0) * 0x9E3779B1u ^ uint32_t(g) * 0x85EBCA77u ^
                               uint32_t(p) * 0xC2B2AE3Du ^ 0x5bd1e995u;
                hsh ^= hsh >> 15;
                hsh *= 0x2C1B3C6Du;
                hsh ^= hsh >> 12;
                if (hsh % 100u != 0u) continue;
                const int r = int((hsh >> 8) & 3u);
                const int j = int((hsh >> 10) & 1u);
                const int n = n0 + 4 * g + r;
                const int k = 2 * p + j;
                const uint16_t v = W[size_t(n) * K + k];
                const uint32_t E = (hsh & 1u) ? uint32_t(2 * H - 4) : uint32_t(2 * H + 20);
                W[size_t(n) * K + k] = uint16_t((v & 0x807Fu) | (E << 7));
                ++recs;
            }
    (void)recs;
}

static bool run_shape(const Shape &s, bool escape_mode, bool use_bias, Rng &rng,
        bool &printed, bool &ok) {
    const size_t wbytes = size_t(s.N) * s.K * 3 / 2;
    std::vector<uint16_t> A(size_t(s.M) * s.K), W(size_t(s.N) * s.K);
    std::vector<uint16_t> B(size_t(s.N)), C0(size_t(s.M) * s.N), C1(size_t(s.M) * s.N);
    for (auto &v : A) v = make_a(rng);
    for (auto &v : W) v = make_val(rng, 2 * s.H);
    for (auto &v : B) v = make_bias(rng);
    if (escape_mode) corrupt_escape_records(W, s.N, s.K, s.H);

    std::vector<uint8_t> stream(wbytes), esc;
    uint32_t esc_count = 0;
    QwenCinfbaStats st;
    std::string err;
    if (!qwen_cinfba_encode_escape(stream.data(), esc, esc_count, W.data(), 0, s.N, s.N, s.K,
                                   s.H, 4, st, err)) {
        std::printf("%-13s %-8s encode FAIL: %s\n", s.name,
                    fmt_mode(escape_mode, use_bias).c_str(), err.c_str());
        ok = false;
        return false;
    }
    if (esc_count != esc.size() / 16 || st.escaped_records != esc_count) {
        std::printf("%-13s %-8s escape count mismatch (%u vs %zu, st=%llu)\n", s.name,
                    fmt_mode(escape_mode, use_bias).c_str(), esc_count, esc.size() / 16,
                    (unsigned long long)st.escaped_records);
        ok = false;
        return false;
    }
    if (!escape_mode && esc_count != 0) {
        // The 0xFFFFFFFF code collision is astronomically rare but handled.
        std::printf("%-13s inside unexpected escapes=%u\n", s.name, esc_count);
    }

    Ze z;
    z.init(1);
    Card &c = z.cards[0];
    Gemm g;
    g.init(c, z.driver, z.ctx);
    g.set_weight_scale(1.0f);

    Buf dA, dW, dWb, dB, dC, hC;
    dA.dev_alloc(z, c.dev, A.size() * 2, "A");
    dW.dev_alloc(z, c.dev, stream.size() + esc.size(), "W");
    dWb.dev_alloc(z, c.dev, W.size() * 2, "Wb");
    dB.dev_alloc(z, c.dev, B.size() * 2, "B");
    dC.dev_alloc(z, c.dev, C0.size() * 2, "C");
    hC.host_alloc(z, C0.size() * 2, "hC");
    copy_h2d(c, dA.p, A.data(), A.size() * 2);
    copy_h2d(c, dW.p, stream.data(), stream.size());
    if (!esc.empty()) copy_h2d(c, reinterpret_cast<uint8_t *>(dW.p) + stream.size(), esc.data(), esc.size());
    copy_h2d(c, dWb.p, W.data(), W.size() * 2);
    copy_h2d(c, dB.p, B.data(), B.size() * 2);
    submit_wait(c);

    g.run_plain(dA.p, dWb.p, dC.p, s.M, s.K, s.N, 1, 1, 1, 1,
            use_bias ? dB.p : nullptr);
    copy_d2h(c, hC.p, dC.p, C0.size() * 2);
    submit_wait(c);
    std::memcpy(C0.data(), hC.p, C0.size() * 2);

    g.run(dA.p, dW.p, dC.p, s.M, s.K, s.N, 0, s.H, use_bias ? dB.p : nullptr);
    copy_d2h(c, hC.p, dC.p, C1.size() * 2);
    submit_wait(c);
    std::memcpy(C1.data(), hC.p, C1.size() * 2);

    double mx = 0;
    int bad = 0;
    int64_t diff = 0;
    for (size_t i = 0; i < C0.size(); ++i) {
        if (C0[i] != C1[i]) ++diff;
        const double e = std::fabs(bf16_to_f32(C0[i]) - bf16_to_f32(C1[i]));
        const double tol = 0.05 + 0.03 * std::fabs(bf16_to_f32(C0[i]));
        if (e > tol) ++bad;
        if (e > mx) mx = e;
    }
    std::printf("%-13s %-8s M=%3d K=%5d N=%5d H=%d esc=%6u maxabs=%.4g bad=%d worddiff=%lld %s\n",
                s.name, fmt_mode(escape_mode, use_bias).c_str(), s.M, s.K, s.N, s.H, esc_count, mx,
                bad, (long long)diff, bad ? "FAIL" : "PASS");
    printed = true;
    if (bad) ok = false;
    return bad == 0;
}

// Informational: the old BF16 vision tower used an expanded qkv weight
// (N=3456 -> N=6144 with zero rows) and the old rope kernel; the escape tower
// uses the native N=3456 qkv.  Compare the first 3456 columns of the plain
// N=6144 output with the native cinfba N=3456 output.
static void run_qkv_legacy(Rng &rng, int H) {
    const int M = 64, K = 1152, N0 = 3456, Np = 6144;
    std::vector<uint16_t> A(size_t(M) * K), W(size_t(N0) * K),
        We(size_t(Np) * K, 0);
    for (auto &v : A) v = make_a(rng);
    for (auto &v : W) v = make_val(rng, 2 * H);
    // Old vision layout: [Q/K/V][head][128], d<72 real, d>=72 zero.
    for (int t = 0; t < 3; ++t)
        for (int h = 0; h < 16; ++h)
            for (int d = 0; d < 72; ++d) {
                const size_t src = size_t((t * 16 + h) * 72 + d) * K;
                const size_t dst = size_t((t * 16 + h) * 128 + d) * K;
                std::copy(W.begin() + src, W.begin() + src + K, We.begin() + dst);
            }

    std::vector<uint8_t> stream(size_t(N0) * K * 3 / 2), esc;
    uint32_t esc_count = 0;
    QwenCinfbaStats st;
    std::string err;
    if (!qwen_cinfba_encode_escape(stream.data(), esc, esc_count, W.data(), 0, N0, N0, K,
                                   H, 4, st, err)) {
        std::printf("qkv_legacy encode FAIL: %s\n", err.c_str());
        return;
    }
    if (esc_count != 0) std::printf("qkv_legacy escape=%u (unexpected)\n", esc_count);

    Ze z;
    z.init(1);
    Card &c = z.cards[0];
    Gemm g;
    g.init(c, z.driver, z.ctx);
    g.set_weight_scale(1.0f);
    Buf dA, dW, dWp, dC, dCp, hC, hCp;
    dA.dev_alloc(z, c.dev, A.size() * 2, "qkvA");
    dW.dev_alloc(z, c.dev, stream.size() + esc.size(), "qkvW");
    dWp.dev_alloc(z, c.dev, We.size() * 2, "qkvWp");
    dC.dev_alloc(z, c.dev, size_t(M) * N0 * 2, "qkvC");
    dCp.dev_alloc(z, c.dev, size_t(M) * Np * 2, "qkvCp");
    hC.host_alloc(z, size_t(M) * N0 * 2, "qkvhC");
    hCp.host_alloc(z, size_t(M) * Np * 2, "qkvhCp");
    copy_h2d(c, dA.p, A.data(), A.size() * 2);
    copy_h2d(c, dW.p, stream.data(), stream.size());
    if (!esc.empty()) copy_h2d(c, reinterpret_cast<uint8_t *>(dW.p) + stream.size(), esc.data(), esc.size());
    copy_h2d(c, dWp.p, We.data(), We.size() * 2);
    submit_wait(c);

    g.run_plain(dA.p, dWp.p, dCp.p, M, K, Np, 1, 1, 1, 1, nullptr, nullptr);
    copy_d2h(c, hCp.p, dCp.p, size_t(M) * Np * 2);
    submit_wait(c);
    g.run(dA.p, dW.p, dC.p, M, K, N0, 0, H);
    copy_d2h(c, hC.p, dC.p, size_t(M) * N0 * 2);
    submit_wait(c);
    std::vector<uint16_t> out_native(size_t(M) * N0), out_expanded(size_t(M) * Np);
    std::memcpy(out_native.data(), hC.p, out_native.size() * 2);
    std::memcpy(out_expanded.data(), hCp.p, out_expanded.size() * 2);

    double mx = 0;
    int bad = 0, words = 0;
    for (int r = 0; r < M; ++r)
        for (int t = 0; t < 3; ++t)
            for (int h = 0; h < 16; ++h)
                for (int d = 0; d < 72; ++d) {
                    const uint16_t a =
                        out_native[size_t(r) * N0 + size_t((t * 16 + h) * 72 + d)];
                    const uint16_t b =
                        out_expanded[size_t(r) * Np + size_t((t * 16 + h) * 128 + d)];
                    if (a != b) ++words;
                    const double e = std::fabs(bf16_to_f32(a) - bf16_to_f32(b));
                    const double tol = 0.05 + 0.03 * std::fabs(bf16_to_f32(b));
                    if (e > tol) ++bad;
                    if (e > mx) mx = e;
                }
    std::printf("qkv_legacy native-N3456-cinfba vs old-expanded-layout-N6144-plain "
                "real dims: worddiff=%d maxabs=%.4g bad=%d (informational)\n", words, mx, bad);
}

int main() {
    const Shape shapes[] = {
        {64, 1536, 1152, 54, "vision_patch"},
        {64, 1152, 3456, 56, "vision_qkv"},
        {64, 1152, 1152, 56, "vision_proj"},
        {64, 1152, 4304, 55, "vision_fc1"},
        {64, 4304, 1152, 56, "vision_fc2"},
        {64, 4608, 4608, 55, "merger_fc1"},
        {64, 4608, 5120, 55, "merger_fc2"},
        {64, 5120, 10240, 56, "text_qkv"},
        {64, 5120, 51200, 56, "text_gateup"},
        {64, 8192, 5120, 56, "text_o"},
        {64, 25600, 5120, 57, "text_down"},
    };
    Rng rng(123);
    bool ok = true;
    for (const auto &s : shapes) {
        bool printed = false;
        run_shape(s, false, false, rng, printed, ok);
        run_shape(s, true, false, rng, printed, ok);
        run_shape(s, false, true, rng, printed, ok);
        run_shape(s, true, true, rng, printed, ok);
    }
    run_qkv_legacy(rng, 56);
    std::printf("%s\n", ok ? "QWEN CINFBA GEMM TEST PASS" : "QWEN CINFBA GEMM TEST FAIL");
    return ok ? 0 : 1;
}
