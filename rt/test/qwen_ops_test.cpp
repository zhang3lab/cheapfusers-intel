// qwen_ops_test.cpp -- Qwen3-VL per-token kernels against CPU references.
//
//   ./build/qwen_ops_test
//
// Covers RMSNorm (HF rounding), LayerNorm, GELU tanh/exact, SwiGLU, vision
// 2D RoPE (with the D72->D128 Q scale), text QK-RMSNorm + mRoPE, the
// head/token transposes, head packing/slicing and the vision O unpack.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/l0.h"
#include "../src/rt.h"

static uint16_t rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return uint16_t(u >> 16);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
static float fb(uint16_t h) { return bits_f32(uint32_t(h) << 16); }

static bool close_enough(float a, float b, float atol = 2e-3f, float rtol = 2e-3f) {
    if (std::isnan(a) || std::isnan(b)) return false;
    return std::fabs(a - b) <= atol + rtol * std::fabs(b);
}

struct Checker {
    int failures = 0;
    void report(const char *name, size_t bad, size_t total, double maxabs) {
        std::printf("%-28s bad=%zu/%zu maxabs=%.4g %s\n", name, bad, total, maxabs,
                    bad ? "FAIL" : "PASS");
        if (bad) ++failures;
    }
};

int main() {
    Ze z;
    z.init(1);
    Card &c = z.cards[0];
    Module mod;
    mod.load(z, c.dev, "build/kernels/qwen_dg2.bin");
    Kernel krms{mod.kernel("qwen_rms_norm_bf16")};
    Kernel kln{mod.kernel("qwen_layer_norm_bf16")};
    Kernel kgelu{mod.kernel("qwen_gelu_tanh_bf16")};
    Kernel kgelex{mod.kernel("qwen_gelu_exact_bf16")};
    Kernel ksilu{mod.kernel("qwen_silu_mul_bf16")};
    Kernel kvrope{mod.kernel("qwen_vision_rope_bf16")};
    Kernel kvrope72{mod.kernel("qwen_vision_rope72_bf16")};
    Kernel kqkrope{mod.kernel("qwen_text_qk_norm_rope_bf16")};
    Kernel ktrans{mod.kernel("qwen_transpose_heads_bf16")};
    Kernel kpack{mod.kernel("qwen_pack_heads_bf16")};
    Kernel kslice{mod.kernel("qwen_slice_head_rows_bf16")};
    Kernel kvunpack{mod.kernel("qwen_vision_unpack_o_bf16")};
    Kernel kbias{mod.kernel("qwen_add_bias_bf16")};

    Rng rng(123);
    Checker chk;

    // ---- RMSNorm (HF rounding) ----
    {
        const int rows = 7, d = 5120;
        std::vector<uint16_t> x(size_t(rows) * d), w(d), want(size_t(rows) * d),
            got(size_t(rows) * d);
        for (auto &v : x) v = rn(2.0f * (rng.uni() - 0.5f));
        for (auto &v : w) v = rn(0.5f + rng.uni());
        Buf dx, dw, dout;
        dx.dev_alloc(z, c.dev, x.size() * 2, "rms_x");
        dw.dev_alloc(z, c.dev, w.size() * 2, "rms_w");
        dout.dev_alloc(z, c.dev, want.size() * 2, "rms_o");
        copy_h2d(c, dx.p, x.data(), x.size() * 2);
        copy_h2d(c, dw.p, w.data(), w.size() * 2);
        submit_wait(c);
        krms.group_size(256);
        krms.arg_ptr(0, dx.p);
        krms.arg_ptr(1, dw.p);
        krms.arg_ptr(2, dout.p);
        krms.arg_u32(3, rows);
        krms.arg_u32(4, d);
        krms.arg_f32(5, 1e-6f);
        launch(c, krms, rows);
        submit_wait(c);
        copy_d2h(c, got.data(), dout.p, got.size() * 2);
        submit_wait(c);
        for (int r = 0; r < rows; ++r) {
            double ss = 0;
            for (int j = 0; j < d; ++j) {
                const float v = fb(x[size_t(r) * d + j]);
                ss += v * v;
            }
            const float inv = float(1.0 / std::sqrt(ss / d + 1e-6));
            for (int j = 0; j < d; ++j) {
                const auto nb = rn(fb(x[size_t(r) * d + j]) * inv);
                want[size_t(r) * d + j] = rn(fb(nb) * fb(w[j]));
            }
        }
        size_t bad = 0; double mx = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            mx = std::max(mx, std::fabs(double(fb(got[i]) - fb(want[i]))));
            if (!close_enough(fb(got[i]), fb(want[i]))) ++bad;
        }
        chk.report("rms_norm", bad, got.size(), mx);
    }

    // ---- LayerNorm ----
    {
        const int rows = 5, d = 1152;
        std::vector<uint16_t> x(size_t(rows) * d), w(d), b(d), want(size_t(rows) * d),
            got(size_t(rows) * d);
        for (auto &v : x) v = rn(2.0f * (rng.uni() - 0.5f));
        for (auto &v : w) v = rn(0.5f + rng.uni());
        for (auto &v : b) v = rn(0.5f * (rng.uni() - 0.5f));
        Buf dx, dw, db, dout;
        dx.dev_alloc(z, c.dev, x.size() * 2, "ln_x");
        dw.dev_alloc(z, c.dev, w.size() * 2, "ln_w");
        db.dev_alloc(z, c.dev, b.size() * 2, "ln_b");
        dout.dev_alloc(z, c.dev, want.size() * 2, "ln_o");
        copy_h2d(c, dx.p, x.data(), x.size() * 2);
        copy_h2d(c, dw.p, w.data(), w.size() * 2);
        copy_h2d(c, db.p, b.data(), b.size() * 2);
        submit_wait(c);
        kln.group_size(256);
        kln.arg_ptr(0, dx.p);
        kln.arg_ptr(1, dw.p);
        kln.arg_ptr(2, db.p);
        kln.arg_ptr(3, dout.p);
        kln.arg_u32(4, rows);
        kln.arg_u32(5, d);
        kln.arg_f32(6, 1e-6f);
        launch(c, kln, rows);
        submit_wait(c);
        copy_d2h(c, got.data(), dout.p, got.size() * 2);
        submit_wait(c);
        for (int r = 0; r < rows; ++r) {
            double s = 0;
            for (int j = 0; j < d; ++j) s += fb(x[size_t(r) * d + j]);
            const float mean = float(s / d);
            double ss = 0;
            for (int j = 0; j < d; ++j) {
                const float v = fb(x[size_t(r) * d + j]) - mean;
                ss += v * v;
            }
            const float rstd = float(1.0 / std::sqrt(ss / d + 1e-6));
            for (int j = 0; j < d; ++j) {
                const float v = (fb(x[size_t(r) * d + j]) - mean) * rstd;
                want[size_t(r) * d + j] = rn(v * fb(w[j]) + fb(b[j]));
            }
        }
        size_t bad = 0; double mx = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            mx = std::max(mx, std::fabs(double(fb(got[i]) - fb(want[i]))));
            if (!close_enough(fb(got[i]), fb(want[i]))) ++bad;
        }
        chk.report("layer_norm", bad, got.size(), mx);
    }

    // ---- GELU tanh/exact and SwiGLU ----
    {
        const size_t n = 100003;
        std::vector<uint16_t> x(n), gt(n), ge(n), got_t(n), got_e(n);
        for (auto &v : x) v = rn(4.0f * (rng.uni() - 0.5f));
        Buf dx, dt, de;
        dx.dev_alloc(z, c.dev, n * 2, "gelu_x");
        dt.dev_alloc(z, c.dev, n * 2, "gelu_t");
        de.dev_alloc(z, c.dev, n * 2, "gelu_e");
        copy_h2d(c, dx.p, x.data(), n * 2);
        submit_wait(c);
        kgelu.arg_ptr(0, dx.p); kgelu.arg_ptr(1, dt.p); kgelu.arg_u64(2, n);
        launch(c, kgelu, uint32_t((n + 255) / 256) * 256);
        submit_wait(c);
        kgelex.arg_ptr(0, dx.p); kgelex.arg_ptr(1, de.p); kgelex.arg_u64(2, n);
        launch(c, kgelex, uint32_t((n + 255) / 256) * 256);
        submit_wait(c);
        copy_d2h(c, got_t.data(), dt.p, n * 2);
        copy_d2h(c, got_e.data(), de.p, n * 2);
        submit_wait(c);
        for (size_t i = 0; i < n; ++i) {
            const float v = fb(x[i]);
            const float t = 0.7978845608028654f * (v + 0.044715f * v * v * v);
            gt[i] = rn(0.5f * v * (1.0f + std::tanh(t)));
            ge[i] = rn(0.5f * v * (1.0f + std::erf(v * 0.7071067811865475f)));
        }
        size_t bad = 0; double mx = 0;
        for (size_t i = 0; i < n; ++i) {
            mx = std::max(mx, std::fabs(double(fb(got_t[i]) - fb(gt[i]))));
            if (!close_enough(fb(got_t[i]), fb(gt[i]))) ++bad;
        }
        chk.report("gelu_tanh", bad, n, mx);
        bad = 0; mx = 0;
        for (size_t i = 0; i < n; ++i) {
            mx = std::max(mx, std::fabs(double(fb(got_e[i]) - fb(ge[i]))));
            if (!close_enough(fb(got_e[i]), fb(ge[i]))) ++bad;
        }
        chk.report("gelu_exact", bad, n, mx);

        const int rows = 3, F = 257;
        std::vector<uint16_t> src(size_t(rows) * 2 * F), got_s(size_t(rows) * F);
        for (auto &v : src) v = rn(2.0f * (rng.uni() - 0.5f));
        Buf ds, dso;
        ds.dev_alloc(z, c.dev, src.size() * 2, "silu_s");
        dso.dev_alloc(z, c.dev, got_s.size() * 2, "silu_o");
        copy_h2d(c, ds.p, src.data(), src.size() * 2);
        submit_wait(c);
        ksilu.arg_ptr(0, ds.p); ksilu.arg_ptr(1, dso.p);
        ksilu.arg_u32(2, rows); ksilu.arg_u32(3, F);
        launch(c, ksilu, F, rows);
        submit_wait(c);
        copy_d2h(c, got_s.data(), dso.p, got_s.size() * 2);
        submit_wait(c);
        bad = 0; mx = 0;
        for (int r = 0; r < rows; ++r)
            for (int j = 0; j < F; ++j) {
                const float g = fb(src[size_t(r) * 2 * F + j]);
                const float u = fb(src[size_t(r) * 2 * F + F + j]);
                const auto ga = rn(g / (1.0f + std::exp(-g)));
                const auto want = rn(fb(ga) * u);
                const auto got = got_s[size_t(r) * F + j];
                mx = std::max(mx, std::fabs(double(fb(got) - fb(want))));
                if (!close_enough(fb(got), fb(want))) ++bad;
            }
        chk.report("silu_mul", bad, got_s.size(), mx);
    }

    // ---- Vision rope ----
    {
        const int N = 17;
        std::vector<uint16_t> qkv(size_t(N) * 6144), qk(size_t(N) * 4096), want(size_t(N) * 4096);
        std::vector<float> cosv(size_t(N) * 72), sinv(size_t(N) * 72);
        for (auto &v : qkv) v = rn(2.0f * (rng.uni() - 0.5f));
        for (auto &v : cosv) v = 2.0f * rng.uni() - 1.0f;
        for (auto &v : sinv) v = 2.0f * rng.uni() - 1.0f;
        Buf dq, dqk, dc, ds;
        dq.dev_alloc(z, c.dev, qkv.size() * 2, "vr_qkv");
        dqk.dev_alloc(z, c.dev, qk.size() * 2, "vr_qk");
        dc.dev_alloc(z, c.dev, cosv.size() * 4, "vr_cos");
        ds.dev_alloc(z, c.dev, sinv.size() * 4, "vr_sin");
        copy_h2d(c, dq.p, qkv.data(), qkv.size() * 2);
        copy_h2d(c, dc.p, cosv.data(), cosv.size() * 4);
        copy_h2d(c, ds.p, sinv.data(), sinv.size() * 4);
        submit_wait(c);
        kvrope.arg_ptr(0, dq.p); kvrope.arg_ptr(1, dqk.p);
        kvrope.arg_ptr(2, dc.p); kvrope.arg_ptr(3, ds.p);
        kvrope.arg_u32(4, N);
        launch(c, kvrope, uint32_t(size_t(N) * 32 * 128 / 256 + 1) * 256);
        submit_wait(c);
        copy_d2h(c, qk.data(), dqk.p, qk.size() * 2);
        submit_wait(c);
        std::fill(want.begin(), want.end(), 0);
        for (int r = 0; r < N; ++r)
            for (int head = 0; head < 32; ++head) {
                const bool isk = head >= 16;
                const int h = head & 15;
                const size_t src = size_t(r) * 6144 + (isk ? 2048 : 0) + h * 128;
                const size_t dst = size_t(r) * 4096 + (isk ? 2048 : 0) + h * 128;
                for (int j = 0; j < 72; ++j) {
                    const float xj = fb(qkv[src + j]);
                    const float xp = fb(qkv[src + (j < 36 ? j + 36 : j - 36)]);
                    const float c = cosv[size_t(r) * 72 + j], s = sinv[size_t(r) * 72 + j];
                    float v = (j < 36) ? (xj * c - xp * s) : (xj * c + xp * s);
                    if (!isk) v *= 4.0f / 3.0f;
                    want[dst + j] = rn(v);
                }
            }
        size_t bad = 0; double mx = 0;
        for (size_t i = 0; i < qk.size(); ++i) {
            mx = std::max(mx, std::fabs(double(fb(qk[i]) - fb(want[i]))));
            if (!close_enough(fb(qk[i]), fb(want[i]))) ++bad;
        }
        chk.report("vision_rope", bad, qk.size(), mx);
    }

    // ---- Vision rope from the native D72 qkv layout ----
    {
        const int N = 13;
        std::vector<uint16_t> qkv(size_t(N) * 3456), qk(size_t(N) * 4096),
            v128(size_t(N) * 2048), want_qk(size_t(N) * 4096, 0),
            want_v(size_t(N) * 2048, 0);
        std::vector<float> cosv(size_t(N) * 72), sinv(size_t(N) * 72);
        for (auto &v : qkv) v = rn(2.0f * (rng.uni() - 0.5f));
        for (auto &v : cosv) v = 2.0f * rng.uni() - 1.0f;
        for (auto &v : sinv) v = 2.0f * rng.uni() - 1.0f;
        Buf dq, dqk, dv, dc, ds;
        dq.dev_alloc(z, c.dev, qkv.size() * 2, "vr72_qkv");
        dqk.dev_alloc(z, c.dev, qk.size() * 2, "vr72_qk");
        dv.dev_alloc(z, c.dev, v128.size() * 2, "vr72_v");
        dc.dev_alloc(z, c.dev, cosv.size() * 4, "vr72_cos");
        ds.dev_alloc(z, c.dev, sinv.size() * 4, "vr72_sin");
        copy_h2d(c, dq.p, qkv.data(), qkv.size() * 2);
        copy_h2d(c, dc.p, cosv.data(), cosv.size() * 4);
        copy_h2d(c, ds.p, sinv.data(), sinv.size() * 4);
        submit_wait(c);
        kvrope72.arg_ptr(0, dq.p); kvrope72.arg_ptr(1, dqk.p);
        kvrope72.arg_ptr(2, dv.p); kvrope72.arg_ptr(3, dc.p);
        kvrope72.arg_ptr(4, ds.p); kvrope72.arg_u32(5, N);
        launch(c, kvrope72, uint32_t(size_t(N) * 48 * 128 / 256 + 1) * 256);
        submit_wait(c);
        copy_d2h(c, qk.data(), dqk.p, qk.size() * 2);
        copy_d2h(c, v128.data(), dv.p, v128.size() * 2);
        submit_wait(c);
        for (int r = 0; r < N; ++r) {
            for (int head = 0; head < 32; ++head) {
                const bool isk = head >= 16;
                const int h = head & 15;
                const size_t src = size_t(r) * 3456 + (isk ? 1152 : 0) + h * 72;
                const size_t dst = size_t(r) * 4096 + (isk ? 2048 : 0) + h * 128;
                for (int j = 0; j < 72; ++j) {
                    const float xj = fb(qkv[src + j]);
                    const float xp = fb(qkv[src + (j < 36 ? j + 36 : j - 36)]);
                    const float cc = cosv[size_t(r) * 72 + j], ss = sinv[size_t(r) * 72 + j];
                    float v = (j < 36) ? (xj * cc - xp * ss) : (xj * cc + xp * ss);
                    if (!isk) v *= 4.0f / 3.0f;
                    want_qk[dst + j] = rn(v);
                }
            }
            for (int h = 0; h < 16; ++h) {
                const size_t src = size_t(r) * 3456 + 2304 + h * 72;
                const size_t dst = size_t(r) * 2048 + h * 128;
                for (int j = 0; j < 72; ++j) want_v[dst + j] = qkv[src + j];
            }
        }
        size_t bad = 0;
        double mx = 0;
        for (size_t i = 0; i < qk.size(); ++i) {
            mx = std::max(mx, std::fabs(double(fb(qk[i]) - fb(want_qk[i]))));
            if (!close_enough(fb(qk[i]), fb(want_qk[i]))) ++bad;
        }
        for (size_t i = 0; i < v128.size(); ++i) {
            mx = std::max(mx, std::fabs(double(fb(v128[i]) - fb(want_v[i]))));
            if (!close_enough(fb(v128[i]), fb(want_v[i]))) ++bad;
        }
        chk.report("vision_rope72", bad, qk.size() + v128.size(), mx);
    }

    // ---- Text QK norm + mRoPE ----
    {
        const int rows = 11;
        std::vector<uint16_t> qkv(size_t(rows) * 10240), wq(128), wk(128), want;
        std::vector<float> cosv(size_t(rows) * 128), sinv(size_t(rows) * 128);
        for (auto &v : qkv) v = rn(2.0f * (rng.uni() - 0.5f));
        for (auto &v : wq) v = rn(0.5f + rng.uni());
        for (auto &v : wk) v = rn(0.5f + rng.uni());
        for (auto &v : cosv) v = 2.0f * rng.uni() - 1.0f;
        for (auto &v : sinv) v = 2.0f * rng.uni() - 1.0f;
        want = qkv;
        Buf dq, dwq, dwk, dc, ds;
        dq.dev_alloc(z, c.dev, qkv.size() * 2, "tq_qkv");
        dwq.dev_alloc(z, c.dev, wq.size() * 2, "tq_wq");
        dwk.dev_alloc(z, c.dev, wk.size() * 2, "tq_wk");
        dc.dev_alloc(z, c.dev, cosv.size() * 4, "tq_cos");
        ds.dev_alloc(z, c.dev, sinv.size() * 4, "tq_sin");
        copy_h2d(c, dq.p, qkv.data(), qkv.size() * 2);
        copy_h2d(c, dwq.p, wq.data(), wq.size() * 2);
        copy_h2d(c, dwk.p, wk.data(), wk.size() * 2);
        copy_h2d(c, dc.p, cosv.data(), cosv.size() * 4);
        copy_h2d(c, ds.p, sinv.data(), sinv.size() * 4);
        submit_wait(c);
        kqkrope.group_size(32);
        kqkrope.arg_ptr(0, dq.p);
        kqkrope.arg_ptr(1, dwq.p);
        kqkrope.arg_ptr(2, dwk.p);
        kqkrope.arg_ptr(3, dc.p);
        kqkrope.arg_ptr(4, ds.p);
        kqkrope.arg_u32(5, rows);
        kqkrope.arg_f32(6, 1e-6f);
        launch(c, kqkrope, rows, 72);
        submit_wait(c);
        copy_d2h(c, qkv.data(), dq.p, qkv.size() * 2);
        submit_wait(c);
        for (int r = 0; r < rows; ++r) {
            for (int head = 0; head < 72; ++head) {
                const bool isk = head >= 64;
                const int h = isk ? head - 64 : head;
                const size_t base = size_t(r) * 10240 + (isk ? 8192 : 0) + h * 128;
                const uint16_t *w = (isk ? wk : wq).data();
                double ss = 0;
                for (int j = 0; j < 128; ++j) ss += std::pow(fb(want[base + j]), 2);
                const float inv = float(1.0 / std::sqrt(ss / 128 + 1e-6));
                std::vector<float> nrm(128);
                for (int j = 0; j < 128; ++j) {
                    const auto nb = rn(fb(want[base + j]) * inv);
                    nrm[j] = fb(rn(fb(nb) * fb(w[j])));
                }
                for (int j = 0; j < 128; ++j) {
                    const int p = j < 64 ? j + 64 : j - 64;
                    const float c = cosv[size_t(r) * 128 + j], sn = sinv[size_t(r) * 128 + j];
                    const float a = fb(rn(nrm[j] * c));
                    const float b = fb(rn(nrm[p] * sn));
                    const float v = (j < 64) ? (a - b) : (a + b);
                    want[base + j] = rn(v);
                }
            }
        }
        size_t bad = 0; double mx = 0;
        for (size_t i = 0; i < qkv.size(); ++i) {
            mx = std::max(mx, std::fabs(double(fb(qkv[i]) - fb(want[i]))));
            // A single BF16 rounding boundary can flip a partner value in the
            // rotary pair; allow 1% here (the model-level test is the real check).
            if (!close_enough(fb(qkv[i]), fb(want[i]), 1e-2f, 1e-2f)) {
                if (bad < 4)
                    std::printf("  tq mismatch i=%zu got=%.7g want=%.7g\n", i,
                                double(fb(qkv[i])), double(fb(want[i])));
                ++bad;
            }
        }
        chk.report("text_qk_norm_rope", bad, qkv.size(), mx);
    }

    // ---- transposes / pack / slice / vision unpack ----
    {
        const int H = 4, M = 7, N = 3;
        std::vector<uint16_t> src(size_t(H) * M * 128), got(size_t(M) * H * 128);
        for (auto &v : src) v = rn(2.0f * (rng.uni() - 0.5f));
        Buf ds, dg;
        ds.dev_alloc(z, c.dev, src.size() * 2, "tr_s");
        dg.dev_alloc(z, c.dev, got.size() * 2, "tr_o");
        copy_h2d(c, ds.p, src.data(), src.size() * 2);
        submit_wait(c);
        ktrans.arg_ptr(0, ds.p); ktrans.arg_ptr(1, dg.p);
        ktrans.arg_u32(2, H); ktrans.arg_u32(3, M);
        launch(c, ktrans, uint32_t(size_t(H) * M * 16 / 256 + 1) * 256);
        submit_wait(c);
        copy_d2h(c, got.data(), dg.p, got.size() * 2);
        submit_wait(c);
        size_t bad = 0; double mx = 0;
        for (int m = 0; m < M; ++m)
            for (int h = 0; h < H; ++h)
                for (int d = 0; d < 128; ++d) {
                    const auto want = src[(size_t(h) * M + m) * 128 + d];
                    const auto g = got[(size_t(m) * H + h) * 128 + d];
                    mx = std::max(mx, std::fabs(double(fb(g) - fb(want))));
                    if (g != want) ++bad;
                }
        chk.report("transpose_heads", bad, got.size(), mx);

        // pack_heads: token-major [rows][stride] -> head-major
        const int rows = 6, stride = 1024, base_col = 128, h0 = 2, n_heads = 3;
        std::vector<uint16_t> tok(size_t(rows) * stride), packed(size_t(n_heads) * rows * 128);
        for (auto &v : tok) v = rn(2.0f * (rng.uni() - 0.5f));
        Buf dt, dp;
        dt.dev_alloc(z, c.dev, tok.size() * 2, "pk_t");
        dp.dev_alloc(z, c.dev, packed.size() * 2, "pk_o");
        copy_h2d(c, dt.p, tok.data(), tok.size() * 2);
        submit_wait(c);
        kpack.arg_ptr(0, dt.p); kpack.arg_u32(1, stride); kpack.arg_u32(2, base_col);
        kpack.arg_u32(3, h0); kpack.arg_u32(4, n_heads); kpack.arg_u32(5, rows);
        kpack.arg_ptr(6, dp.p);
        launch(c, kpack, uint32_t(size_t(n_heads) * rows * 16 / 256 + 1) * 256);
        submit_wait(c);
        copy_d2h(c, packed.data(), dp.p, packed.size() * 2);
        submit_wait(c);
        bad = 0; mx = 0;
        for (int h = 0; h < n_heads; ++h)
            for (int r = 0; r < rows; ++r)
                for (int d = 0; d < 128; ++d) {
                    const auto want = tok[size_t(r) * stride + base_col + (h0 + h) * 128 + d];
                    const auto g = packed[(size_t(h) * rows + r) * 128 + d];
                    mx = std::max(mx, std::fabs(double(fb(g) - fb(want))));
                    if (g != want) ++bad;
                }
        chk.report("pack_heads", bad, packed.size(), mx);

        // slice_head_rows
        const int rows_src = 5, row0 = 1, rows_out = 3, hh = 2, h0s = 1;
        std::vector<uint16_t> hsrc(size_t(N) * rows_src * 128),
            sliced(size_t(hh) * rows_out * 128);
        for (auto &v : hsrc) v = rn(2.0f * (rng.uni() - 0.5f));
        Buf dhs, dsl;
        dhs.dev_alloc(z, c.dev, hsrc.size() * 2, "sl_s");
        dsl.dev_alloc(z, c.dev, sliced.size() * 2, "sl_o");
        copy_h2d(c, dhs.p, hsrc.data(), hsrc.size() * 2);
        submit_wait(c);
        kslice.arg_ptr(0, dhs.p); kslice.arg_u32(1, rows_src);
        kslice.arg_u32(2, h0s); kslice.arg_u32(3, hh);
        kslice.arg_u32(4, row0); kslice.arg_u32(5, rows_out);
        kslice.arg_ptr(6, dsl.p);
        launch(c, kslice, uint32_t(size_t(hh) * rows_out * 16 / 256 + 1) * 256);
        submit_wait(c);
        copy_d2h(c, sliced.data(), dsl.p, sliced.size() * 2);
        submit_wait(c);
        bad = 0; mx = 0;
        for (int h = 0; h < hh; ++h)
            for (int r = 0; r < rows_out; ++r)
                for (int d = 0; d < 128; ++d) {
                    const auto want = hsrc[(size_t(h0s + h) * rows_src + row0 + r) * 128 + d];
                    const auto g = sliced[(size_t(h) * rows_out + r) * 128 + d];
                    mx = std::max(mx, std::fabs(double(fb(g) - fb(want))));
                    if (g != want) ++bad;
                }
        chk.report("slice_head_rows", bad, sliced.size(), mx);

        // vision unpack
        const int pad_rows = 8, heads = 3, rows_v = 5;
        const int head_stride = 8;
        std::vector<uint16_t> planes(size_t(heads) * pad_rows * 128),
            vout(size_t(rows_v) * heads * 72);
        for (auto &v : planes) v = rn(2.0f * (rng.uni() - 0.5f));
        Buf dpl, dvo;
        dpl.dev_alloc(z, c.dev, planes.size() * 2, "vu_p");
        dvo.dev_alloc(z, c.dev, vout.size() * 2, "vu_o");
        copy_h2d(c, dpl.p, planes.data(), planes.size() * 2);
        submit_wait(c);
        kvunpack.arg_ptr(0, dpl.p); kvunpack.arg_ptr(1, dvo.p);
        kvunpack.arg_u32(2, head_stride); kvunpack.arg_u32(3, heads);
        kvunpack.arg_u32(4, rows_v);
        launch(c, kvunpack, uint32_t(size_t(rows_v) * heads * 9 / 256 + 1) * 256);
        submit_wait(c);
        copy_d2h(c, vout.data(), dvo.p, vout.size() * 2);
        submit_wait(c);
        bad = 0; mx = 0;
        for (int r = 0; r < rows_v; ++r)
            for (int h = 0; h < heads; ++h)
                for (int d = 0; d < 72; ++d) {
                    const auto want = planes[(size_t(h) * pad_rows + r) * 128 + d];
                    const auto g = vout[(size_t(r) * heads + h) * 72 + d];
                    mx = std::max(mx, std::fabs(double(fb(g) - fb(want))));
                    if (g != want) ++bad;
                }
        chk.report("vision_unpack_o", bad, vout.size(), mx);
    }

    // ---- bias add (cinfba GEMM epilogue) ----
    {
        const int rows = 7, n = 1152;
        std::vector<uint16_t> x(size_t(rows) * n), b(n), want(size_t(rows) * n),
            got(size_t(rows) * n);
        for (auto &v : x) v = rn(2.0f * (rng.uni() - 0.5f));
        for (auto &v : b) v = rn(0.5f * (rng.uni() - 0.5f));
        for (int r = 0; r < rows; ++r)
            for (int j = 0; j < n; ++j)
                want[size_t(r) * n + j] = rn(fb(x[size_t(r) * n + j]) + fb(b[j]));
        Buf dx, db;
        dx.dev_alloc(z, c.dev, x.size() * 2, "bias_x");
        db.dev_alloc(z, c.dev, b.size() * 2, "bias_b");
        copy_h2d(c, dx.p, x.data(), x.size() * 2);
        copy_h2d(c, db.p, b.data(), b.size() * 2);
        submit_wait(c);
        kbias.group_size(256, 1, 1);
        kbias.arg_ptr(0, dx.p);
        kbias.arg_ptr(1, db.p);
        kbias.arg_u32(2, uint32_t(rows));
        kbias.arg_u32(3, uint32_t(n));
        launch(c, kbias, uint32_t((n + 255) / 256), uint32_t(rows));
        submit_wait(c);
        copy_d2h(c, got.data(), dx.p, got.size() * 2);
        submit_wait(c);
        int bad = 0;
        double mx = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            mx = std::max(mx, std::fabs(double(fb(got[i]) - fb(want[i]))));
            if (got[i] != want[i]) ++bad;
        }
        chk.report("add_bias", bad, got.size(), mx);
    }

    std::printf("%s\n", chk.failures ? "QWEN OPS TEST FAIL" : "QWEN OPS TEST PASS");
    mod.destroy();
    return chk.failures ? 1 : 0;
}
