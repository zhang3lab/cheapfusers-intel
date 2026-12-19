// h3_ops_test.cpp -- the two MiniMax-H3 block kernels against a CPU reference.
//
//   rms_ada   : out = rmsnorm(x, eps) * a + b        (per row)
//   res_gate  : out = res + gate * delta
//
// The GPU kernels keep the bf16 rounding/truncation of the rest of the runtime
// (f32 math, then `as_uint >> 16` on store), so the reference does the same and
// both must match bit for bit.
#include <cmath>
#include <cstring>
#include <vector>

#include "l0.h"

static uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t(u >> 16);
}
static float from_bf16(uint16_t h) { return bits_f32(uint32_t(h) << 16); }

int main() {
    const int M = 37, d = 64;   // small, d % 8 == 0
    Ze z;
    z.init(1);
    Card &c = z.cards[0];
    Buf x, a, b, gate, out, out2, dst;
    x.host_alloc(z, size_t(M) * d * 2, "x");
    out.host_alloc(z, size_t(M) * d * 2, "out");
    out2.host_alloc(z, size_t(M) * d * 2, "out2");
    Buf xd, ad, bd, gd, od;
    xd.dev_alloc(z, c.dev, size_t(M) * d * 2, "xd");
    od.dev_alloc(z, c.dev, size_t(M) * d * 2, "od");
    ad.dev_alloc(z, c.dev, size_t(d) * 4, "ad");
    bd.dev_alloc(z, c.dev, size_t(d) * 4, "bd");
    gd.dev_alloc(z, c.dev, size_t(d) * 4, "gd");
    // keep the small buffers alive for the copy_h2d calls below
    (void)a; (void)b; (void)gate; (void)out2; (void)dst;

    std::vector<uint16_t> hx(size_t(M) * d), hres(size_t(M) * d);
    std::vector<float> ha(d), hb(d), hg(d);
    Rng rng(7);
    for (auto &v : hx) v = to_bf16(2.0f * (rng.uni() - 0.5f));
    for (auto &v : hres) v = to_bf16(2.0f * (rng.uni() - 0.5f));
    for (int j = 0; j < d; ++j) {
        ha[j] = 0.5f + rng.uni();
        hb[j] = 0.2f * (rng.uni() - 0.5f);
        hg[j] = 0.5f + rng.uni();
    }

    Module mod;
    mod.load(z, c.dev, "build/kernels/pack_dg2.bin");
    Kernel krms = Kernel{mod.kernel("rms_ada")};
    Kernel kres = Kernel{mod.kernel("res_gate")};

    copy_h2d(c, xd.p, hx.data(), hx.size() * 2);
    copy_h2d(c, ad.p, ha.data(), d * 4);
    copy_h2d(c, bd.p, hb.data(), d * 4);
    copy_h2d(c, gd.p, hg.data(), d * 4);
    submit_wait(c);

    const float eps = 1e-6f;
    krms.group_size(256);
    krms.arg_ptr(0, xd.p);
    krms.arg_ptr(1, ad.p);
    krms.arg_ptr(2, bd.p);
    krms.arg_ptr(3, od.p);
    krms.arg_i32(4, d);
    krms.arg_f32(5, eps);
    launch(c, krms, uint32_t(M));
    submit_wait(c);
    copy_d2h(c, out.p, od.p, size_t(M) * d * 2);
    submit_wait(c);

    // reference
    std::vector<uint16_t> ref(size_t(M) * d);
    for (int r = 0; r < M; ++r) {
        double acc = 0;
        for (int j = 0; j < d; ++j) {
            double v = from_bf16(hx[size_t(r) * d + j]);
            acc += v * v;
        }
        const float inv = 1.0f / std::sqrt(float(acc / d) + eps);
        for (int j = 0; j < d; ++j) {
            float v = from_bf16(hx[size_t(r) * d + j]) * inv * ha[j] + hb[j];
            ref[size_t(r) * d + j] = to_bf16(v);
        }
    }
    size_t bad = 0;
    for (size_t i = 0; i < ref.size(); ++i)
        if (ref[i] != out.as<uint16_t>()[i]) ++bad;
    logf("rms_ada : %zu/%zu differ  %s", bad, ref.size(), bad ? "FAIL" : "PASS");
    for (int j = 0; j < 6; ++j)
        logf("  row0 j=%d gpu %8.5f  ref %8.5f  (x %8.5f a %6.3f b %6.3f)", j,
                from_bf16(out.as<uint16_t>()[j]), from_bf16(ref[j]),
                from_bf16(hx[j]), ha[j], hb[j]);

    // ---- res_gate: out = res + gate * delta (delta == x here, res == hres)
    Buf resd;
    resd.dev_alloc(z, c.dev, size_t(M) * d * 2, "resd");
    copy_h2d(c, resd.p, hres.data(), hres.size() * 2);
    submit_wait(c);
    kres.group_size(256);
    kres.arg_ptr(0, resd.p);
    kres.arg_ptr(1, xd.p);
    kres.arg_ptr(2, gd.p);
    kres.arg_ptr(3, od.p);
    kres.arg_i32(4, d);
    launch(c, kres, uint32_t((size_t(M) * d / 8 + 255) / 256));
    submit_wait(c);
    copy_d2h(c, out.p, od.p, size_t(M) * d * 2);
    submit_wait(c);

    bad = 0;
    for (int r = 0; r < M; ++r)
        for (int j = 0; j < d; ++j) {
            float v = from_bf16(hres[size_t(r) * d + j]) +
                      hg[j] * from_bf16(hx[size_t(r) * d + j]);
            if (to_bf16(v) != out.as<uint16_t>()[size_t(r) * d + j]) ++bad;
        }
    logf("res_gate: %zu/%zu differ  %s", bad, size_t(M) * d, bad ? "FAIL" : "PASS");

    // ---- qk_norm_rope: QK-RMSNorm per (token, head) + 3-axis RoPE on the first
    //      2*3*F dims, on the raw [token][3*di] QKV buffer.
    {
        const int dh = 128, H = 2, di = H * dh, qkv_n = 3 * di, F = 16, rope = 2 * 3 * F;
        std::vector<uint16_t> hq(size_t(M) * qkv_n);
        for (auto &v : hq) v = to_bf16(2.0f * (rng.uni() - 0.5f));
        std::vector<float> hw(size_t(2) * dh), hcs(size_t(M) * rope), hsn(size_t(M) * rope);
        for (auto &v : hw) v = 0.9f + 0.2f * rng.uni();
        std::vector<float> inv(F);
        for (int i = 0; i < F; ++i) inv[i] = std::pow(10000.0f, -float(2 * i) / float(2 * F));
        for (int r = 0; r < M; ++r) {
            const float pos[3] = {float(r / 8), float((r % 8) / 4), float(r % 4)};
            for (int j = 0; j < rope; ++j) {
                const int jj = j % (3 * F);
                const float ang = pos[jj / F] * inv[jj % F];
                hcs[size_t(r) * rope + j] = std::cos(ang);
                hsn[size_t(r) * rope + j] = std::sin(ang);
            }
        }
        Buf qd, qw, qc, qs;
        qd.dev_alloc(z, c.dev, hq.size() * 2, "qd");
        qw.dev_alloc(z, c.dev, hw.size() * 4, "qw");
        qc.dev_alloc(z, c.dev, hcs.size() * 4, "qc");
        qs.dev_alloc(z, c.dev, hsn.size() * 4, "qs");
        copy_h2d(c, qd.p, hq.data(), hq.size() * 2);
        copy_h2d(c, qw.p, hw.data(), hw.size() * 4);
        copy_h2d(c, qc.p, hcs.data(), hcs.size() * 4);
        copy_h2d(c, qs.p, hsn.data(), hsn.size() * 4);
        submit_wait(c);
        Kernel kqk = Kernel{mod.kernel("qk_norm_rope")};
        kqk.group_size(32);
        kqk.arg_ptr(0, qd.p);
        kqk.arg_ptr(1, qw.p);
        kqk.arg_ptr(2, qc.p);
        kqk.arg_ptr(3, qs.p);
        kqk.arg_i32(4, qkv_n);
        kqk.arg_i32(5, di);
        kqk.arg_i32(6, dh);
        kqk.arg_i32(7, rope);
        kqk.arg_i32(8, 0);
        kqk.arg_i32(9, H);
        kqk.arg_f32(10, 1e-5f);
        launch(c, kqk, uint32_t(M), uint32_t(2 * H));
        submit_wait(c);
        Buf qout;
        qout.host_alloc(z, hq.size() * 2, "qout");
        copy_d2h(c, qout.p, qd.p, hq.size() * 2);
        submit_wait(c);

        std::vector<uint16_t> qref = hq;
        for (int r = 0; r < M; ++r)
            for (int y = 0; y < 2 * H; ++y) {
                const int h = y % H, isk = y / H;
                uint16_t *row = qref.data() + size_t(r) * qkv_n + (isk ? di : 0) + h * dh;
                const float *w = hw.data() + size_t(isk) * dh;
                float acc = 0;
                for (int j = 0; j < dh; ++j) {
                    double v = from_bf16(row[j]);
                    acc += v * v;
                }
                const float invr = 1.0f / std::sqrt(float(acc / dh) + 1e-5f);
                float norm[128];
                for (int j = 0; j < dh; ++j) norm[j] = from_bf16(row[j]) * invr * w[j];
                for (int j = 0; j < dh; ++j) {
                    float v = norm[j];
                    if (j < rope) {
                        const int hf = rope / 2;
                        const int p = j < hf ? j + hf : j - hf;
                        const float cj = hcs[size_t(r) * rope + j];
                        const float sj = hsn[size_t(r) * rope + j];
                        v = j < hf ? norm[j] * cj - norm[p] * sj : norm[j] * cj + norm[p] * sj;
                    }
                    row[j] = to_bf16(v);
                }
            }
        bad = 0;
        for (size_t i = 0; i < qref.size(); ++i)
            if (qref[i] != qout.as<uint16_t>()[i]) ++bad;
        logf("qk_norm_rope: %zu/%zu differ  %s", bad, qref.size(), bad ? "FAIL" : "PASS");
        int shown = 0;
        for (int r = 0; r < M && shown < 6; ++r)
            for (int j = 0; j < qkv_n && shown < 6; ++j) {
                size_t i = size_t(r) * qkv_n + j;
                if (qref[i] != qout.as<uint16_t>()[i]) {
                    logf("  r=%d j=%d (%s head %d dim %d) gpu %8.5f ref %8.5f", r, j,
                            j < di ? "Q" : (j < 2 * di ? "K" : "V"), (j % di) / dh, j % dh,
                            from_bf16(qout.as<uint16_t>()[i]), from_bf16(qref[i]));
                    ++shown;
                }
            }
    }
    return bad ? 1 : 0;
}
