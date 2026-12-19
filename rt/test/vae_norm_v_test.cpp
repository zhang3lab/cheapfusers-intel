// vae_norm_v_test.cpp -- compare the coalesced-store norm variants with the
// original kernels on identical inputs (bitwise, f16 raw bits and f32 h).
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "l0.h"
#include "rt.h"

static size_t diff_u16(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b,
                       int *first) {
    size_t n = 0;
    *first = -1;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) {
            if (*first < 0) *first = int(i);
            ++n;
        }
    return n;
}

static size_t diff_f32(const std::vector<float> &a, const std::vector<float> &b, int *first) {
    size_t n = 0;
    *first = -1;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) {
            if (*first < 0) *first = int(i);
            ++n;
        }
    return n;
}

int main(int argc, char **argv) {
    (void)argc;
    (void)argv;
    const int d = 2048;
    Ze z;
    logf("init ze");
    z.init(1);
    Card &c = z.cards[0];
    Module mod;
    mod.load(z, c.dev, "build/kernels/vae_dg2.bin");
    Kernel k_rms{mod.kernel("vae_rms_norm")}, k_rms_v{mod.kernel("vae_rms_norm_v")};
    Kernel k_res{mod.kernel("vae_res_rms")}, k_res_v{mod.kernel("vae_res_rms_v")};

    int failed = 0;
    for (int rows : {1, 4, 64}) {
        std::mt19937 rng(12345u + rows);
        std::normal_distribution<float> nd(0.0f, 0.7f);
        std::vector<float> x(size_t(rows) * d), w(d), h0(size_t(rows) * d),
                delta(size_t(rows) * d), scale(d);
        for (auto &v : x) v = nd(rng);
        for (auto &v : h0) v = nd(rng);
        for (auto &v : delta) v = nd(rng);
        for (auto &v : w) v = 0.5f + 0.1f * nd(rng);
        for (auto &v : scale) v = 0.5f + 0.1f * nd(rng);

        Buf dx, dw, dh0, dh1, ddelta, dscale, dout0, dout1;
        dx.dev_alloc(z, c.dev, x.size() * 4, "x");
        dw.dev_alloc(z, c.dev, w.size() * 4, "w");
        dh0.dev_alloc(z, c.dev, h0.size() * 4, "h0");
        dh1.dev_alloc(z, c.dev, h0.size() * 4, "h1");
        ddelta.dev_alloc(z, c.dev, delta.size() * 4, "delta");
        dscale.dev_alloc(z, c.dev, scale.size() * 4, "scale");
        dout0.dev_alloc(z, c.dev, size_t(rows) * d * 2, "out0");
        dout1.dev_alloc(z, c.dev, size_t(rows) * d * 2, "out1");
        copy_h2d(c, dx.p, x.data(), x.size() * 4);
        copy_h2d(c, dw.p, w.data(), w.size() * 4);
        copy_h2d(c, ddelta.p, delta.data(), delta.size() * 4);
        copy_h2d(c, dscale.p, scale.data(), scale.size() * 4);
        submit_wait(c);

        // rms_norm: original vs v
        for (Kernel *k : {&k_rms, &k_rms_v}) {
            k->group_size(256);
            k->arg_ptr(0, dx.p);
            k->arg_ptr(1, dw.p);
            k->arg_ptr(2, k == &k_rms ? dout0.p : dout1.p);
            k->arg_i32(3, d);
            k->arg_f32(4, 1e-5f);
            launch(c, *k, uint32_t(rows));
        }
        submit_wait(c);
        std::vector<uint16_t> o0(size_t(rows) * d), o1(size_t(rows) * d);
        copy_d2h(c, o0.data(), dout0.p, o0.size() * 2);
        copy_d2h(c, o1.data(), dout1.p, o1.size() * 2);
        submit_wait(c);
        int first = -1;
        const size_t nrms = diff_u16(o0, o1, &first);
        logf("rows %d rms_norm diff %zu (first %d) %s", rows, nrms, first,
             nrms == 0 ? "OK" : "FAIL");
        if (nrms) ++failed;

        // res_rms: original vs v, each from the same starting h
        copy_h2d(c, dh0.p, h0.data(), h0.size() * 4);
        copy_h2d(c, dh1.p, h0.data(), h0.size() * 4);
        submit_wait(c);
        for (Kernel *k : {&k_res, &k_res_v}) {
            k->group_size(256);
            k->arg_ptr(0, k == &k_res ? dh0.p : dh1.p);
            k->arg_ptr(1, ddelta.p);
            k->arg_ptr(2, dscale.p);
            k->arg_ptr(3, dw.p);
            k->arg_ptr(4, k == &k_res ? dout0.p : dout1.p);
            k->arg_i32(5, d);
            k->arg_f32(6, 1e-5f);
            launch(c, *k, uint32_t(rows));
        }
        submit_wait(c);
        std::vector<float> h_a(size_t(rows) * d), h_b(size_t(rows) * d);
        copy_d2h(c, h_a.data(), dh0.p, h_a.size() * 4);
        copy_d2h(c, h_b.data(), dh1.p, h_b.size() * 4);
        copy_d2h(c, o0.data(), dout0.p, o0.size() * 2);
        copy_d2h(c, o1.data(), dout1.p, o1.size() * 2);
        submit_wait(c);
        int fh = -1, fo = -1;
        const size_t nh = diff_f32(h_a, h_b, &fh);
        const size_t no = diff_u16(o0, o1, &fo);
        logf("rows %d res_rms h diff %zu (first %d), out diff %zu (first %d) %s", rows, nh, fh,
             no, fo, (nh == 0 && no == 0) ? "OK" : "FAIL");
        if (nh || no) ++failed;
    }
    logf("norm variant check: %s", failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}
