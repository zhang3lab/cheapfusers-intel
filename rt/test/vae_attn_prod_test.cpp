// vae_attn_prod_test.cpp -- the padded-D128 prod attention on random q/k/v,
// dumped for a numpy comparison (no naive kernel in the way: the exact f32
// attention is the reference).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "l0.h"
#include "real_io.h"
#include "rt.h"
#include "vae_attn.h"

static float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    float v = e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m | 0x400u), int(e) - 25);
    return s ? -v : v;
}

int main(int argc, char **argv) {
    const int rows = argc > 1 ? atoi(argv[1]) : 1797;
    const int H = 32, ND = 64, PD = 128;
    int kv_rows = 1;
    while (kv_rows * 32 < rows) kv_rows <<= 1;
    kv_rows *= 32;
    const size_t row_stride = size_t(3) * H * PD;
    Ze z;
    logf("init ze");
    z.init(1);
    logf("ze up");
    Card &c = z.cards[0];
    Module mod;
    mod.load(z, c.dev, "build/kernels/vae_dg2.bin");
    Kernel k_cast{mod.kernel("vae_cast_v_pad")};

    std::vector<float> q(size_t(rows) * H * ND), k(q.size()), v(q.size());
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.6f);
    for (size_t i = 0; i < q.size(); ++i) q[i] = nd(rng), k[i] = nd(rng), v[i] = nd(rng);

    Buf dq, dk, dv, qkv, dp;
    dq.dev_alloc(z, c.dev, q.size() * 4, "q");
    dk.dev_alloc(z, c.dev, q.size() * 4, "k");
    dv.dev_alloc(z, c.dev, q.size() * 4, "v");
    dp.dev_alloc(z, c.dev, q.size() * 2, "o");
    qkv.dev_alloc(z, c.dev, size_t(kv_rows) * row_stride * 2, "qkv");
    // the prod kernel's softmax is 1/sqrt(128); Q * sqrt(2) makes it 1/sqrt(64).
    // `qs` must outlive the (asynchronous) H2D copy: keep it at function scope.
    std::vector<float> qs(q);
    for (auto &x : qs) x *= std::sqrt(2.0f);
    copy_h2d(c, dq.p, qs.data(), qs.size() * 4);
    copy_h2d(c, dk.p, k.data(), k.size() * 4);
    copy_h2d(c, dv.p, v.data(), v.size() * 4);
    logf("h2d qkv sources done");
    std::vector<uint8_t> zeros(size_t(kv_rows - rows) * row_stride * 2, 0);
    copy_h2d(c, reinterpret_cast<uint8_t *>(qkv.p) + size_t(rows) * row_stride * 2, zeros.data(),
             zeros.size());
    logf("h2d zeros done, waiting");
    submit_wait(c);
    logf("first wait done");

    for (auto [src, base] : {std::pair<void *, int>{dq.p, 0}, {dk.p, H * PD}, {dv.p, 2 * H * PD}}) {
        k_cast.group_size(256);
        k_cast.arg_ptr(0, src);
        k_cast.arg_ptr(1, qkv.p);
        k_cast.arg_i32(2, int(row_stride));
        k_cast.arg_i32(3, base);
        k_cast.arg_i32(4, H);
        k_cast.arg_i32(5, ND);
        k_cast.arg_i32(6, PD);
        launch(c, k_cast, uint32_t((H * PD / 8 + 255) / 256), uint32_t(rows));
    }
    submit_wait(c);
    // the isolation test feeds raw q/k/v; scale Q by sqrt(2) for the 1/sqrt(64) softmax
    logf("qkv ready (rows %d, kv_rows %d)", rows, kv_rows);

    vae::ProdAttn pa;
    std::string err;
    if (!pa.init(z, c, "build/den", "build/kernels/pack_dg2.bin", mod, rows, 1, err))
        die("prod: %s", err.c_str());
    logf("prod init done");
    pa.run(qkv, dp, 1);
    logf("prod run done");

    std::vector<uint16_t> p16(size_t(rows) * H * ND);
    copy_d2h(c, p16.data(), dp.p, p16.size() * 2);
    submit_wait(c);
    std::string e2;
    npy_write_f32("/tmp/attn_q.npy", q.data(), {rows, H, ND}, e2);
    npy_write_f32("/tmp/attn_k.npy", k.data(), {rows, H, ND}, e2);
    npy_write_f32("/tmp/attn_v.npy", v.data(), {rows, H, ND}, e2);
    std::vector<float> pf(p16.size());
    for (size_t i = 0; i < pf.size(); ++i) pf[i] = h2f(p16[i]);
    npy_write_f32("/tmp/attn_prod.npy", pf.data(), {rows, H, ND}, e2);
    logf("dumped q/k/v and the prod output");
    return 0;
}
