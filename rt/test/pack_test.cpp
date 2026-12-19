// pack_test.cpp -- validate the GPU pack kernels against prod/packer.py.
//
//   ./pack_test <refdir> [kernels_dir]
//
// refdir comes from rt/test/pack_ref.py.  The GPU packers must reproduce the
// three planes bit for bit.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

#include "../src/l0.h"
#include "../src/rt.h"

static std::vector<uint8_t> slurp(const std::string &p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) die("cannot open %s", p.c_str());
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main(int argc, char **argv) {
    std::string ref = argc > 1 ? argv[1] : "/tmp/packref";
    std::string kdir = argc > 2 ? argv[2] : "build/kernels";
    const int S = 2048, d = 256, di = 128;
    const int qkv_n = 3 * di;

    auto qkv = slurp(ref + "/qkv.bin");
    auto qref = slurp(ref + "/q_plane.bin");
    auto kref = slurp(ref + "/k_plane.bin");
    auto vref = slurp(ref + "/v_plane.bin");
    if (qkv.size() != (size_t)S * qkv_n * 2) die("bad qkv size");

    Ze z;
    z.init(1);
    Card &c = z.cards[0];

    Buf dqkv, dq, dk, dv;
    dqkv.dev_alloc(z, c.dev, qkv.size(), "qkv");
    dq.dev_alloc(z, c.dev, qref.size(), "q");
    dk.dev_alloc(z, c.dev, kref.size(), "k");
    dv.dev_alloc(z, c.dev, vref.size(), "v");
    Buf hq, hk, hv;
    hq.host_alloc(z, qref.size(), "hq");
    hk.host_alloc(z, kref.size(), "hk");
    hv.host_alloc(z, vref.size(), "hv");

    Module mod;
    mod.load(z, c.dev, kdir + "/pack_dg2.bin");
    Kernel kq{mod.kernel("pack_q")}, kk{mod.kernel("pack_k")}, kv{mod.kernel("pack_v")};

    copy_h2d(c, dqkv.p, qkv.data(), qkv.size());
    submit_wait(c);

    const int blocks = S / 64, tiles = S / 32;
    kq.group_size(256);
    kq.arg_ptr(0, dqkv.p);
    kq.arg_i32(1, qkv_n);
    kq.arg_i32(2, 0);           // q base
    kq.arg_ptr(3, dq.p);
    kq.arg_i32(4, 0);           // block_base
    kq.arg_u32(5, (uint32_t)(blocks * 4096));
    launch(c, kq, (blocks * 4096 + 255) / 256);

    kk.group_size(256);
    kk.arg_ptr(0, dqkv.p);
    kk.arg_i32(1, qkv_n);
    kk.arg_i32(2, di);          // k base
    kk.arg_ptr(3, dk.p);
    kk.arg_i32(4, 0);
    kk.arg_u32(5, (uint32_t)(tiles * 2048));
    launch(c, kk, (tiles * 2048 + 255) / 256);

    kv.group_size(256);
    kv.arg_ptr(0, dqkv.p);
    kv.arg_i32(1, qkv_n);
    kv.arg_i32(2, 2 * di);      // v base
    kv.arg_ptr(3, dv.p);
    kv.arg_i32(4, 0);
    kv.arg_u32(5, (uint32_t)(tiles * 2048));
    launch(c, kv, (tiles * 2048 + 255) / 256);
    submit_wait(c);

    copy_d2h(c, hq.p, dq.p, qref.size());
    copy_d2h(c, hk.p, dk.p, kref.size());
    copy_d2h(c, hv.p, dv.p, vref.size());
    submit_wait(c);

    auto cmp = [](const char *name, const uint8_t *a, const uint8_t *b, size_t n) {
        size_t bad = 0, first = (size_t)-1;
        for (size_t i = 0; i < n; i += 4) {
            if (std::memcmp(a + i, b + i, 4)) {
                if (first == (size_t)-1) first = i / 4;
                ++bad;
            }
        }
        std::printf("%-8s %s  (%zu/%zu dwords differ%s)\n", name, bad ? "FAIL" : "PASS", bad,
                n / 4, bad ? fmt(", first dword %zu", first).c_str() : "");
        return bad == 0;
    };
    bool ok = true;
    ok &= cmp("q_plane", (const uint8_t *)hq.p, qref.data(), qref.size());
    ok &= cmp("k_plane", (const uint8_t *)hk.p, kref.data(), kref.size());
    ok &= cmp("v_plane", (const uint8_t *)hv.p, vref.data(), vref.size());
    return ok ? 0 : 1;
}
