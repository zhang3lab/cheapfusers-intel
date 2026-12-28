// vision_attn_bench.cpp -- Qwen3-VL vision attention layer microbench.
//
// One temporal-patch plane: S=4032 tokens, 16 heads, head_dim=72.  The H3
// production attention kernel is D128, so this bench mirrors vae_attn's
// D64->D128 path: Q/K/V are zero-padded to 128 and Q is scaled by sqrt(128/72)
// (kernel scale becomes 1/sqrt(72)).  The upper 56 output dims are dropped.
//
//   ./build/vision_attn_bench [refdir] [bins] [heads] [iters] [kerneldir]
//
// `refdir` contains q_plane.bin/k_plane.bin/v_plane.bin and ref blocks written
// by test/vision_attn_ref.py.  The bench times one head and the full 16-head
// layer, then checks head 0 against the fp64 blocks.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "../src/attn.h"
#include "../src/l0.h"
#include "../src/rt.h"

static std::vector<uint8_t> slurp(const std::string &p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) die("cannot open %s", p.c_str());
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

static bool band_ok(const uint16_t *o, int block, const std::vector<uint8_t> &refbuf,
                    const char *what) {
    const float *r = (const float *)refbuf.data();
    double dot = 0, na = 0, nb = 0, maxabs = 0;
    size_t out_band = 0;
    for (int q = 0; q < 64; ++q) {
        for (int d = 0; d < 128; ++d) {
            const float got = bf16_to_f32(o[(size_t)block * 64 * 128 + q * 128 + d]);
            const float want = r[q * 128 + d];
            dot += (double)got * want;
            na += (double)got * got;
            nb += (double)want * want;
            const double e = std::fabs((double)got - want);
            maxabs = std::max(maxabs, e);
            if (e > 2e-3 + 6e-3 * std::fabs((double)want)) ++out_band;
        }
    }
    const double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
    const bool ok = cos > 0.9999 && out_band == 0;
    std::printf("  check block %3d: cos=%.7f max|diff|=%.3g out-of-band=%zu %s\n",
                block, cos, maxabs, out_band, ok ? "PASS" : "FAIL");
    return ok;
}

int main(int argc, char **argv) {
    std::string ref = argc > 1 ? argv[1] : "../.tmp/vision_attn_ref";
    std::string bins = argc > 2 ? argv[2] : "build/den";
    int heads = argc > 3 ? std::atoi(argv[3]) : 16;
    int iters = argc > 4 ? std::atoi(argv[4]) : 5;
    std::string kernels = argc > 5 ? argv[5] : "build/kernels";
    if (heads < 1) die("heads must be > 0");
    if (iters < 1) die("iters must be > 0");

    auto qp = slurp(ref + "/q_plane.bin");
    auto kp = slurp(ref + "/k_plane.bin");
    auto vp = slurp(ref + "/v_plane.bin");
    if (qp.empty() || kp.empty() || vp.empty()) die("empty attention planes");
    const size_t q_bytes = qp.size(), kv_bytes = kp.size();
    if (q_bytes % 16384 || kv_bytes % 8192 || vp.size() != kv_bytes)
        die("plane sizes do not match D128 layout: q=%zu k=%zu v=%zu", q_bytes, kv_bytes, vp.size());
    const int blocks = (int)(q_bytes / 16384);
    const int tiles = (int)(kv_bytes / 8192);
    const int S = blocks * 64;
    if (tiles != (S + 31) / 32) die("tile count mismatch: S=%d tiles=%d", S, tiles);

    Ze z;
    z.init(1);
    Card &c = z.cards[0];
    Module packmod;
    packmod.load(z, c.dev, kernels + "/pack_dg2.bin");
    Attn attn;
    attn.load(z, c, bins, Kernel{packmod.kernel("attn_combine")});

    const size_t state_bytes = size_t(blocks) * 32768;
    const size_t ml_bytes = size_t(blocks) * 1024;
    const size_t den_bytes = size_t(blocks) * 64 * sizeof(float);
    std::vector<Buf> qs, ks, vs, os, states, mls, dens;
    std::vector<AttnHead> hs(heads);
    qs.reserve(heads); ks.reserve(heads); vs.reserve(heads); os.reserve(heads);
    states.reserve(heads); mls.reserve(heads); dens.reserve(heads);
    for (int h = 0; h < heads; ++h) {
        qs.emplace_back(); ks.emplace_back(); vs.emplace_back(); os.emplace_back();
        states.emplace_back(); mls.emplace_back(); dens.emplace_back();
        qs.back().dev_alloc(z, c.dev, q_bytes, "vision_q");
        ks.back().dev_alloc(z, c.dev, kv_bytes, "vision_k");
        vs.back().dev_alloc(z, c.dev, kv_bytes, "vision_v");
        os.back().dev_alloc(z, c.dev, q_bytes, "vision_o");
        states.back().dev_alloc(z, c.dev, state_bytes, "vision_state");
        mls.back().dev_alloc(z, c.dev, ml_bytes, "vision_ml");
        dens.back().dev_alloc(z, c.dev, den_bytes, "vision_den");
        hs[h] = AttnHead{qs.back().p, ks.back().p, vs.back().p, os.back().p,
                         states.back().p, mls.back().p, dens.back().p};
    }
    for (int h = 0; h < heads; ++h) {
        copy_h2d(c, qs[h].p, qp.data(), q_bytes);
        copy_h2d(c, ks[h].p, kp.data(), kv_bytes);
        copy_h2d(c, vs[h].p, vp.data(), kv_bytes);
    }
    submit_wait(c);

    auto run_one = [&]() {
        attn.whole(c, hs[0], blocks, tiles);
        submit_wait(c);
    };
    auto run_all = [&]() {
        for (int h = 0; h < heads; ++h) attn.whole(c, hs[h], blocks, tiles);
        submit_wait(c);
    };

    run_one();       // warm-up
    run_all();
    double best_one = 1e30, best_all = 1e30;
    for (int i = 0; i < iters; ++i) {
        double t0 = now_ms();
        run_one();
        best_one = std::min(best_one, now_ms() - t0);
    }
    for (int i = 0; i < iters; ++i) {
        double t0 = now_ms();
        run_all();
        best_all = std::min(best_all, now_ms() - t0);
    }

    Buf ho;
    ho.host_alloc(z, q_bytes, "vision_ho");
    copy_d2h(c, ho.p, os[0].p, q_bytes);
    submit_wait(c);

    const double n = (double)S;
    const double flop_one_eff = 4.0 * n * n * 72.0;
    const double flop_one_pad = 4.0 * n * n * 128.0;
    const double flop_all_eff = flop_one_eff * heads;
    const double flop_all_pad = flop_one_pad * heads;
    std::printf("vision attention: S=%d blocks=%d tiles=%d heads=%d real_d=72 padded=128\n",
                S, blocks, tiles, heads);
    std::printf("  1 head   %.3f ms  effective %.2f TF/s  padded %.2f TF/s\n",
                best_one, flop_one_eff / (best_one * 1e-3) / 1e12,
                flop_one_pad / (best_one * 1e-3) / 1e12);
    std::printf("  %2d heads %.3f ms  effective %.2f TF/s  padded %.2f TF/s\n",
                heads, best_all, flop_all_eff / (best_all * 1e-3) / 1e12,
                flop_all_pad / (best_all * 1e-3) / 1e12);

    bool ok = true;
    std::vector<int> ref_blocks;
    {
        std::ifstream f(ref + "/ref_blocks.txt");
        for (int b; f >> b;) ref_blocks.push_back(b);
    }
    if (ref_blocks.empty()) die("no ref_blocks.txt in %s", ref.c_str());
    for (int b : ref_blocks) {
        auto r = slurp(fmt("%s/ref_o_block%d.f32", ref.c_str(), b));
        if (r.size() != size_t(64) * 128 * sizeof(float))
            die("bad ref size for block %d: %zu", b, r.size());
        ok &= band_ok((const uint16_t *)ho.p, b, r, "vision");
    }
    std::printf("%s\n", ok ? "VISION ATTENTION CHECK PASS" : "VISION ATTENTION CHECK FAIL");
    attn.destroy();
    packmod.destroy();
    return ok ? 0 : 1;
}
