// gqa_attn_test.cpp -- run the Level Zero GQA operator from this runtime tree.
//
//   ./gqa_attn_test [bins] [gqa_pack_dg2.bin]
//
// Checks the P=2..8 map rules, a full 8-Q-head group, a partial 2-Q-head group
// and a 3-Q-head group against an independent online-softmax CPU reference.
// The operator packs on the device (gqa_pack.cl), dispatches gqa_whole_def.bin,
// and unpacks to the head-major O contract; padded rows must be zero.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../src/gqa_attn.h"
#include "../src/l0.h"
#include "../src/rt.h"

namespace {

constexpr double kLog2e = 1.4426950408889634;
constexpr double kScale = kLog2e / 11.313708498984761; // log2(e)/sqrt(128)

uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t r = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    return (uint16_t)r;
}

struct Case {
    int P, card, group;
    int S_pad, valid_len;
    int Qc;
};

} // namespace

int main(int argc, char** argv) {
    std::string bins = "/mnt/dache/cheapattention-intel-xe_hpg/release/xe_hpg/out_gqa";
    std::string pack = "build/kernels/gqa_pack_dg2.bin";
    if (argc > 1) bins = argv[1];
    if (argc > 2) pack = argv[2];

    // ---- map checks --------------------------------------------------------
    bool ok = true;
    for (int P = 1; P <= 8; P++) {
        std::vector<GqaCardMap> maps(P);
        for (int c = 0; c < P; c++) {
            if (!gqa_build_card_map(P, c, maps[c])) {
                std::fprintf(stderr, "map build failed P=%d card=%d\n", P, c);
                ok = false;
            }
        }
        std::string e;
        if (!gqa_validate_card_maps(maps.data(), P, &e)) {
            std::fprintf(stderr, "map validation failed P=%d: %s\n", P, e.c_str());
            ok = false;
        }
    }
    {
        GqaCardMap m;
        if (!gqa_build_card_map(3, 1, m) || m.Qc != 21 || m.Gc != 4 || m.group_nq[0] != 2 ||
            m.kv_global[0] != 2 || m.group_q_local[0][0] != 0 || m.group_q_local[0][1] != 1) {
            std::fprintf(stderr, "P=3/card=1 map does not match the spec table\n");
            ok = false;
        }
        if (!gqa_build_card_map(8, 0, m) || m.Qc != 8 || m.Gc != 1 || m.group_nq[0] != 8) {
            std::fprintf(stderr, "P=8/card=0 map does not match the spec table\n");
            ok = false;
        }
    }
    std::printf("maps P=1..8: %s\n", ok ? "PASS" : "FAIL");

    // ---- group descriptor validation --------------------------------------
    {
        GqaCardMap m;
        gqa_build_card_map(4, 0, m);
        GqaGroupDesc d;
        d.n_q = 8;
        d.S_pad = 256;
        d.valid_len = 26;
        d.q_local = m.group_q_local[0];
        d.q = d.k = d.v = d.o = (void*)0x1000;
        std::string e;
        bool good = gqa_validate_group(d, &m, m.Qc, &e);
        GqaGroupDesc b = d;
        b.n_q = 9;
        bool bad_nq = !gqa_validate_group(b, &m, m.Qc, &e);
        b = d;
        b.valid_len = 0;
        bool bad_vl = !gqa_validate_group(b, &m, m.Qc, &e);
        b = d;
        b.S_pad = 128;
        bool bad_align = !gqa_validate_group(b, &m, m.Qc, &e);
        b = d;
        b.scale = 1.0f;
        bool bad_scale = !gqa_validate_group(b, &m, m.Qc, &e);
        bool pass = good && bad_nq && bad_vl && bad_align && bad_scale;
        std::printf("descriptor fail-fast: %s\n", pass ? "PASS" : "FAIL");
        ok &= pass;
    }

    if (!ok) return 1;

    Ze z;
    z.init(1);
    Card& c = z.cards[0];
    GqaAttn op;
    op.load(z, c, bins, pack);

    const Case cases[] = {
        {4, 0, 0, 256, 26, 16}, // full 8-Q-head group, 26-token T2VA padding
        {3, 1, 0, 192, 26, 21}, // partial 2-Q-head boundary group
        {5, 1, 0, 320, 26, 13}, // partial 3-Q-head boundary group
    };
    for (const auto& cs : cases) {
        GqaCardMap map;
        if (!gqa_build_card_map(cs.P, cs.card, map)) {
            std::fprintf(stderr, "map build failed case P=%d\n", cs.P);
            ok = false;
            continue;
        }
        const int n_q = map.group_nq[cs.group];
        const int* q_local = map.group_q_local[cs.group];
        const size_t q_elems = (size_t)cs.Qc * cs.S_pad * 128;
        const size_t kv_elems = (size_t)cs.S_pad * 128;
        std::vector<uint16_t> q(q_elems, 0), k(kv_elems, 0), v(kv_elems, 0);
        std::vector<uint16_t> o(q_elems, 0);
        std::mt19937 rng(1234u + 97u * cs.P + cs.card);
        auto gen = [&](std::vector<uint16_t>& a) {
            for (auto& x : a) x = f32_to_bf16_rne((float)(int)(rng() % 7) - 3.0f);
        };
        gen(q);
        gen(k);
        gen(v);

        Buf dq, dk, dv, do_, ho;
        dq.dev_alloc(z, c.dev, q_elems * 2, "gqa_q");
        dk.dev_alloc(z, c.dev, kv_elems * 2, "gqa_k");
        dv.dev_alloc(z, c.dev, kv_elems * 2, "gqa_v");
        do_.dev_alloc(z, c.dev, q_elems * 2, "gqa_o");
        ho.host_alloc(z, q_elems * 2, "gqa_ho");
        copy_h2d(c, dq.p, q.data(), q_elems * 2);
        copy_h2d(c, dk.p, k.data(), kv_elems * 2);
        copy_h2d(c, dv.p, v.data(), kv_elems * 2);
        fill_zero(c, do_.p, q_elems * 2);
        submit_wait(c);

        GqaGroupDesc d;
        d.n_q = n_q;
        d.S_pad = cs.S_pad;
        d.valid_len = cs.valid_len;
        d.scale = 0.08838834764831845f;
        d.q_local = q_local;
        d.q = dq.p;
        d.k = dk.p;
        d.v = dv.p;
        d.o = do_.p;
        op.run(c, d, map.Qc, &map);
        copy_d2h(c, ho.p, do_.p, q_elems * 2);
        submit_wait(c);

        const uint16_t* got = (const uint16_t*)ho.p;
        double max_abs = 0.0;
        bool finite = true;
        for (int h = 0; h < n_q; h++) {
            const int qh = q_local[h];
            for (int i = 0; i < cs.valid_len; i++) {
                std::vector<double> score(i + 1);
                for (int j = 0; j <= i; j++) {
                    double dot = 0.0;
                    const uint16_t* qr = &q[((size_t)qh * cs.S_pad + i) * 128];
                    const uint16_t* kr = &k[(size_t)j * 128];
                    for (int x = 0; x < 128; x++)
                        dot += (double)bf16_to_f32(qr[x]) * (double)bf16_to_f32(kr[x]);
                    score[j] = dot * kScale;
                }
                double mm = -1e30, ll = 0.0;
                double nn[128] = {0};
                for (int t = 0; t <= i / 32; t++) {
                    const int lo = t * 32, hi = std::min((t + 1) * 32, i + 1);
                    double local = -1e30;
                    for (int j = lo; j < hi; j++) local = std::max(local, score[j]);
                    const double nm = std::max(mm, local);
                    const double al = std::exp2(mm - nm);
                    for (int x = 0; x < 128; x++) nn[x] *= al;
                    double sp = 0.0;
                    for (int j = lo; j < hi; j++) {
                        const double p = std::exp2(score[j] - nm);
                        const float pf = (float)p;
                        const double pb = (double)bf16_to_f32(f32_to_bf16_rne(pf));
                        const uint16_t* vr = &v[(size_t)j * 128];
                        for (int x = 0; x < 128; x++) nn[x] += pb * (double)bf16_to_f32(vr[x]);
                        sp += p;
                    }
                    ll = ll * al + sp;
                    mm = nm;
                }
                for (int x = 0; x < 128; x++) {
                    const double want = nn[x] / ll;
                    const double g =
                        (double)bf16_to_f32(got[((size_t)qh * cs.S_pad + i) * 128 + x]);
                    finite = finite && std::isfinite(g);
                    max_abs = std::max(max_abs, std::fabs(g - want));
                }
            }
        }
        // Padded rows of the group's heads must be exactly zero.
        bool pad_zero = true;
        for (int h = 0; h < n_q; h++) {
            const int qh = q_local[h];
            for (int i = cs.valid_len; i < cs.S_pad; i++)
                for (int x = 0; x < 128; x++)
                    if (got[((size_t)qh * cs.S_pad + i) * 128 + x] != 0) pad_zero = false;
        }
        const bool pass = max_abs <= 0.03 && pad_zero && finite;
        std::printf("P=%d card=%d group=%d n_q=%d S_pad=%d valid=%d: max_abs=%.5f "
                    "pad_zero=%d %s\n",
                    cs.P, cs.card, cs.group, n_q, cs.S_pad, cs.valid_len, max_abs,
                    (int)pad_zero, pass ? "PASS" : "FAIL");
        ok &= pass;
    }

    op.destroy();
    z.shutdown();
    return ok ? 0 : 1;
}
