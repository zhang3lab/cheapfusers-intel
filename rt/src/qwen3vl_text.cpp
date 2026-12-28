// qwen3vl_text.cpp -- native Qwen3-VL language tower (BF16, text A Ulysses).
#include "qwen3vl_text.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "gemm.h"
#include "gqa_attn.h"
#include "l0.h"
#include "qwen3vl_pkg.h"
#include "rt.h"

namespace qwen3vl {

namespace {

struct TextLayerHost {
    const uint8_t *qkv_s = nullptr;   // cinfba [10240][5120] + escval
    const uint8_t *o_s = nullptr;     // cinfba [5120][8192] + escval
    const uint8_t *gu_s = nullptr;    // cinfba [51200][5120] + escval
    const uint8_t *down_s = nullptr;  // cinfba [5120][25600] + escval
    size_t qkv_nbytes = 0, o_nbytes = 0, gu_nbytes = 0, down_nbytes = 0;
    int h_qkv = 0, h_o = 0, h_gu = 0, h_down = 0;
    std::vector<uint16_t> in_norm, post_norm;
    std::vector<uint16_t> q_norm, k_norm;
};

static bool get_exact(Ckpt &ck, const std::string &name, void *dst, size_t elems,
                      std::string &err) {
    const StTensor *t = ck.find(name);
    if (!t) { err = "missing checkpoint tensor: " + name; return false; }
    if (t->dtype != "BF16") {
        err = "tensor " + name + " is " + t->dtype + ", expected BF16";
        return false;
    }
    if (t->nbytes != elems * 2) {
        err = "tensor " + name + " has " + std::to_string(t->nbytes / 2) +
              " elements, expected " + std::to_string(elems);
        return false;
    }
    if (t->nbytes) std::memcpy(dst, t->data, t->nbytes);
    return true;
}

static bool load_text_layer(Ckpt &ck, int l, const QwenPkg &pkg, TextLayerHost &h,
                            std::string &err) {
    const std::string pre = fmt("model.language_model.layers.%d.", l);
    h.qkv_s = pkg.text_layer(l, 0);
    h.o_s = pkg.text_layer(l, 1);
    h.gu_s = pkg.text_layer(l, 2);
    h.down_s = pkg.text_layer(l, 3);
    if (!h.qkv_s || !h.o_s || !h.gu_s || !h.down_s) {
        err = "package is missing a text layer stream";
        return false;
    }
    h.qkv_nbytes = pkg.text_layer_bytes(l, 0);
    h.o_nbytes = pkg.text_layer_bytes(l, 1);
    h.gu_nbytes = pkg.text_layer_bytes(l, 2);
    h.down_nbytes = pkg.text_layer_bytes(l, 3);
    h.h_qkv = pkg.h_text_layer(l, 0);
    h.h_o = pkg.h_text_layer(l, 1);
    h.h_gu = pkg.h_text_layer(l, 2);
    h.h_down = pkg.h_text_layer(l, 3);
    h.in_norm.assign(5120, 0);
    h.post_norm.assign(5120, 0);
    h.q_norm.assign(128, 0);
    h.k_norm.assign(128, 0);
    if (!get_exact(ck, pre + "input_layernorm.weight", h.in_norm.data(), 5120, err))
        return false;
    if (!get_exact(ck, pre + "post_attention_layernorm.weight", h.post_norm.data(), 5120, err))
        return false;
    if (!get_exact(ck, pre + "self_attn.q_norm.weight", h.q_norm.data(), 128, err))
        return false;
    if (!get_exact(ck, pre + "self_attn.k_norm.weight", h.k_norm.data(), 128, err))
        return false;
    return true;
}

struct QwenBarrier {
    std::atomic<int> count{0};
    std::atomic<int> gen{0};
    void wait(int P) {
        if (P <= 1) return;
        const int g = gen.load(std::memory_order_acquire);
        if (count.fetch_add(1) == P - 1) {
            count.store(0, std::memory_order_relaxed);
            gen.fetch_add(1, std::memory_order_release);
        } else {
            while (gen.load(std::memory_order_acquire) < g + 1) {
#if defined(__x86_64__)
                __builtin_ia32_pause();
#endif
            }
        }
    }
};

struct QwenTextCard {
    Ze *z = nullptr;
    Card *c = nullptr;
    GqaCardMap map;
    std::vector<GqaCardMap> maps;
    const std::vector<QwenTextCard *> *all = nullptr;
    int P = 1, card = 0, S = 0, S_pad = 0, tpc = 0, t0 = 0, layers = 0;
    bool has_vision = false;

    Gemm gemm;
    GqaAttn gqa;
    Module mod_qwen;
    Kernel k_rms, k_qkrope, k_add, k_silu, k_addr, k_pack, k_slice, k_trans;

    Buf w_qkv, w_o, w_gu, w_down, w_in_norm, w_post_norm, w_qnorm, w_knorm;
    Buf hidden, normed, qkv, attn_o, proj_out, gate_up, silu, mlp_out;
    Buf cos_local, sin_local, visual_pos;
    std::array<Buf, 3> deep;
    Buf q_planes, k_planes, v_planes, o_planes;

    std::vector<Buf> q_send_dev, k_send_dev, v_send_dev, o_send_dev;
    std::vector<Buf> q_send_host, k_send_host, v_send_host, o_send_host;
    Buf q_plane_host, k_plane_host, v_plane_host, o_head_host, o_head_dev;
    std::string debug_dir;

    void init(Ze &zz, Card &cc, int cidx, const TextRunInput &in, int S_pad_,
              const std::vector<GqaCardMap> &maps_,
              const std::vector<float> &cos_full, const std::vector<float> &sin_full) {
        z = &zz;
        c = &cc;
        card = cidx;
        P = in.P;
        S = in.n_tokens;
        S_pad = S_pad_;
        tpc = S_pad / P;
        t0 = card * tpc;
        layers = in.layers;
        has_vision = in.has_vision;
        maps = maps_;
        map = maps_[card];

        mod_qwen.load(*z, c->dev, in.kernels + "/qwen_dg2.bin");
        k_rms = Kernel{mod_qwen.kernel("qwen_rms_norm_bf16")};
        k_qkrope = Kernel{mod_qwen.kernel("qwen_text_qk_norm_rope_bf16")};
        k_add = Kernel{mod_qwen.kernel("qwen_add_bf16")};
        k_silu = Kernel{mod_qwen.kernel("qwen_silu_mul_bf16")};
        k_addr = Kernel{mod_qwen.kernel("qwen_add_rows_bf16")};
        k_pack = Kernel{mod_qwen.kernel("qwen_pack_heads_bf16")};
        k_slice = Kernel{mod_qwen.kernel("qwen_slice_head_rows_bf16")};
        k_trans = Kernel{mod_qwen.kernel("qwen_transpose_heads_bf16")};
        gemm.init(*c, z->driver, z->ctx);
        gemm.set_weight_scale(1.0f);
        gqa.load(*z, *c, in.gqa_bins, in.kernels + "/gqa_pack_dg2.bin");
        if (const char *d = std::getenv("RT_QWEN_TEXT_DEBUG")) debug_dir = d;

        size_t qkv_max = size_t(10240) * 5120 * 3 / 2;
        size_t o_max = size_t(5120) * 8192 * 3 / 2;
        size_t gu_max = size_t(51200) * 5120 * 3 / 2;
        size_t down_max = size_t(5120) * 25600 * 3 / 2;
        if (in.pkg) {
            for (int l = 0; l < in.layers; ++l) {
                qkv_max = std::max(qkv_max, in.pkg->text_layer_bytes(l, 0));
                o_max = std::max(o_max, in.pkg->text_layer_bytes(l, 1));
                gu_max = std::max(gu_max, in.pkg->text_layer_bytes(l, 2));
                down_max = std::max(down_max, in.pkg->text_layer_bytes(l, 3));
            }
        }
        auto alloc = [&](Buf &b, size_t n, const char *tag) { b.dev_alloc(*z, c->dev, n, tag); };
        alloc(w_qkv, qkv_max, "txt_qkv_w");
        alloc(w_o, o_max, "txt_o_w");
        alloc(w_gu, gu_max, "txt_gu_w");
        alloc(w_down, down_max, "txt_down_w");
        alloc(w_in_norm, 5120 * 2, "txt_in_norm");
        alloc(w_post_norm, 5120 * 2, "txt_post_norm");
        alloc(w_qnorm, 128 * 2, "txt_qnorm");
        alloc(w_knorm, 128 * 2, "txt_knorm");
        alloc(hidden, size_t(tpc) * 5120 * 2, "txt_hidden");
        alloc(normed, size_t(tpc) * 5120 * 2, "txt_norm");
        alloc(qkv, size_t(tpc) * 10240 * 2, "txt_qkv");
        alloc(attn_o, size_t(tpc) * 8192 * 2, "txt_attn_o");
        alloc(proj_out, size_t(tpc) * 5120 * 2, "txt_proj_o");
        alloc(gate_up, size_t(tpc) * 51200 * 2, "txt_gate_up");
        alloc(silu, size_t(tpc) * 25600 * 2, "txt_silu");
        alloc(mlp_out, size_t(tpc) * 5120 * 2, "txt_mlp_o");
        alloc(cos_local, size_t(tpc) * 128 * 4, "txt_cos");
        alloc(sin_local, size_t(tpc) * 128 * 4, "txt_sin");
        alloc(visual_pos, size_t(tpc) * 4, "txt_vpos");
        alloc(q_planes, size_t(map.Qc) * S_pad * 128 * 2, "txt_qp");
        alloc(k_planes, size_t(map.Gc) * S_pad * 128 * 2, "txt_kp");
        alloc(v_planes, size_t(map.Gc) * S_pad * 128 * 2, "txt_vp");
        alloc(o_planes, size_t(map.Qc) * S_pad * 128 * 2, "txt_op");

        if (P > 1) {
            q_send_dev.resize(P);
            k_send_dev.resize(P);
            v_send_dev.resize(P);
            o_send_dev.resize(P);
            q_send_host.resize(P);
            k_send_host.resize(P);
            v_send_host.resize(P);
            o_send_host.resize(P);
            for (int d = 0; d < P; ++d) {
                const size_t qb = size_t(maps[d].Qc) * tpc * 128 * 2;
                const size_t kvb = size_t(maps[d].Gc) * tpc * 128 * 2;
                const size_t ob = size_t(map.Qc) * tpc * 128 * 2;
                alloc(q_send_dev[d], qb, "txt_qsend");
                alloc(k_send_dev[d], kvb, "txt_ksend");
                alloc(v_send_dev[d], kvb, "txt_vsend");
                alloc(o_send_dev[d], ob, "txt_osend");
                q_send_host[d].host_alloc(*z, qb, "txt_qsend_h");
                k_send_host[d].host_alloc(*z, kvb, "txt_ksend_h");
                v_send_host[d].host_alloc(*z, kvb, "txt_vsend_h");
                o_send_host[d].host_alloc(*z, ob, "txt_osend_h");
            }
            q_plane_host.host_alloc(*z, size_t(map.Qc) * S_pad * 128 * 2, "txt_qplane_h");
            k_plane_host.host_alloc(*z, size_t(map.Gc) * S_pad * 128 * 2, "txt_kplane_h");
            v_plane_host.host_alloc(*z, size_t(map.Gc) * S_pad * 128 * 2, "txt_vplane_h");
            o_head_host.host_alloc(*z, size_t(64) * tpc * 128 * 2, "txt_ohead_h");
            alloc(o_head_dev, size_t(64) * tpc * 128 * 2, "txt_ohead");
        }

        // static inputs
        copy_h2d(*c, hidden.p, in.embeds + size_t(t0) * 5120, size_t(tpc) * 5120 * 2);
        copy_h2d(*c, cos_local.p, cos_full.data() + size_t(t0) * 128, size_t(tpc) * 128 * 4);
        copy_h2d(*c, sin_local.p, sin_full.data() + size_t(t0) * 128, size_t(tpc) * 128 * 4);
        std::vector<int32_t> vp(tpc, -1);
        if (in.visual_pos) std::memcpy(vp.data(), in.visual_pos + t0, size_t(tpc) * 4);
        copy_h2d(*c, visual_pos.p, vp.data(), size_t(tpc) * 4);
        if (has_vision) {
            for (int i = 0; i < 3; ++i) {
                const auto &v = (*in.deepstack)[i];
                alloc(deep[i], v.size() * 2, "txt_deep");
                copy_h2d(*c, deep[i].p, v.data(), v.size() * 2);
            }
        }
        submit_wait(*c);
    }

    void destroy() {
        gqa.destroy();
        mod_qwen.destroy();
    }

    void gemm_cinfba(const Buf &a, const Buf &w, Buf &out, int M, int K, int N, int h) {
        gemm.run(const_cast<void *>(a.p), const_cast<void *>(w.p), out.p, M, K, N, 0, h);
    }

    void rms_norm(const Buf &in, const Buf &w, Buf &out) {
        k_rms.group_size(256);
        k_rms.arg_ptr(0, const_cast<void *>(in.p));
        k_rms.arg_ptr(1, const_cast<void *>(w.p));
        k_rms.arg_ptr(2, out.p);
        k_rms.arg_u32(3, uint32_t(tpc));
        k_rms.arg_u32(4, 5120);
        k_rms.arg_f32(5, kRmsEps);
        launch(*c, k_rms, uint32_t(tpc));
    }

    void qk_rope() {
        k_qkrope.group_size(32);
        k_qkrope.arg_ptr(0, qkv.p);
        k_qkrope.arg_ptr(1, w_qnorm.p);
        k_qkrope.arg_ptr(2, w_knorm.p);
        k_qkrope.arg_ptr(3, cos_local.p);
        k_qkrope.arg_ptr(4, sin_local.p);
        k_qkrope.arg_u32(5, uint32_t(tpc));
        k_qkrope.arg_f32(6, kRmsEps);
        launch(*c, k_qkrope, uint32_t(tpc), 72);
    }

    void add_inplace(const Buf &b, Buf &a, size_t n) {
        k_add.arg_ptr(0, a.p);
        k_add.arg_ptr(1, const_cast<void *>(b.p));
        k_add.arg_ptr(2, a.p);
        k_add.arg_u64(3, n);
        launch(*c, k_add, uint32_t((n + 255) / 256) * 256);
    }

    void pack_heads(const Buf &src, int row_stride, int base_col, int h0, int n_heads,
                    int rows, Buf &dst) {
        const size_t total = size_t(n_heads) * rows * 16;
        k_pack.arg_ptr(0, const_cast<void *>(src.p));
        k_pack.arg_u32(1, uint32_t(row_stride));
        k_pack.arg_u32(2, uint32_t(base_col));
        k_pack.arg_u32(3, uint32_t(h0));
        k_pack.arg_u32(4, uint32_t(n_heads));
        k_pack.arg_u32(5, uint32_t(rows));
        k_pack.arg_ptr(6, dst.p);
        launch(*c, k_pack, uint32_t((total + 255) / 256) * 256);
    }

    void slice_rows(const Buf &src, int src_rows, int h0, int n_heads, int row0, int rows,
                    Buf &dst) {
        const size_t total = size_t(n_heads) * rows * 16;
        k_slice.arg_ptr(0, const_cast<void *>(src.p));
        k_slice.arg_u32(1, uint32_t(src_rows));
        k_slice.arg_u32(2, uint32_t(h0));
        k_slice.arg_u32(3, uint32_t(n_heads));
        k_slice.arg_u32(4, uint32_t(row0));
        k_slice.arg_u32(5, uint32_t(rows));
        k_slice.arg_ptr(6, dst.p);
        launch(*c, k_slice, uint32_t((total + 255) / 256) * 256);
    }

    void transpose_o(const Buf &src, int H, int M) {
        const size_t total = size_t(H) * M * 16;
        k_trans.arg_ptr(0, const_cast<void *>(src.p));
        k_trans.arg_ptr(1, attn_o.p);
        k_trans.arg_u32(2, uint32_t(H));
        k_trans.arg_u32(3, uint32_t(M));
        launch(*c, k_trans, uint32_t((total + 255) / 256) * 256);
    }

    void mix_qkv(int d) {
        const size_t row_bytes = 128 * 2;
        uint8_t *qd = reinterpret_cast<uint8_t *>(q_plane_host.p);
        uint8_t *kd = reinterpret_cast<uint8_t *>(k_plane_host.p);
        uint8_t *vd = reinterpret_cast<uint8_t *>(v_plane_host.p);
        for (int h = 0; h < map.Qc; ++h)
            for (int s = 0; s < P; ++s) {
                const uint8_t *src = reinterpret_cast<const uint8_t *>(
                    (*all)[s]->q_send_host[d].p) + size_t(h) * tpc * row_bytes;
                std::memcpy(qd + (size_t(h) * S_pad + size_t(s) * tpc) * row_bytes, src,
                            size_t(tpc) * row_bytes);
            }
        for (int g = 0; g < map.Gc; ++g)
            for (int s = 0; s < P; ++s) {
                const uint8_t *k = reinterpret_cast<const uint8_t *>(
                    (*all)[s]->k_send_host[d].p) + size_t(g) * tpc * row_bytes;
                const uint8_t *v = reinterpret_cast<const uint8_t *>(
                    (*all)[s]->v_send_host[d].p) + size_t(g) * tpc * row_bytes;
                std::memcpy(kd + (size_t(g) * S_pad + size_t(s) * tpc) * row_bytes, k,
                            size_t(tpc) * row_bytes);
                std::memcpy(vd + (size_t(g) * S_pad + size_t(s) * tpc) * row_bytes, v,
                            size_t(tpc) * row_bytes);
            }
        copy_h2d(*c, q_planes.p, q_plane_host.p, q_plane_host.bytes);
        copy_h2d(*c, k_planes.p, k_plane_host.p, k_plane_host.bytes);
        copy_h2d(*c, v_planes.p, v_plane_host.p, v_plane_host.bytes);
        submit_wait(*c);
    }

    void mix_o(int d) {
        const size_t row_bytes = 128 * 2;
        uint8_t *dst = reinterpret_cast<uint8_t *>(o_head_host.p);
        for (int s = 0; s < P; ++s) {
            const QwenTextCard *sc = (*all)[s];
            for (int lq = 0; lq < sc->map.Qc; ++lq) {
                const int q = sc->map.q_start + lq;
                const uint8_t *src = reinterpret_cast<const uint8_t *>(
                    sc->o_send_host[d].p) + size_t(lq) * tpc * row_bytes;
                std::memcpy(dst + size_t(q) * tpc * row_bytes, src, size_t(tpc) * row_bytes);
            }
        }
        copy_h2d(*c, o_head_dev.p, o_head_host.p, o_head_host.bytes);
        submit_wait(*c);
        transpose_o(o_head_dev, 64, tpc);
        submit_wait(*c);
    }

    void run_layer(const TextLayerHost &h, QwenBarrier &bar, int layer) {
        // layer weights (all replicated)
        copy_h2d(*c, w_qkv.p, h.qkv_s, h.qkv_nbytes);
        copy_h2d(*c, w_o.p, h.o_s, h.o_nbytes);
        copy_h2d(*c, w_gu.p, h.gu_s, h.gu_nbytes);
        copy_h2d(*c, w_down.p, h.down_s, h.down_nbytes);
        submit_wait(*c);
        copy_h2d(*c, w_in_norm.p, h.in_norm.data(), h.in_norm.size() * 2);
        copy_h2d(*c, w_post_norm.p, h.post_norm.data(), h.post_norm.size() * 2);
        copy_h2d(*c, w_qnorm.p, h.q_norm.data(), h.q_norm.size() * 2);
        copy_h2d(*c, w_knorm.p, h.k_norm.data(), h.k_norm.size() * 2);
        submit_wait(*c);

        rms_norm(hidden, w_in_norm, normed);
        submit_wait(*c);
        gemm_cinfba(normed, w_qkv, qkv, tpc, 5120, 10240, h.h_qkv);
        qk_rope();
        submit_wait(*c);

        if (P == 1) {
            pack_heads(qkv, 10240, 0, 0, 64, tpc, q_planes);
            pack_heads(qkv, 10240, 8192, 0, 8, tpc, k_planes);
            pack_heads(qkv, 10240, 9216, 0, 8, tpc, v_planes);
            submit_wait(*c);
        } else {
            for (int d = 0; d < P; ++d) {
                pack_heads(qkv, 10240, 0, maps[d].q_start, maps[d].Qc, tpc, q_send_dev[d]);
                pack_heads(qkv, 10240, 8192, maps[d].kv_global[0], maps[d].Gc, tpc, k_send_dev[d]);
                pack_heads(qkv, 10240, 9216, maps[d].kv_global[0], maps[d].Gc, tpc, v_send_dev[d]);
            }
            submit_wait(*c);
            for (int d = 0; d < P; ++d) {
                copy_d2h(*c, q_send_host[d].p, q_send_dev[d].p, q_send_host[d].bytes);
                copy_d2h(*c, k_send_host[d].p, k_send_dev[d].p, k_send_host[d].bytes);
                copy_d2h(*c, v_send_host[d].p, v_send_dev[d].p, v_send_host[d].bytes);
            }
            submit_wait(*c);
            bar.wait(P);
            mix_qkv(card);
            bar.wait(P);
        }

        // GQA attention on the full sequence, local Q heads / KV groups
        for (int lg = 0; lg < map.Gc; ++lg) {
            GqaGroupDesc dg;
            dg.n_q = map.group_nq[lg];
            dg.S_pad = S_pad;
            dg.valid_len = S;
            dg.scale = 0.0883883476f;
            dg.q_local = map.group_q_local[lg];
            dg.q = q_planes.p;
            dg.k = reinterpret_cast<uint8_t *>(k_planes.p) + size_t(lg) * S_pad * 128 * 2;
            dg.v = reinterpret_cast<uint8_t *>(v_planes.p) + size_t(lg) * S_pad * 128 * 2;
            dg.o = o_planes.p;
            gqa.run(*c, dg, map.Qc, &map);
        }

        if (P == 1) {
            transpose_o(o_planes, 64, tpc);
            submit_wait(*c);
        } else {
            for (int d = 0; d < P; ++d)
                slice_rows(o_planes, S_pad, 0, map.Qc, d * tpc, tpc, o_send_dev[d]);
            submit_wait(*c);
            for (int d = 0; d < P; ++d)
                copy_d2h(*c, o_send_host[d].p, o_send_dev[d].p, o_send_host[d].bytes);
            submit_wait(*c);
            bar.wait(P);
            mix_o(card);
            bar.wait(P);
        }

        // out_proj + residual
        gemm_cinfba(attn_o, w_o, proj_out, tpc, 8192, 5120, h.h_o);
        add_inplace(proj_out, hidden, size_t(tpc) * 5120);
        submit_wait(*c);

        // MLP
        rms_norm(hidden, w_post_norm, normed);
        submit_wait(*c);
        gemm_cinfba(normed, w_gu, gate_up, tpc, 5120, 51200, h.h_gu);
        k_silu.arg_ptr(0, gate_up.p);
        k_silu.arg_ptr(1, silu.p);
        k_silu.arg_u32(2, uint32_t(tpc));
        k_silu.arg_u32(3, 25600);
        launch(*c, k_silu, 25600, uint32_t(tpc));
        submit_wait(*c);
        gemm_cinfba(silu, w_down, mlp_out, tpc, 25600, 5120, h.h_down);
        add_inplace(mlp_out, hidden, size_t(tpc) * 5120);
        submit_wait(*c);

        if (has_vision && layer < 3) {
            // DeepStack is injected after language layers 0/1/2.
            k_addr.group_size(256, 1, 1);
            k_addr.arg_ptr(0, hidden.p);
            k_addr.arg_ptr(1, deep[layer].p);
            k_addr.arg_ptr(2, visual_pos.p);
            k_addr.arg_u32(3, uint32_t(tpc));
            k_addr.arg_u32(4, 5120);
            launch(*c, k_addr, 1, uint32_t(tpc));
            submit_wait(*c);
        }
        if (!debug_dir.empty()) {
            std::vector<uint16_t> tmp(size_t(tpc) * 5120);
            copy_d2h(*c, tmp.data(), hidden.p, tmp.size() * 2);
            submit_wait(*c);
            std::ofstream f(fmt("%s/c%d_l%d.bin", debug_dir.c_str(), card, layer + 1),
                            std::ios::binary);
            f.write(reinterpret_cast<const char *>(tmp.data()), tmp.size() * 2);
        }
    }
};

} // namespace

bool text_run(Ze &z, const std::string &ckpt_dir, const TextRunInput &in,
              TextRunOutput &out, std::string &err) {
    if (in.P < 1 || in.P > 8) { err = "text A supports P=1..8"; return false; }
    if (int(z.cards.size()) < in.P) { err = "requested more cards than devices"; return false; }
    if (in.n_tokens < 0 || in.layers < 1 || in.layers > kTextLayers) {
        err = "invalid token count or layer count";
        return false;
    }
    if (!in.embeds || !in.positions) { err = "missing embeds/positions"; return false; }
    if (in.has_vision && (!in.visual_pos || !in.deepstack)) {
        err = "vision conditioning requested without visual positions/deepstack";
        return false;
    }
    if (in.has_vision) {
        const size_t n_vis = (*in.deepstack)[0].size() / 5120;
        for (int i = 0; i < 3; ++i)
            if ((*in.deepstack)[i].size() != n_vis * 5120) {
                err = "deepstack streams must have the same [n_vis][5120] shape";
                return false;
            }
        for (int r = 0; r < in.n_tokens; ++r)
            if (in.visual_pos[r] >= int(n_vis)) {
                err = "visual position exceeds the supplied feature count";
                return false;
            }
    }
    Ckpt ck;
    if (!ck.open(ckpt_dir, err)) return false;
    if (!in.pkg) {
        err = "text_run requires a cinfba package";
        return false;
    }
    if (!in.pkg->verify(ck, err)) return false;

    const int S_pad = text_pad_rows(in.n_tokens, in.P);
    std::vector<GqaCardMap> maps(in.P);
    for (int c = 0; c < in.P; ++c)
        if (!gqa_build_card_map(in.P, c, maps[c])) {
            err = "cannot build GQA card map";
            return false;
        }
    if (!gqa_validate_card_maps(maps.data(), in.P, &err)) return false;

    std::vector<float> cos_full, sin_full;
    text_rope(in.positions, in.n_tokens, S_pad, cos_full, sin_full);

    std::vector<std::unique_ptr<QwenTextCard>> cards;
    cards.reserve(in.P);
    for (int c = 0; c < in.P; ++c) {
        cards.emplace_back(new QwenTextCard());
        cards.back()->init(z, z.cards[c], c, in, S_pad, maps, cos_full, sin_full);
    }
    std::vector<QwenTextCard *> raw(in.P);
    for (int c = 0; c < in.P; ++c) {
        raw[c] = cards[c].get();
        raw[c]->all = &raw;
    }

    for (int l = 0; l < in.layers; ++l) {
        TextLayerHost h;
        if (!load_text_layer(ck, l, *in.pkg, h, err)) return false;
        QwenBarrier bar;
        std::vector<std::thread> th;
        th.reserve(in.P);
        for (int c = 0; c < in.P; ++c)
            th.emplace_back([&, c]() { cards[c]->run_layer(h, bar, l); });
        for (auto &t : th) t.join();
    }

    out.pad_rows = S_pad;
    out.hidden.assign(size_t(S_pad) * 5120, 0);
    for (int c = 0; c < in.P; ++c) {
        copy_d2h(z.cards[c], out.hidden.data() + size_t(c) * (S_pad / in.P) * 5120,
                 cards[c]->hidden.p, size_t(S_pad / in.P) * 5120 * 2);
        submit_wait(z.cards[c]);
    }
    if (in.output_f32) {
        out.hidden_f32.resize(size_t(in.n_tokens) * kTextHidden);
        for (size_t i = 0; i < out.hidden_f32.size(); ++i)
            out.hidden_f32[i] = bf16_to_f32(out.hidden[i]);
    }
    for (auto &c : cards) c->destroy();
    return true;
}

} // namespace qwen3vl
