// qwen3vl_vision.cpp -- native Qwen3-VL vision tower (BF16, tDP).
#include "qwen3vl_vision.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "attn.h"
#include "gemm.h"
#include "l0.h"
#include "qwen3vl_pkg.h"
#include "rt.h"

namespace qwen3vl {

namespace {

int next_pow2(int v) {
    int p = 1;
    while (p < v) p <<= 1;
    return p;
}

struct DLinear {
    Buf w, b;
};

struct DBlock {
    Buf n1w, n1b, n2w, n2b;
    DLinear qkv, proj, fc1, fc2;
};

struct DMerger {
    Buf nw, nb;
    DLinear fc1, fc2;
};

struct VisionBarrier {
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

struct VisionCard {
    Ze *z = nullptr;
    Card *c = nullptr;
    const VisionHostWeights *host = nullptr;
    Gemm gemm;
    Attn attn;
    Module mod_qwen, mod_vae, mod_pack;
    Kernel k_ln, k_gelu, k_geluex, k_add, k_rope72, k_unpack;
    Kernel k_pack_q, k_pack_k, k_pack_v, k_combine;

    DLinear patch;
    Buf pos_table;
    std::vector<DBlock> blocks;
    DMerger merger;
    std::array<DMerger, kVisionDeepstackCount> deep;

    Buf pix, x, norm, qkv, qk, v128, attn_o, proj_out, mlp_tmp, mlp_out;
    Buf merge_in, merge_fc1, merge_out, pos, cosv, sinv;
    Buf q_planes, k_planes, v_planes, o_planes, state, ml, den;

    int max_n = 0, max_rows = 0, max_blocks = 0, max_tpow = 0;
    std::string debug_dir;
    bool trace = false;
    // Optional single-layer probe: feed an HF [N,1152] BF16 hidden state into
    // layer `inject_layer` (0-based) and stop after that layer's output.
    std::string inject_path;
    int inject_layer = -1;

    void dump_buf(const VisionTask &tk, const char *tag, int l, const Buf &b) {
        if (debug_dir.empty()) return;
        std::vector<uint16_t> tmp(b.bytes / 2);
        copy_d2h(*c, tmp.data(), b.p, b.bytes);
        submit_wait(*c);
        const std::string path = fmt("%s/r%d_t%d_%s%d.bin", debug_dir.c_str(), tk.ref, tk.t,
                                     tag, l);
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char *>(tmp.data()), tmp.size() * 2);
    }

    void dump_hidden(const VisionTask &tk, int l, int N) {
        if (debug_dir.empty()) return;
        std::vector<uint16_t> tmp(size_t(N) * kVisionHidden);
        copy_d2h(*c, tmp.data(), x.p, tmp.size() * 2);
        submit_wait(*c);
        const std::string path = fmt("%s/r%d_t%d_l%d.bin", debug_dir.c_str(), tk.ref, tk.t, l);
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char *>(tmp.data()), tmp.size() * 2);
    }

    template <typename T>
    void upload(Buf &b, const std::vector<T> &h, const char *tag) {
        b.dev_alloc(*z, c->dev, h.size() * sizeof(T), tag);
        copy_h2d(*c, b.p, h.data(), h.size() * sizeof(T));
        submit_wait(*c);
    }
    void upload_raw(Buf &b, const void *data, size_t bytes, const char *tag) {
        b.dev_alloc(*z, c->dev, bytes, tag);
        copy_h2d(*c, b.p, data, bytes);
        submit_wait(*c);
    }

    void init(Ze &zz, Card &cc, const VisionHostWeights &hw,
              const std::string &attn_bins, const std::string &kernels, int max_n_) {
        z = &zz;
        c = &cc;
        host = &hw;
        max_n = max_n_;
        max_blocks = (max_n + 63) / 64;
        const int max_tiles = (max_n + 31) / 32;
        max_tpow = next_pow2(max_tiles);
        max_rows = std::max(max_blocks * 64, max_tiles * 32);
        if (const char *d = std::getenv("RT_QWEN_VISION_DEBUG")) debug_dir = d;
        if (const char *t = std::getenv("RT_QWEN_VISION_TRACE")) trace = std::atoi(t) != 0;
        if (const char *p = std::getenv("RT_QWEN_VISION_LAYER_IN")) inject_path = p;
        if (const char *l = std::getenv("RT_QWEN_VISION_LAYER")) {
            if (*l) {
                inject_layer = std::atoi(l) - 1;
                if (inject_layer < 0 || inject_layer >= kVisionLayers)
                    die("RT_QWEN_VISION_LAYER must be 1..%d", kVisionLayers);
            }
        }
        if (inject_path.empty() != (inject_layer < 0))
            die("RT_QWEN_VISION_LAYER_IN and RT_QWEN_VISION_LAYER must be set together");

        mod_qwen.load(*z, c->dev, kernels + "/qwen_dg2.bin");
        mod_vae.load(*z, c->dev, kernels + "/vae_dg2.bin");
        mod_pack.load(*z, c->dev, kernels + "/pack_dg2.bin");
        k_ln = Kernel{mod_qwen.kernel("qwen_layer_norm_bf16")};
        k_gelu = Kernel{mod_qwen.kernel("qwen_gelu_tanh_bf16")};
        k_geluex = Kernel{mod_qwen.kernel("qwen_gelu_exact_bf16")};
        k_add = Kernel{mod_qwen.kernel("qwen_add_bf16")};
        k_rope72 = Kernel{mod_qwen.kernel("qwen_vision_rope72_bf16")};
        k_unpack = Kernel{mod_qwen.kernel("qwen_vision_unpack_o_bf16")};
        k_pack_q = Kernel{mod_vae.kernel("vae_pack_q_all")};
        k_pack_k = Kernel{mod_vae.kernel("vae_pack_k_all")};
        k_pack_v = Kernel{mod_vae.kernel("vae_pack_v_all")};
        k_combine = Kernel{mod_vae.kernel("vae_combine_all")};
        gemm.init(*c, z->driver, z->ctx);
        gemm.set_weight_scale(1.0f);
        attn.load(*z, *c, attn_bins, Kernel{mod_pack.kernel("attn_combine")});

        upload_raw(patch.w, hw.patch_w, hw.pkg->vision_patch_bytes(), "vis_patch_w");
        upload(patch.b, hw.patch_b, "vis_patch_b");
        upload(pos_table, hw.pos_embed, "vis_pos");
        blocks.resize(hw.blocks.size());
        for (size_t i = 0; i < hw.blocks.size(); ++i) {
            const auto &s = hw.blocks[i];
            auto &d = blocks[i];
            upload(d.n1w, s.n1w, "vis_n1w");
            upload(d.n1b, s.n1b, "vis_n1b");
            upload(d.n2w, s.n2w, "vis_n2w");
            upload(d.n2b, s.n2b, "vis_n2b");
            upload_raw(d.qkv.w, s.qkv_w, hw.pkg->vision_block_bytes(int(i), 0), "vis_qkv_w");
            upload(d.qkv.b, s.qkv_b, "vis_qkv_b");
            upload_raw(d.proj.w, s.proj_w, hw.pkg->vision_block_bytes(int(i), 1), "vis_proj_w");
            upload(d.proj.b, s.proj_b, "vis_proj_b");
            upload_raw(d.fc1.w, s.fc1_w, hw.pkg->vision_block_bytes(int(i), 2), "vis_fc1_w");
            upload(d.fc1.b, s.fc1_b, "vis_fc1_b");
            upload_raw(d.fc2.w, s.fc2_w, hw.pkg->vision_block_bytes(int(i), 3), "vis_fc2_w");
            upload(d.fc2.b, s.fc2_b, "vis_fc2_b");
        }
        auto upload_merger = [&](DMerger &d, const VisionHostWeights::Merger &s, int which) {
            upload(d.nw, s.nw, "vis_mnw");
            upload(d.nb, s.nb, "vis_mnb");
            upload_raw(d.fc1.w, s.fc1_w, hw.pkg->vision_merger_bytes(which, 0), "vis_mfc1w");
            upload(d.fc1.b, s.fc1_b, "vis_mfc1b");
            upload_raw(d.fc2.w, s.fc2_w, hw.pkg->vision_merger_bytes(which, 1), "vis_mfc2w");
            upload(d.fc2.b, s.fc2_b, "vis_mfc2b");
        };
        upload_merger(merger, hw.merger, 0);
        for (int i = 0; i < kVisionDeepstackCount; ++i)
            upload_merger(deep[i], hw.deep[i], 1 + i);

        auto alloc = [&](Buf &b, size_t n, const char *tag) { b.dev_alloc(*z, c->dev, n, tag); };
        alloc(pix, size_t(max_n) * kVisionPatchIn * 2, "vis_pix");
        alloc(x, size_t(max_n) * kVisionHidden * 2, "vis_x");
        alloc(norm, size_t(max_n) * kVisionHidden * 2, "vis_norm");
        alloc(qkv, size_t(max_rows) * kVisionQkvOrig * 2, "vis_qkv");
        alloc(qk, size_t(max_rows) * 2 * 16 * 128 * 2, "vis_qk");
        alloc(v128, size_t(max_rows) * 16 * 128 * 2, "vis_v128");
        alloc(attn_o, size_t(max_n) * kVisionHidden * 2, "vis_attn_o");
        alloc(proj_out, size_t(max_n) * kVisionHidden * 2, "vis_proj_o");
        alloc(mlp_tmp, size_t(max_n) * kVisionIntermediate * 2, "vis_mlp_tmp");
        alloc(mlp_out, size_t(max_n) * kVisionHidden * 2, "vis_mlp_o");
        alloc(merge_in, size_t(max_n) * kVisionHidden * 2, "vis_merge_in");
        alloc(merge_fc1, size_t(max_n / 4) * 4608 * 2, "vis_merge_fc1");
        alloc(merge_out, size_t(max_n / 4) * kVisionOut * 2, "vis_merge_out");
        alloc(pos, size_t(max_n) * kVisionHidden * 2, "vis_pos_act");
        alloc(cosv, size_t(max_n) * 72 * 4, "vis_cos");
        alloc(sinv, size_t(max_n) * 72 * 4, "vis_sin");
        alloc(q_planes, size_t(max_blocks) * 16 * 4096 * 4, "vis_qp");
        alloc(k_planes, size_t(max_tpow) * 16 * 2048 * 4, "vis_kp");
        alloc(v_planes, size_t(max_tpow) * 16 * 2048 * 4, "vis_vp");
        alloc(o_planes, size_t(max_blocks) * 16 * 4096 * 4, "vis_op");
        alloc(state, size_t(max_blocks) * 16 * 32768, "vis_state");
        alloc(ml, size_t(max_blocks) * 16 * 1024, "vis_ml");
        alloc(den, size_t(max_blocks) * 16 * 256, "vis_den");
        submit_wait(*c);
    }

    void destroy() {
        attn.destroy();
        mod_qwen.destroy();
        mod_vae.destroy();
        mod_pack.destroy();
    }

    void layer_norm(const Buf &in, const Buf &w, const Buf &b, Buf &out, int rows, int d) {
        // The input was just written by a oneDNN GEMM and an in-place add.
        // The regular command list is in-order, but the oneDNN immediate list
        // and this batch list are separate; flush the input range so the
        // LayerNorm cannot read a stale cache line (the first differing stage
        // across processes).
        const size_t bytes = size_t(rows) * size_t(d) * 2;
        const void *range = in.p;
        zeCommandListAppendMemoryRangesBarrier(c->batch, 1, &bytes, &range, nullptr, 0,
                                               nullptr);
        k_ln.group_size(256);
        k_ln.arg_ptr(0, const_cast<void *>(in.p));
        k_ln.arg_ptr(1, const_cast<void *>(w.p));
        k_ln.arg_ptr(2, const_cast<void *>(b.p));
        k_ln.arg_ptr(3, out.p);
        k_ln.arg_u32(4, uint32_t(rows));
        k_ln.arg_u32(5, uint32_t(d));
        k_ln.arg_f32(6, 1e-6f);
        launch(*c, k_ln, uint32_t(rows));
    }

    void gemm_bf16(const Buf &a, const Buf &w, const Buf &bias, Buf &out, int M, int K, int N,
                   int h) {
        // C = A * W_cinfba + bias: the cinfba GEMM epilogue adds the bias through
        // oneDNN's binary post-op before the BF16 destination rounding (one less
        // rounding than the old GEMM -> k_bias kernel pair).
        gemm.run(const_cast<void *>(a.p), const_cast<void *>(w.p), out.p, M, K, N, 0, h,
                 const_cast<void *>(bias.p));
        // oneDNN writes out; the next custom consumer (GELU/add/LayerNorm/rope)
        // is on the batch list, so flush the output range before it.
        const size_t bytes = size_t(M) * size_t(N) * 2;
        const void *range = out.p;
        zeCommandListAppendMemoryRangesBarrier(c->batch, 1, &bytes, &range, nullptr, 0,
                                               nullptr);
        submit_wait(*c);
    }

    void run_merger(const VisionTask &tk, const DMerger &m, const Buf &normed, int n4,
                    int norm_d, Buf &tmp, Buf &out, int dbg_l) {
        gemm_bf16(normed, m.fc1.w, m.fc1.b, tmp, n4, norm_d, 4608, host->h_merger);
        dump_buf(tk, "mf1", dbg_l, tmp);
        const size_t nelem = size_t(n4) * 4608;
        k_geluex.arg_ptr(0, tmp.p);
        k_geluex.arg_ptr(1, tmp.p);
        k_geluex.arg_u64(2, nelem);
        launch(*c, k_geluex, uint32_t((nelem + 255) / 256) * 256);
        submit_wait(*c);
        dump_buf(tk, "mg", dbg_l, tmp);
        gemm_bf16(tmp, m.fc2.w, m.fc2.b, out, n4, 4608, kVisionOut, host->h_merger);
        dump_buf(tk, "mo", dbg_l, out);
    }

    void run_task(const VisionTask &tk, const std::vector<uint16_t> &pixels,
                  std::array<std::vector<uint16_t>, 4> &out) {
        const int N = tk.h * tk.w;
        const int n4 = N / 4;
        const int nblocks = (N + 63) / 64;
        const int ntiles = (N + 31) / 32;
        const int pad_keys = ntiles * 32 - N;
        const int q_words = nblocks * 4096;
        const int k_words = ntiles * 2048;
        const int q_head_words = max_blocks * 4096;
        const int kv_head_words = max_tpow * 2048;
        const size_t q_head_bytes = size_t(q_head_words) * 4;
        const size_t kv_head_bytes = size_t(kv_head_words) * 4;
        if (trace) std::fprintf(stderr, "[vision] task ref=%d t=%d N=%d\n", tk.ref, tk.t, N);

        // The H3 kernel may address within a power-of-two KV tile count, and the
        // upper D72->D128 dims are never written after the pack kernels.  Zero
        // every plane once per task.
        fill_zero(*c, qkv.p, qkv.bytes);
        fill_zero(*c, qk.p, qk.bytes);
        fill_zero(*c, v128.p, v128.bytes);
        fill_zero(*c, q_planes.p, q_planes.bytes);
        fill_zero(*c, k_planes.p, k_planes.bytes);
        fill_zero(*c, v_planes.p, v_planes.bytes);
        submit_wait(*c);
        if (trace) std::fprintf(stderr, "[vision]  zeroed\n");

        copy_h2d(*c, pix.p, pixels.data() + tk.pixel_row * kVisionPatchIn,
                 size_t(N) * kVisionPatchIn * 2);
        submit_wait(*c);
        if (trace) std::fprintf(stderr, "[vision]  pix copied\n");
        {
            auto pe = vision_pos_embed(host->pos_embed.data(), tk.h, tk.w);
            copy_h2d(*c, pos.p, pe.data(), pe.size() * 2);
            submit_wait(*c);
            if (trace) std::fprintf(stderr, "[vision]  pos copied\n");
            std::vector<float> cosv_h, sinv_h;
            vision_rope(tk.h, tk.w, cosv_h, sinv_h);
            copy_h2d(*c, cosv.p, cosv_h.data(), cosv_h.size() * 4);
            submit_wait(*c);
            if (trace) std::fprintf(stderr, "[vision]  cos copied\n");
            copy_h2d(*c, sinv.p, sinv_h.data(), sinv_h.size() * 4);
            submit_wait(*c);
            if (trace) std::fprintf(stderr, "[vision]  sin copied\n");
        }
        if (trace) std::fprintf(stderr, "[vision]  uploads done\n");

        const bool inject = inject_layer >= 0;
        if (!inject) {
            // patch embed + learned position embedding
            gemm_bf16(pix, patch.w, patch.b, x, N, kVisionPatchIn, kVisionHidden, host->h_patch);
            if (trace) std::fprintf(stderr, "[vision]  patch done\n");
            if (!debug_dir.empty()) {
                std::vector<uint16_t> tmp(size_t(N) * kVisionHidden);
                copy_d2h(*c, tmp.data(), x.p, tmp.size() * 2);
                submit_wait(*c);
                std::ofstream f(fmt("%s/r%d_t%d_patch.bin", debug_dir.c_str(), tk.ref, tk.t),
                                std::ios::binary);
                f.write(reinterpret_cast<const char *>(tmp.data()), tmp.size() * 2);
                copy_d2h(*c, tmp.data(), pos.p, tmp.size() * 2);
                submit_wait(*c);
                std::ofstream g(fmt("%s/r%d_t%d_pos.bin", debug_dir.c_str(), tk.ref, tk.t),
                                std::ios::binary);
                g.write(reinterpret_cast<const char *>(tmp.data()), tmp.size() * 2);
            }
            {
                const size_t nelem = size_t(N) * kVisionHidden;
                k_add.arg_ptr(0, x.p);
                k_add.arg_ptr(1, pos.p);
                k_add.arg_ptr(2, x.p);
                k_add.arg_u64(3, nelem);
                launch(*c, k_add, uint32_t((nelem + 255) / 256) * 256);
                submit_wait(*c);
            }
            dump_hidden(tk, 0, N);
        } else {
            // Single-layer probe: x = HF hidden state after `inject_layer` blocks.
            std::ifstream f(inject_path, std::ios::binary);
            if (!f) die("vision layer input %s: cannot open", inject_path.c_str());
            std::vector<uint16_t> h(size_t(N) * kVisionHidden);
            f.seekg(std::streamoff(tk.pixel_row) * std::streamoff(kVisionHidden) * 2);
            f.read(reinterpret_cast<char *>(h.data()), h.size() * 2);
            if (!f) die("vision layer input %s: short at pixel row %zu",
                        inject_path.c_str(), tk.pixel_row);
            copy_h2d(*c, x.p, h.data(), h.size() * 2);
            submit_wait(*c);
            if (trace) std::fprintf(stderr, "[vision]  injected HF hidden into L%d\n",
                                    inject_layer + 1);
        }

        if (trace) std::fprintf(stderr, "[vision]  layer loop\n");
        for (int l = (inject ? inject_layer : 0); l < kVisionLayers; ++l) {
            if (trace) std::fprintf(stderr, "[vision]  layer %d\n", l);
            auto &b = blocks[l];
            layer_norm(x, b.n1w, b.n1b, norm, N, kVisionHidden);
            submit_wait(*c);
            dump_buf(tk, "n", l + 1, norm);
            gemm_bf16(norm, b.qkv.w, b.qkv.b, qkv, N, kVisionHidden, kVisionQkvOrig, host->h_qkv);
            if (trace) std::fprintf(stderr, "[vision]   qkv done\n");
            dump_buf(tk, "qkv", l + 1, qkv);

            k_rope72.arg_ptr(0, qkv.p);
            k_rope72.arg_ptr(1, qk.p);
            k_rope72.arg_ptr(2, v128.p);
            k_rope72.arg_ptr(3, cosv.p);
            k_rope72.arg_ptr(4, sinv.p);
            k_rope72.arg_u32(5, uint32_t(N));
            launch(*c, k_rope72, uint32_t(size_t(N) * 48 * 128 / 256 + 1) * 256);
            submit_wait(*c);
            dump_buf(tk, "qk", l + 1, qk);

            {
            k_pack_q.group_size(256);
            k_pack_q.arg_ptr(0, qk.p);
            k_pack_q.arg_i32(1, 4096);
            k_pack_q.arg_i32(2, 0);
            k_pack_q.arg_ptr(3, q_planes.p);
            k_pack_q.arg_i32(4, q_head_words);
            k_pack_q.arg_u32(5, uint32_t(q_words));
            k_pack_q.arg_i32(6, 72);
            launch(*c, k_pack_q, uint32_t((q_words + 255) / 256), 16);

            k_pack_k.group_size(256);
            k_pack_k.arg_ptr(0, qk.p);
            k_pack_k.arg_i32(1, 4096);
            k_pack_k.arg_i32(2, 2048);
            k_pack_k.arg_ptr(3, k_planes.p);
            k_pack_k.arg_i32(4, kv_head_words);
            k_pack_k.arg_u32(5, uint32_t(k_words));
            k_pack_k.arg_i32(6, 72);
            launch(*c, k_pack_k, uint32_t((k_words + 255) / 256), 16);

            k_pack_v.group_size(256);
            k_pack_v.arg_ptr(0, v128.p);
            k_pack_v.arg_i32(1, 2048);
            k_pack_v.arg_i32(2, 0);
            k_pack_v.arg_ptr(3, v_planes.p);
            k_pack_v.arg_i32(4, kv_head_words);
            k_pack_v.arg_u32(5, uint32_t(k_words));
            k_pack_v.arg_i32(6, 72);
            launch(*c, k_pack_v, uint32_t((k_words + 255) / 256), 16);
            submit_wait(*c);
            if (trace) std::fprintf(stderr, "[vision]   packed\n");

            for (int h = 0; h < 16; ++h) {
                AttnHead ah;
                ah.q = reinterpret_cast<uint8_t *>(q_planes.p) + size_t(h) * q_head_bytes;
                ah.k = reinterpret_cast<uint8_t *>(k_planes.p) + size_t(h) * kv_head_bytes;
                ah.v = reinterpret_cast<uint8_t *>(v_planes.p) + size_t(h) * kv_head_bytes;
                ah.o = reinterpret_cast<uint8_t *>(o_planes.p) + size_t(h) * q_head_bytes;
                ah.state = reinterpret_cast<uint8_t *>(state.p) + size_t(h) * size_t(max_blocks) * 32768;
                ah.ml = reinterpret_cast<uint8_t *>(ml.p) + size_t(h) * size_t(max_blocks) * 1024;
                ah.den = reinterpret_cast<uint8_t *>(den.p) + size_t(h) * size_t(max_blocks) * 256;
                attn.split_partial(*c, ah, nblocks, ntiles, 0, 0, 0);
            }
            submit_wait(*c);
            if (trace) std::fprintf(stderr, "[vision]   partials done\n");

            k_combine.group_size(128);
            k_combine.arg_ptr(0, state.p);
            k_combine.arg_ptr(1, ml.p);
            k_combine.arg_ptr(2, den.p);
            k_combine.arg_ptr(3, o_planes.p);
            k_combine.arg_u32(4, uint32_t(nblocks));
            k_combine.arg_u32(5, 1);
            k_combine.arg_u32(6, uint32_t(pad_keys));
            k_combine.arg_i32(7, max_blocks * 8192);
            k_combine.arg_i32(8, max_blocks * 256);
            k_combine.arg_i32(9, max_blocks * 64);
            k_combine.arg_i32(10, max_blocks * 64 * 128);
            launch(*c, k_combine, uint32_t(nblocks), 16);
            submit_wait(*c);
            if (trace) std::fprintf(stderr, "[vision]   combine done\n");

            {
                const size_t items = size_t(N) * 16 * 9;
                k_unpack.arg_ptr(0, o_planes.p);
                k_unpack.arg_ptr(1, attn_o.p);
                k_unpack.arg_u32(2, uint32_t(max_blocks * 64));
                k_unpack.arg_u32(3, 16);
                k_unpack.arg_u32(4, uint32_t(N));
                launch(*c, k_unpack, uint32_t((items + 255) / 256) * 256);
                submit_wait(*c);
                if (trace) std::fprintf(stderr, "[vision]   unpack done\n");
                dump_buf(tk, "a", l + 1, attn_o);
            }

            }

            // proj + residual
            gemm_bf16(attn_o, b.proj.w, b.proj.b, proj_out, N, kVisionHidden, kVisionHidden, host->h_proj);
            dump_buf(tk, "p", l + 1, proj_out);
            {
                const size_t nelem = size_t(N) * kVisionHidden;
                k_add.arg_ptr(0, x.p);
                k_add.arg_ptr(1, proj_out.p);
                k_add.arg_ptr(2, x.p);
                k_add.arg_u64(3, nelem);
                launch(*c, k_add, uint32_t((nelem + 255) / 256) * 256);
                submit_wait(*c);
            }
            dump_buf(tk, "r", l + 1, x);
            // MLP
            layer_norm(x, b.n2w, b.n2b, norm, N, kVisionHidden);
            submit_wait(*c);
            dump_buf(tk, "nn", l + 1, norm);
            gemm_bf16(norm, b.fc1.w, b.fc1.b, mlp_tmp, N, kVisionHidden, kVisionIntermediate, host->h_fc1);
            dump_buf(tk, "f1", l + 1, mlp_tmp);
            {
                const size_t nelem = size_t(N) * kVisionIntermediate;
                k_gelu.arg_ptr(0, mlp_tmp.p);
                k_gelu.arg_ptr(1, mlp_tmp.p);
                k_gelu.arg_u64(2, nelem);
                launch(*c, k_gelu, uint32_t((nelem + 255) / 256) * 256);
                submit_wait(*c);
            }
            dump_buf(tk, "g", l + 1, mlp_tmp);
            gemm_bf16(mlp_tmp, b.fc2.w, b.fc2.b, mlp_out, N, kVisionIntermediate, kVisionHidden, host->h_fc2);
            dump_buf(tk, "m", l + 1, mlp_out);
            {
                const size_t nelem = size_t(N) * kVisionHidden;
                k_add.arg_ptr(0, x.p);
                k_add.arg_ptr(1, mlp_out.p);
                k_add.arg_ptr(2, x.p);
                k_add.arg_u64(3, nelem);
                launch(*c, k_add, uint32_t((nelem + 255) / 256) * 256);
                submit_wait(*c);
            }

            // deepstack extraction after blocks 8/16/24 (post-shuffle norm)
            for (int di = 0; di < kVisionDeepstackCount; ++di) {
                if (l != kVisionDeepstack[di]) continue;
                layer_norm(x, deep[di].nw, deep[di].nb, merge_in, n4, 4608);
                submit_wait(*c);
                dump_buf(tk, "mn", l + 1, merge_in);
                run_merger(tk, deep[di], merge_in, n4, 4608, merge_fc1, merge_out, l + 1);
                copy_d2h(*c, out[di + 1].data() + tk.token_row * kVisionOut,
                         merge_out.p, size_t(n4) * kVisionOut * 2);
                submit_wait(*c);
            }
            dump_hidden(tk, l + 1, N);
            if (inject) return;
        }

        // pooler merger (pre-shuffle norm)
        layer_norm(x, merger.nw, merger.nb, merge_in, N, kVisionHidden);
        submit_wait(*c);
        dump_buf(tk, "mn", 28, merge_in);
        run_merger(tk, merger, merge_in, n4, 4608, merge_fc1, merge_out, 28);
        copy_d2h(*c, out[0].data() + tk.token_row * kVisionOut,
                 merge_out.p, size_t(n4) * kVisionOut * 2);
        submit_wait(*c);
    }
};

} // namespace

bool load_vision_weights(Ckpt &ck, const QwenPkg &pkg, VisionHostWeights &w, std::string &err) {
    if (!pkg.verify(ck, err)) return false;
    w.pkg = &pkg;
    w.patch_w = pkg.vision_patch();
    if (!w.patch_w) { err = "package has no vision patch stream"; return false; }
    if (!get_bf16(ck, "model.visual.patch_embed.proj.bias", w.patch_b, err)) return false;
    if (!get_bf16(ck, "model.visual.pos_embed.weight", w.pos_embed, err)) return false;
    if (w.patch_b.size() != size_t(kVisionHidden)) {
        err = "unexpected vision patch_embed bias shape";
        return false;
    }
    if (w.pos_embed.size() != size_t(kVisionPosTable) * kVisionHidden) {
        err = "unexpected vision pos_embed shape";
        return false;
    }
    w.blocks.resize(kVisionLayers);
    for (int i = 0; i < kVisionLayers; ++i) {
        auto &b = w.blocks[i];
        const auto pre = fmt("model.visual.blocks.%d.", i);
        if (!get_bf16(ck, pre + "norm1.weight", b.n1w, err)) return false;
        if (!get_bf16(ck, pre + "norm1.bias", b.n1b, err)) return false;
        if (!get_bf16(ck, pre + "norm2.weight", b.n2w, err)) return false;
        if (!get_bf16(ck, pre + "norm2.bias", b.n2b, err)) return false;
        if (!get_bf16(ck, pre + "attn.qkv.bias", b.qkv_b, err)) return false;
        if (b.qkv_b.size() != size_t(kVisionQkvOrig)) {
            err = "unexpected vision qkv bias shape at layer " + std::to_string(i);
            return false;
        }
        if (!get_bf16(ck, pre + "attn.proj.bias", b.proj_b, err)) return false;
        if (!get_bf16(ck, pre + "mlp.linear_fc1.bias", b.fc1_b, err)) return false;
        if (b.fc1_b.size() != size_t(kVisionIntermediate)) {
            err = "unexpected vision fc1 bias shape at layer " + std::to_string(i);
            return false;
        }
        if (!get_bf16(ck, pre + "mlp.linear_fc2.bias", b.fc2_b, err)) return false;
        if (b.fc2_b.size() != size_t(kVisionHidden)) {
            err = "unexpected vision fc2 bias shape at layer " + std::to_string(i);
            return false;
        }
        b.qkv_w = pkg.vision_block(i, 0);
        b.proj_w = pkg.vision_block(i, 1);
        b.fc1_w = pkg.vision_block(i, 2);
        b.fc2_w = pkg.vision_block(i, 3);
        if (!b.qkv_w || !b.proj_w || !b.fc1_w || !b.fc2_w) {
            err = "package is missing a vision block stream";
            return false;
        }
    }
    auto load_merger = [&](VisionHostWeights::Merger &m, const std::string &pre, int which) -> bool {
        if (!get_bf16(ck, pre + "norm.weight", m.nw, err)) return false;
        if (!get_bf16(ck, pre + "norm.bias", m.nb, err)) return false;
        if (!get_bf16(ck, pre + "linear_fc1.bias", m.fc1_b, err)) return false;
        if (!get_bf16(ck, pre + "linear_fc2.bias", m.fc2_b, err)) return false;
        m.fc1_w = pkg.vision_merger(which, 0);
        m.fc2_w = pkg.vision_merger(which, 1);
        if (!m.fc1_w || !m.fc2_w) {
            err = "package is missing a vision merger stream";
            return false;
        }
        return true;
    };
    if (!load_merger(w.merger, "model.visual.merger.", 0)) return false;
    for (int i = 0; i < kVisionDeepstackCount; ++i)
        if (!load_merger(w.deep[i], fmt("model.visual.deepstack_merger_list.%d.", i), 1 + i))
            return false;
    w.h_patch = pkg.h_vision(0);
    w.h_qkv = pkg.h_vision(1);
    w.h_proj = pkg.h_vision(2);
    w.h_fc1 = pkg.h_vision(3);
    w.h_fc2 = pkg.h_vision(4);
    w.h_merger = pkg.h_vision(5);
    return true;
}

bool vision_run(Ze &z, int P, const VisionHostWeights &w,
                const std::vector<uint16_t> &pixels,
                const std::vector<std::array<int, 3>> &grids,
                const std::string &attn_bins, const std::string &kernels,
                VisionOutput &out, std::string &err) {
    if (!w.pkg) {
        err = "vision_run requires a cinfba package loaded by load_vision_weights";
        return false;
    }
    if (P < 1 || P > 8) {
        err = "vision tDP supports P=1..8";
        return false;
    }
    if (int(z.cards.size()) < P) {
        err = "requested more cards than Level Zero devices";
        return false;
    }
    size_t total_tokens = 0;
    auto tasks = vision_tasks(grids, total_tokens);
    out.n_tokens = int(total_tokens);
    for (auto &s : out.streams) s.assign(total_tokens * kVisionOut, 0);
    if (tasks.empty()) return true;

    size_t total_pixels = 0;
    for (const auto &g : grids) total_pixels += size_t(g[0]) * size_t(g[1]) * size_t(g[2]);
    if (pixels.size() < total_pixels * kVisionPatchIn) {
        err = "pixel_values buffer is smaller than sum(t*h*w)*1536";
        return false;
    }
    int max_n = 0;
    for (const auto &t : tasks) max_n = std::max(max_n, t.h * t.w);

    // LPT by estimated per-task work, as in RESEARCH_vision_temporal_dp.md.
    std::vector<int> order(tasks.size());
    std::vector<double> cost(tasks.size());
    for (size_t i = 0; i < tasks.size(); ++i) {
        order[i] = int(i);
        const double N = double(tasks[i].h) * tasks[i].w;
        cost[i] = 27.0 * N * (30.449664e6 + 4.0 * N * 1152.0);
    }
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return cost[a] > cost[b]; });
    std::vector<double> load(P, 0.0);
    std::vector<std::vector<int>> assign(P);
    for (int ti : order) {
        int best = 0;
        for (int c = 1; c < P; ++c) if (load[c] < load[best]) best = c;
        assign[best].push_back(ti);
        load[best] += cost[ti];
    }

    // Module loads and oneDNN engine setup are serialised, and every card is
    // initialised on the same worker thread that will run its tower (the
    // original concurrent-init version produced a device-lost/NaN tDP run).
    std::mutex init_mu;
    VisionBarrier bar;
    std::atomic<bool> failed{false};
    std::mutex mu;
    std::string first_err;
    std::vector<std::thread> th;
    th.reserve(P);
    for (int card = 0; card < P; ++card) {
        th.emplace_back([&, card]() {
            try {
                VisionCard vc;
                {
                    std::lock_guard<std::mutex> l(init_mu);
                    vc.init(z, z.cards[card], w, attn_bins, kernels, max_n);
                }
                bar.wait(P);
                for (int ti : assign[card])
                    vc.run_task(tasks[ti], pixels, out.streams);
                // Keep every card's modules/buffers alive until every rank has
                // finished; tearing down an idle card while another rank is
                // still executing corrupts the active run.
                bar.wait(P);
                vc.destroy();
            } catch (const std::exception &e) {
                std::lock_guard<std::mutex> l(mu);
                if (!failed.exchange(true)) first_err = e.what();
            }
        });
    }
    for (auto &t : th) t.join();
    if (failed) {
        err = "vision run failed: " + first_err;
        return false;
    }
    return true;
}

} // namespace qwen3vl
