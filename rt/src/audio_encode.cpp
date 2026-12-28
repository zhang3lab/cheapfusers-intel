// audio_encode.cpp -- native MiniMax-H3 audio VAE encoder (TODO_20 P0-3).
//
// Conv1d trunk: im2col + oneDNN FP32 GEMM, exactly the primitive family used by
// the existing audio decoder, with the encoder's stride/dilation/padding.
// Snake1d is the DAC encoder activation.  The small `pre_block` (causal attention
// + GeGLU) and the 1x1 mean_proj run on the host in FP32: the audio VAE is a
// single-card/CPU operator and the causal attention is tiny compared with the
// conv trunk.  Only posterior mean is produced; MiniMax-H3 never samples audio.

#include "audio_encode.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "audio_weights.h"
#include "gemm.h"
#include "real_io.h"
#include "rt.h"

namespace audio {
namespace {

constexpr int kHop = 800;
constexpr int kRate[5] = {2, 4, 4, 5, 5};
constexpr int kDil[3] = {1, 3, 9};
constexpr int kTemporalChannels = 2048;
constexpr int kNumHeads = 8;
constexpr int kHeadDim = 256;
constexpr int kAttnOut = 32;
constexpr float kLayerNormEps = 1e-5f;

constexpr size_t kABudget = size_t(1) << 24;   // im2col scratch, floats (64 MiB)
constexpr size_t kCFloats = size_t(2) << 20;   // GEMM output scratch, floats

struct EncConv {
    int ci = 0, co = 0, k = 0, stride = 1, dil = 1, pad = 0;
    size_t woff = 0, boff = SIZE_MAX;   // arena of [co][ci*k] and [co]
    int K() const { return ci * k; }
};

struct EncSnake {
    int C = 0;
    size_t aoff = 0;                   // alpha [C]
};

struct EncResnet {
    EncSnake norm1, norm2;
    EncConv conv1, conv2;
};

struct EncBlock {
    EncResnet res[3];
    EncSnake pre_down;
    EncConv down;
};

struct PreBlockW {
    std::vector<float> norm1_w, norm1_b, norm3_w, norm3_b, norm2_w, norm2_b;
    std::vector<float> mlp_norm_w, mlp_norm_b;
    std::vector<float> qkv_w, qkv_b;
    std::vector<float> attn_proj_w, attn_proj_b;
    std::vector<float> proj_w, proj_b;
    std::vector<float> w0, w1, w2, b0, b1, b2;
    std::vector<float> mean_w, mean_b;
};

struct EncWeights {
    std::vector<float> arena;
    EncConv conv_in;
    EncBlock blocks[5];
    EncSnake final_snake;
    EncConv conv_out;
    PreBlockW pb;
};

// ---------------------------------------------------------------------------
// Checkpoint loader.  `weight_norm` is folded to the actual Conv1d weight:
// w[o] = g[o] * v[o] / ||v[o]||_2.  The arena stores each matrix as [co][ci*k]
// so it can be fed to GEMM with wlayout=1 (the raw checkpoint orientation).
// ---------------------------------------------------------------------------
struct Ldr {
    SafeTensors &st;
    std::string &err;

    bool get(const std::string &name, const std::vector<int64_t> &shape,
             std::vector<float> &out) {
        const StTensor *t = st.find(name);
        if (!t) {
            err = "missing audio encoder tensor " + name;
            return false;
        }
        if (t->shape != shape) {
            err = "audio encoder shape mismatch for " + name;
            return false;
        }
        std::string e;
        if (!st_to_f32(*t, out, e)) {
            err = name + ": " + e;
            return false;
        }
        return true;
    }
};

size_t arena_push(std::vector<float> &a, size_t n, bool zero = false) {
    const size_t off = a.size();
    a.resize(off + n);
    if (zero) std::fill(a.begin() + off, a.end(), 0.0f);
    return off;
}

bool load_conv_wn(Ldr &L, std::vector<float> &arena, const std::string &prefix,
                  int ci, int co, int k, int stride, int dil, int pad, EncConv &c,
                  std::string &err) {
    std::vector<float> v, g, b;
    if (!L.get(prefix + ".weight_v", {co, ci, k}, v) ||
        !L.get(prefix + ".weight_g", {co, 1, 1}, g) ||
        !L.get(prefix + ".bias", {co}, b))
        return false;
    c.ci = ci; c.co = co; c.k = k; c.stride = stride; c.dil = dil; c.pad = pad;
    const size_t K = size_t(ci) * k;
    c.woff = arena_push(arena, size_t(co) * K);
    for (int o = 0; o < co; ++o) {
        double sq = 0.0;
        for (size_t i = 0; i < K; ++i) {
            const double x = v[size_t(o) * K + i];
            sq += x * x;
        }
        const float scale = sq > 0.0 ? g[o] / float(std::sqrt(sq)) : 0.0f;
        for (size_t i = 0; i < K; ++i)
            arena[c.woff + size_t(o) * K + i] = v[size_t(o) * K + i] * scale;
    }
    c.boff = arena_push(arena, size_t(co));
    std::memcpy(arena.data() + c.boff, b.data(), size_t(co) * 4);
    (void)err;
    return true;
}

bool load_snake(Ldr &L, std::vector<float> &arena, const std::string &prefix, int C,
                EncSnake &s, std::string &err) {
    std::vector<float> a;
    if (!L.get(prefix + ".alpha", {1, C, 1}, a)) {
        err = L.err;
        return false;
    }
    s.C = C;
    s.aoff = arena_push(arena, size_t(C));
    std::memcpy(arena.data() + s.aoff, a.data(), size_t(C) * 4);
    return true;
}

bool load_preblock(Ldr &L, PreBlockW &p, std::string &err) {
    if (!L.get("pre_block.norm1.weight", {2048}, p.norm1_w) ||
        !L.get("pre_block.norm1.bias", {2048}, p.norm1_b) ||
        !L.get("pre_block.norm3.weight", {2048}, p.norm3_w) ||
        !L.get("pre_block.norm3.bias", {2048}, p.norm3_b) ||
        !L.get("pre_block.norm2.weight", {32}, p.norm2_w) ||
        !L.get("pre_block.norm2.bias", {32}, p.norm2_b) ||
        !L.get("pre_block.mlp.norm.weight", {32}, p.mlp_norm_w) ||
        !L.get("pre_block.mlp.norm.bias", {32}, p.mlp_norm_b) ||
        !L.get("pre_block.attn.qkv.weight", {6144, 2048}, p.qkv_w))
        return false;
    std::vector<float> qb, zk, vb;
    if (!L.get("pre_block.attn.q_bias", {2048}, qb) ||
        !L.get("pre_block.attn.zero_k_bias", {2048}, zk) ||
        !L.get("pre_block.attn.v_bias", {2048}, vb))
        return false;
    p.qkv_b.resize(6144);
    std::memcpy(p.qkv_b.data(), qb.data(), 2048 * 4);
    std::memcpy(p.qkv_b.data() + 2048, zk.data(), 2048 * 4);
    std::memcpy(p.qkv_b.data() + 4096, vb.data(), 2048 * 4);

    if (!L.get("pre_block.attn.proj.weight", {32, 32}, p.attn_proj_w) ||
        !L.get("pre_block.attn.proj.bias", {32}, p.attn_proj_b) ||
        !L.get("pre_block.proj.weight", {32, 2048}, p.proj_w) ||
        !L.get("pre_block.proj.bias", {32}, p.proj_b) ||
        !L.get("pre_block.mlp.w0.weight", {64, 32}, p.w0) ||
        !L.get("pre_block.mlp.w0.bias", {64}, p.b0) ||
        !L.get("pre_block.mlp.w1.weight", {64, 32}, p.w1) ||
        !L.get("pre_block.mlp.w1.bias", {64}, p.b1) ||
        !L.get("pre_block.mlp.w2.weight", {32, 64}, p.w2) ||
        !L.get("pre_block.mlp.w2.bias", {32}, p.b2) ||
        !L.get("mean_proj.weight", {32, 32, 1}, p.mean_w) ||
        !L.get("mean_proj.bias", {32}, p.mean_b))
        return false;
    (void)err;
    return true;
}

bool load_weights(const std::string &dir, EncWeights &w, std::string &err) {
    SafeTensors st;
    if (!st.open(dir + "/diffusion_pytorch_model.safetensors", err)) return false;
    Ldr L{st, err};
    w.arena.clear();
    if (!load_conv_wn(L, w.arena, "encoder.block.0", 1, 64, 7, 1, 1, 3, w.conv_in, err))
        return false;

    int C = 64;
    for (int s = 0; s < 5; ++s) {
        EncBlock &b = w.blocks[s];
        for (int r = 0; r < 3; ++r) {
            EncResnet &ru = b.res[r];
            const std::string base = fmt("encoder.block.%d.block.%d", s + 1, r);
            if (!load_snake(L, w.arena, base + ".block.0", C, ru.norm1, err) ||
                !load_conv_wn(L, w.arena, base + ".block.1", C, C, 7, 1, kDil[r],
                              3 * kDil[r], ru.conv1, err) ||
                !load_snake(L, w.arena, base + ".block.2", C, ru.norm2, err) ||
                !load_conv_wn(L, w.arena, base + ".block.3", C, C, 1, 1, 1, 0,
                              ru.conv2, err))
                return false;
        }
        const std::string base = fmt("encoder.block.%d.block", s + 1);
        if (!load_snake(L, w.arena, base + ".3", C, b.pre_down, err))
            return false;
        const int stride = kRate[s];
        const int pad = (stride + 1) / 2;
        if (!load_conv_wn(L, w.arena, base + ".4", C, 2 * C, 2 * stride, stride, 1,
                          pad, b.down, err))
            return false;
        C *= 2;
    }
    if (C != kTemporalChannels) {
        err = "audio encoder channel progression is not 2048";
        return false;
    }
    if (!load_snake(L, w.arena, "encoder.block.6", C, w.final_snake, err) ||
        !load_conv_wn(L, w.arena, "encoder.block.7", C, C, 3, 1, 1, 1, w.conv_out, err))
        return false;
    if (!load_preblock(L, w.pb, err)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// GPU conv trunk (one card).
// ---------------------------------------------------------------------------
struct Runner {
    Ze *ze = nullptr;
    Card *card = nullptr;
    Gemm *gemm = nullptr;
    const EncWeights *W = nullptr;
    Module mod;
    Kernel k_im2col, k_store, k_snake;
    Buf wdev, A, C, wav, h, t, u;
    int B = 0;
    double acc_conv = 0;

    ~Runner() { mod.destroy(); }

    bool init(Ze &z, Card &c, Gemm &g, const EncWeights &w, const std::string &kernels,
              int batch, int spad, std::string &err) {
        ze = &z; card = &c; gemm = &g; W = &w;
        {
            std::ifstream kf(kernels, std::ios::binary);
            if (!kf) {
                err = "audio encoder kernel binary not found: " + kernels;
                return false;
            }
        }
        mod.load(z, c.dev, kernels);
        k_im2col = Kernel{mod.kernel("aud_im2col_s")};
        k_store = Kernel{mod.kernel("aud_store")};
        k_snake = Kernel{mod.kernel("aud_snake1")};

        const size_t max_elems = size_t(batch) * 64 * size_t(spad);
        wdev.dev_alloc(z, c.dev, w.arena.size() * 4, "audio_enc_w");
        copy_h2d(c, wdev.p, w.arena.data(), w.arena.size() * 4);
        A.dev_alloc(z, c.dev, kABudget * 4, "audio_enc_a");
        C.dev_alloc(z, c.dev, kCFloats * 4, "audio_enc_c");
        wav.dev_alloc(z, c.dev, size_t(batch) * spad * 4, "audio_enc_in");
        h.dev_alloc(z, c.dev, max_elems * 4, "audio_enc_h");
        t.dev_alloc(z, c.dev, max_elems * 4, "audio_enc_t");
        u.dev_alloc(z, c.dev, max_elems * 4, "audio_enc_u");
        submit_wait(c);
        B = batch;
        return true;
    }

    bool conv(const EncConv &cv, const float *x, float *y, int L_in, bool add,
              int &L_out, std::string &err) {
        const int K = cv.K();
        L_out = (L_in + 2 * cv.pad - cv.dil * (cv.k - 1) - 1) / cv.stride + 1;
        if (L_out <= 0) {
            err = "audio encoder conv produced an empty output";
            return false;
        }
        const int M = B * L_out;
        const int co = cv.co;
        size_t cap = std::min(kABudget / size_t(K), kCFloats / size_t(co));
        if (cap < 1) {
            err = "audio encoder conv K/co exceeds the GEMM scratch";
            return false;
        }
        const int rows = int(std::min<size_t>(size_t(M), cap));
        for (int m0 = 0; m0 < M; m0 += rows) {
            const int nr = std::min(rows, M - m0);
            k_im2col.group_size(64);
            k_im2col.arg_ptr(0, A.p);
            k_im2col.arg_ptr(1, const_cast<float *>(x));
            k_im2col.arg_i32(2, m0);
            k_im2col.arg_i32(3, L_out);
            k_im2col.arg_i32(4, L_in);
            k_im2col.arg_i32(5, cv.ci);
            k_im2col.arg_i32(6, cv.k);
            k_im2col.arg_i32(7, cv.dil);
            k_im2col.arg_i32(8, cv.pad);
            k_im2col.arg_i32(9, cv.stride);
            launch(*card, k_im2col, uint32_t(((K + 3) / 4 + 63) / 64), uint32_t(nr));
            submit_wait(*card);

            float *wp = static_cast<float *>(wdev.p) + cv.woff;
            float *bp = cv.boff == SIZE_MAX ? nullptr
                                            : static_cast<float *>(wdev.p) + cv.boff;
            gemm->run_plain(A.p, wp, C.p, nr, K, co, 0, 0, 0, /*wlayout=*/1, bp);

            k_store.group_size(64);
            k_store.arg_ptr(0, y);
            k_store.arg_ptr(1, C.p);
            k_store.arg_i32(2, m0);
            k_store.arg_i32(3, L_out);
            k_store.arg_i32(4, co);
            k_store.arg_i32(5, L_out);
            k_store.arg_i32(6, 1);
            k_store.arg_i32(7, 0);
            k_store.arg_i32(8, add ? 1 : 0);
            k_store.arg_f32(9, 1.0f);
            k_store.arg_i32(10, 0);
            launch(*card, k_store, uint32_t(((co + 7) / 8 + 63) / 64), uint32_t(nr));
            submit_wait(*card);
        }
        return true;
    }

    bool snake(const EncSnake &s, const float *x, float *y, int L) {
        k_snake.group_size(64);
        k_snake.arg_ptr(0, y);
        k_snake.arg_ptr(1, const_cast<float *>(x));
        k_snake.arg_ptr(2, static_cast<float *>(wdev.p) + s.aoff);
        k_snake.arg_i32(3, s.C);
        k_snake.arg_i32(4, L);
        launch(*card, k_snake, uint32_t(((L + 3) / 4 + 63) / 64), uint32_t(B * s.C));
        submit_wait(*card);
        return true;
    }

    bool run(const float *host_padded, int spad, std::vector<float> &host_out,
             int &latent_frames, std::string &err) {
        const double t0 = now_ms();
        batch_reset(*card);
        copy_h2d(*card, wav.p, host_padded, size_t(B) * spad * 4);
        submit_wait(*card);

        int C = 64;
        int L = spad;
        int newL = 0;
        if (!conv(W->conv_in, static_cast<float *>(wav.p), static_cast<float *>(h.p),
                  L, false, newL, err))
            return false;
        L = newL;
        for (int s = 0; s < 5; ++s) {
            const EncBlock &b = W->blocks[s];
            for (int r = 0; r < 3; ++r) {
                const EncResnet &ru = b.res[r];
                if (!snake(ru.norm1, static_cast<float *>(h.p), static_cast<float *>(t.p), L))
                    return false;
                if (!conv(ru.conv1, static_cast<float *>(t.p), static_cast<float *>(u.p),
                          L, false, newL, err))
                    return false;
                // conv1 is length-preserving for this architecture
                if (newL != L) { err = "audio encoder residual conv changed length"; return false; }
                if (!snake(ru.norm2, static_cast<float *>(u.p), static_cast<float *>(t.p), L))
                    return false;
                if (!conv(ru.conv2, static_cast<float *>(t.p), static_cast<float *>(h.p),
                          L, true, newL, err))
                    return false;
                if (newL != L) { err = "audio encoder residual conv2 changed length"; return false; }
                C = ru.conv2.co;
            }
            if (!snake(b.pre_down, static_cast<float *>(h.p), static_cast<float *>(t.p), L))
                return false;
            if (!conv(b.down, static_cast<float *>(t.p), static_cast<float *>(h.p), L,
                      false, newL, err))
                return false;
            L = newL;
            C = b.down.co;
        }
        if (!snake(W->final_snake, static_cast<float *>(h.p), static_cast<float *>(t.p), L))
            return false;
        if (!conv(W->conv_out, static_cast<float *>(t.p), static_cast<float *>(h.p), L,
                  false, newL, err))
            return false;
        L = newL;
        if (C != kTemporalChannels) { err = "audio encoder channel count mismatch"; return false; }
        latent_frames = L;
        host_out.resize(size_t(B) * kTemporalChannels * L);
        batch_reset(*card);
        copy_d2h(*card, host_out.data(), h.p, host_out.size() * 4);
        submit_wait(*card);
        acc_conv += now_ms() - t0;
        return true;
    }
};

// ---------------------------------------------------------------------------
// Host pre_block (causal attention + GeGLU) and mean_proj.
// ---------------------------------------------------------------------------
int cpu_threads() {
    static int n = [] {
        unsigned h = std::thread::hardware_concurrency();
        if (!h) h = 1;
        return int(std::min<unsigned>(32u, h));
    }();
    return n;
}

// y[m][n] = sum_k x[m][k] * w[n][k] + b[n].
void linear_cpu(const float *x, const float *w, const float *b, float *y, int rows,
                int in, int out) {
    const int64_t work = int64_t(rows) * in * out;
    int nt = work > 64LL * 1000 * 1000 ? cpu_threads() : 1;
    nt = std::max(1, std::min(nt, rows));
    auto run_rows = [&](int r0, int r1) {
        constexpr int kBlock = 4;
        for (int rb = r0; rb < r1; rb += kBlock) {
            const int nr = std::min(kBlock, r1 - rb);
            float acc[kBlock];
            for (int o = 0; o < out; ++o) {
                for (int r = 0; r < nr; ++r) acc[r] = b ? b[o] : 0.0f;
                const float *wr = w + size_t(o) * in;
                for (int i = 0; i < in; ++i) {
                    const float wv = wr[i];
                    for (int r = 0; r < nr; ++r)
                        acc[r] += x[size_t(rb + r) * in + i] * wv;
                }
                for (int r = 0; r < nr; ++r)
                    y[size_t(rb + r) * out + o] = acc[r];
            }
        }
    };
    if (nt == 1) {
        run_rows(0, rows);
        return;
    }
    std::vector<std::thread> th;
    for (int t = 1; t < nt; ++t)
        th.emplace_back(run_rows, rows * t / nt, rows * (t + 1) / nt);
    run_rows(0, rows / nt);
    for (auto &z : th) z.join();
}

void layernorm_cpu(const float *x, const float *w, const float *b, float *y, int rows,
                   int d) {
    for (int r = 0; r < rows; ++r) {
        const float *xr = x + size_t(r) * d;
        float *yr = y + size_t(r) * d;
        float sum = 0.0f, sq = 0.0f;
        for (int i = 0; i < d; ++i) {
            const float v = xr[i];
            sum += v;
            sq += v * v;
        }
        const float mean = sum / float(d);
        const float var = std::max(0.0f, sq / float(d) - mean * mean);
        const float inv = 1.0f / std::sqrt(var + kLayerNormEps);
        for (int i = 0; i < d; ++i)
            yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
    }
}

// qkv is [B*T][6144] (Q|K|V, each 8x256).  Returns [B*T][32] after head mean,
// adaptive avg pool to 32, and the attn.proj linear.
void attention_proj_cpu(const float *qkv, const float *proj_w, const float *proj_b,
                        float *out, int B, int T) {
    constexpr int H = kNumHeads, D = kHeadDim, O = kAttnOut;
    const int rows = B * T;
    int nt = B * T > 16 ? cpu_threads() : 1;
    nt = std::max(1, std::min(nt, rows));
    std::atomic<int> next{0};
    const float scale = 1.0f / std::sqrt(float(D));
    auto worker = [&]() {
        std::vector<float> scores(T), head(D), mean_head(D), pooled(O);
        for (;;) {
            const int row = next.fetch_add(1);
            if (row >= rows) break;
            const int b = row / T, tt = row % T;
            std::fill(mean_head.begin(), mean_head.end(), 0.0f);
            for (int h = 0; h < H; ++h) {
                const float *q = qkv + size_t(row) * 6144 + h * D;
                float mx = -1e30f;
                for (int s = 0; s <= tt; ++s) {
                    const float *k = qkv + size_t(b * T + s) * 6144 + 2048 + h * D;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += q[d] * k[d];
                    scores[s] = dot * scale;
                    mx = std::max(mx, scores[s]);
                }
                float sum = 0.0f;
                for (int s = 0; s <= tt; ++s) {
                    scores[s] = std::exp(scores[s] - mx);
                    sum += scores[s];
                }
                const float inv = 1.0f / sum;
                std::fill(head.begin(), head.end(), 0.0f);
                for (int s = 0; s <= tt; ++s) {
                    const float p = scores[s] * inv;
                    const float *v = qkv + size_t(b * T + s) * 6144 + 4096 + h * D;
                    for (int d = 0; d < D; ++d) head[d] += p * v[d];
                }
                for (int d = 0; d < D; ++d) mean_head[d] += head[d];
            }
            const float invh = 1.0f / float(H);
            for (int d = 0; d < D; ++d) mean_head[d] *= invh;
            for (int o = 0; o < O; ++o) {
                const int s0 = int(std::floor(double(o) * D / O));
                const int s1 = int(std::ceil(double(o + 1) * D / O));
                float acc = 0.0f;
                for (int d = s0; d < s1; ++d) acc += mean_head[d];
                pooled[o] = acc / float(s1 - s0);
            }
            for (int o = 0; o < O; ++o) {
                float acc = proj_b[o];
                for (int i = 0; i < O; ++i) acc += proj_w[o * O + i] * pooled[i];
                out[size_t(row) * O + o] = acc;
            }
        }
    };
    std::vector<std::thread> th;
    for (int i = 1; i < nt; ++i) th.emplace_back(worker);
    worker();
    for (auto &x : th) x.join();
}

void gelu_mul_cpu(const float *a, const float *b, float *y, size_t n) {
    const float k = 0.7978845608028654f;
    for (size_t i = 0; i < n; ++i) {
        const float x = a[i];
        const float g = 0.5f * x * (1.0f + std::tanh(k * (x + 0.044715f * x * x * x)));
        y[i] = g * b[i];
    }
}

bool preblock_cpu(const PreBlockW &p, const float *encoder_out, int B, int T,
                  std::vector<float> &mean, std::vector<float> &rows, bool normalize,
                  std::string &err) {
    const int rows_n = B * T;
    std::vector<float> x(size_t(rows_n) * kTemporalChannels);
    // encoder_out is [B][2048][T]; pre_block wants [B][T][2048].
    for (int b = 0; b < B; ++b)
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < kTemporalChannels; ++c)
                x[(size_t(b) * T + t) * kTemporalChannels + c] =
                        encoder_out[(size_t(b) * kTemporalChannels + c) * T + t];

    std::vector<float> n1(size_t(rows_n) * 2048);
    layernorm_cpu(x.data(), p.norm1_w.data(), p.norm1_b.data(), n1.data(), rows_n, 2048);
    std::vector<float> qkv(size_t(rows_n) * 6144);
    linear_cpu(n1.data(), p.qkv_w.data(), p.qkv_b.data(), qkv.data(), rows_n, 2048, 6144);
    std::vector<float> attn(size_t(rows_n) * kAttnOut);
    attention_proj_cpu(qkv.data(), p.attn_proj_w.data(), p.attn_proj_b.data(), attn.data(),
                       B, T);
    std::vector<float>().swap(qkv);
    std::vector<float>().swap(n1);

    std::vector<float> n3(size_t(rows_n) * 2048);
    layernorm_cpu(x.data(), p.norm3_w.data(), p.norm3_b.data(), n3.data(), rows_n, 2048);
    std::vector<float> proj(size_t(rows_n) * kAttnOut);
    linear_cpu(n3.data(), p.proj_w.data(), p.proj_b.data(), proj.data(), rows_n, 2048, 32);
    std::vector<float>().swap(n3);
    std::vector<float> h32(size_t(rows_n) * kAttnOut);
    for (size_t i = 0; i < h32.size(); ++i) h32[i] = attn[i] + proj[i];
    std::vector<float>().swap(attn);
    std::vector<float>().swap(proj);

    std::vector<float> n2(size_t(rows_n) * kAttnOut);
    layernorm_cpu(h32.data(), p.norm2_w.data(), p.norm2_b.data(), n2.data(), rows_n, 32);
    // GeGluMlp has its own pre-norm after the outer norm2.
    std::vector<float> nmlp(size_t(rows_n) * kAttnOut);
    layernorm_cpu(n2.data(), p.mlp_norm_w.data(), p.mlp_norm_b.data(), nmlp.data(), rows_n, 32);
    std::vector<float> a0(size_t(rows_n) * 64), a1(size_t(rows_n) * 64);
    linear_cpu(nmlp.data(), p.w0.data(), p.b0.data(), a0.data(), rows_n, 32, 64);
    linear_cpu(nmlp.data(), p.w1.data(), p.b1.data(), a1.data(), rows_n, 32, 64);
    std::vector<float> g(size_t(rows_n) * 64);
    gelu_mul_cpu(a0.data(), a1.data(), g.data(), a0.size());
    std::vector<float> mlp(size_t(rows_n) * 32);
    linear_cpu(g.data(), p.w2.data(), p.b2.data(), mlp.data(), rows_n, 64, 32);
    for (size_t i = 0; i < h32.size(); ++i) h32[i] += mlp[i];
    std::vector<float>().swap(mlp);

    // mean_proj is a 1x1 Conv1d (32 -> 32) applied to [B][32][T].
    mean.assign(size_t(B) * 32 * T, 0.0f);
    for (int b = 0; b < B; ++b)
        for (int t = 0; t < T; ++t) {
            const float *src = h32.data() + (size_t(b) * T + t) * 32;
            for (int o = 0; o < 32; ++o) {
                float acc = p.mean_b[o];
                for (int i = 0; i < 32; ++i) acc += p.mean_w[o * 32 + i] * src[i];
                mean[(size_t(b) * 32 + o) * T + t] = acc;
            }
        }
    if (normalize) {
        rows.resize(size_t(rows_n) * 32);
        for (int b = 0; b < B; ++b)
            for (int t = 0; t < T; ++t)
                for (int o = 0; o < 32; ++o)
                    rows[(size_t(b) * T + t) * 32 + o] =
                            (mean[(size_t(b) * 32 + o) * T + t] - kLatMean[o]) / kLatStd[o];
    }
    (void)err;
    return true;
}

}  // namespace

bool encode_audio(Ze &ze, const std::string &audio_dir, const float *waveform,
                  int batch, int samples, const EncoderOptions &opt, EncoderOutput &out,
                  EncoderStats &st, std::string &err) {
    out = EncoderOutput{};
    st = EncoderStats{};
    err.clear();
    if (!waveform) { err = "encode_audio: null waveform"; return false; }
    if (batch < 1) { err = "encode_audio: batch must be >= 1"; return false; }
    if (samples < 1) { err = "encode_audio: samples must be >= 1"; return false; }
    if (ze.cards.empty()) { err = "encode_audio: no Level Zero cards"; return false; }
    if (opt.card < 0 || opt.card >= int(ze.cards.size())) {
        err = fmt("encode_audio: card %d is outside 0..%zu", opt.card, ze.cards.size());
        return false;
    }
    const int padded = ((samples + kHop - 1) / kHop) * kHop;
    st.samples = samples;
    st.padded_samples = padded;

    double t0 = now_ms();
    EncWeights W;
    if (!load_weights(audio_dir, W, err)) return false;
    st.weights_s = (now_ms() - t0) / 1000.0;

    t0 = now_ms();
    Gemm gemm;
    gemm.init(ze.cards[opt.card], ze.driver, ze.ctx);
    if (!gemm.enabled()) {
        err = "encode_audio: oneDNN ZE GEMM engine unavailable";
        return false;
    }
    Runner R;
    if (!R.init(ze, ze.cards[opt.card], gemm, W, opt.kernels, batch, padded, err))
        return false;
    st.init_s = (now_ms() - t0) / 1000.0;

    std::vector<float> host_pad(size_t(batch) * padded, 0.0f);
    for (int b = 0; b < batch; ++b)
        std::memcpy(host_pad.data() + size_t(b) * padded, waveform + size_t(b) * samples,
                    size_t(samples) * 4);
    std::vector<float> host_enc;
    int T = 0;
    t0 = now_ms();
    if (!R.run(host_pad.data(), padded, host_enc, T, err)) return false;
    st.conv_s = (now_ms() - t0) / 1000.0;
    if (T != padded / kHop) {
        err = fmt("encode_audio: latent length %d != padded_samples/hop %d", T, padded / kHop);
        return false;
    }
    if (opt.keep_trunk) out.trunk = host_enc;

    t0 = now_ms();
    if (!preblock_cpu(W.pb, host_enc.data(), batch, T, out.mean, out.rows,
                      opt.normalize_rows, err))
        return false;
    st.pre_s = (now_ms() - t0) / 1000.0;
    out.batch = batch;
    out.channels = 32;
    out.latent_frames = T;
    return true;
}

}  // namespace audio
