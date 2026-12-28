// audio_run.cpp -- the audio VAE decoder pipeline (see audio_run.h).
#include "audio_run.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "rt.h"

namespace audio {
namespace {

constexpr size_t kABudget = size_t(1) << 24;   // floats in the im2col chunk (64 MiB)
constexpr size_t kCFloats = size_t(2) << 20;   // GEMM output chunk
constexpr int kRatio = 2;                      // alias-free resampler ratio

}  // namespace

bool Runner::init(Ze &z, Card &c, Gemm &g, const std::string &audio_dir, const char *bins,
                  std::string &err, int lat_frames) {
    ze = &z;
    card = &c;
    gemm = &g;
    if (lat_frames < 1) die("audio: negative latent frame count");
    if (!W.load(audio_dir, err, lat_frames)) return false;
    // Size the stage and alias-free buffers from the actual latent count.  The
    // decoder output is lat_frames * 800 samples; earlier stages trade channels
    // for length, so take the max C*L over every stage.
    size_t work = size_t(nb) * size_t(kLatCh) * size_t(lat_frames);
    work = std::max(work, size_t(nb) * size_t(W.dec_in.co) * size_t(lat_frames));
    work = std::max(work, size_t(nb) * size_t(W.pre.co) * size_t(lat_frames));
    int ch = W.pre.co, len = lat_frames;
    for (int s = 0; s < kStages; ++s) {
        const ConvT &u = W.ups[s];
        const int Lout = (len - 1) * u.stride - 2 * u.pad + u.k;
        ch = u.co;
        len = Lout;
        work = std::max(work, size_t(nb) * size_t(ch) * size_t(len));
    }
    buf_floats = work;
    up_floats = 2 * work;
    wdev.dev_alloc(z, c.dev, W.arena.size() * 4, "audio_w");
    copy_h2d(c, wdev.p, W.arena.data(), W.arena.size() * 4);
    A.dev_alloc(z, c.dev, kABudget * 4, "audio_a");
    C.dev_alloc(z, c.dev, kCFloats * 4, "audio_c");
    up.dev_alloc(z, c.dev, up_floats * 4, "audio_up");
    for (auto &x : b) x.dev_alloc(z, c.dev, buf_floats * 4, "audio_stage");
    submit_wait(c);

    mod.load(z, c.dev, bins);
    k_im2col = Kernel{mod.kernel("aud_im2col")};
    k_store = Kernel{mod.kernel("aud_store")};
    k_snake = Kernel{mod.kernel("aud_snake")};
    k_ups = Kernel{mod.kernel("aud_upsample")};
    k_dn = Kernel{mod.kernel("aud_lowpass")};
    k_add = Kernel{mod.kernel("aud_add")};
    k_scale = Kernel{mod.kernel("aud_scale")};
    k_copy = Kernel{mod.kernel("aud_copy")};
    logf("audio: %.1f MiB weights, stage buffers %.1f MiB, alias-free scratch %.1f MiB",
         double(W.arena.size() * 4) / 1048576.0, double(buf_floats) * 4 * 7 / 1048576.0,
         double(up_floats) * 4 / 1048576.0);
    return true;
}

void Runner::copy(float *a, const float *bb, size_t n) {
    const double tm = now_ms();
    k_copy.group_size(64);
    k_copy.arg_ptr(0, a);
    k_copy.arg_ptr(1, const_cast<float *>(bb));
    k_copy.arg_u64(2, n);
    launch(*card, k_copy, uint32_t(((n + 3) / 4 + 63) / 64));
    submit_wait(*card);
    acc_misc += now_ms() - tm;
}

void Runner::add(float *a, const float *bb, size_t n, float scale_) {
    const double tm = now_ms();
    k_add.group_size(64);
    k_add.arg_ptr(0, a);
    k_add.arg_ptr(1, const_cast<float *>(bb));
    k_add.arg_u64(2, n);
    k_add.arg_f32(3, scale_);
    launch(*card, k_add, uint32_t(((n + 3) / 4 + 63) / 64));
    submit_wait(*card);
    acc_misc += now_ms() - tm;
}

void Runner::scale(float *a, size_t n, float s) {
    const double tm = now_ms();
    k_scale.group_size(64);
    k_scale.arg_ptr(0, a);
    k_scale.arg_u64(1, n);
    k_scale.arg_f32(2, s);
    launch(*card, k_scale, uint32_t(((n + 3) / 4 + 63) / 64));
    submit_wait(*card);
    acc_misc += now_ms() - tm;
}

void Runner::conv(const Conv &c, const float *x, float *y, int L_in, int rows_pb, int out_len,
                  bool add_, float scale_, bool clamp_) {
    const double tc = now_ms();
    const int M = nb * rows_pb;
    const int K = c.K();
    const int co = c.co;
    // both the im2col matrix and the GEMM output have to fit their scratch
    size_t cap = std::min(kABudget / size_t(K), kCFloats / size_t(co));
    const int rows = int(std::max<size_t>(1, std::min<size_t>(size_t(M), cap)));
    for (int m0 = 0; m0 < M; m0 += rows) {
        const int nr = std::min(rows, M - m0);
        k_im2col.group_size(64);
        k_im2col.arg_ptr(0, A.p);
        k_im2col.arg_ptr(1, const_cast<float *>(x));
        k_im2col.arg_i32(2, m0);
        k_im2col.arg_i32(3, rows_pb);
        k_im2col.arg_i32(4, L_in);
        k_im2col.arg_i32(5, c.ci);
        k_im2col.arg_i32(6, c.k);
        k_im2col.arg_i32(7, c.dil);
        k_im2col.arg_i32(8, c.pad);
        launch(*card, k_im2col, uint32_t(((K + 3) / 4 + 63) / 64), uint32_t(nr));
        submit_wait(*card);

        gemm->run_plain(A.p, wa(c.woff), C.p, nr, K, co, 0, 0, 0, 0,
                        c.boff == SIZE_MAX ? nullptr : wa(c.boff));

        k_store.group_size(64);
        k_store.arg_ptr(0, y);
        k_store.arg_ptr(1, C.p);
        k_store.arg_i32(2, m0);
        k_store.arg_i32(3, rows_pb);
        k_store.arg_i32(4, co);
        k_store.arg_i32(5, out_len);
        k_store.arg_i32(6, c.jstep);
        k_store.arg_i32(7, c.joff);
        k_store.arg_i32(8, add_ ? 1 : 0);
        k_store.arg_f32(9, scale_);
        k_store.arg_i32(10, clamp_ ? 1 : 0);
        launch(*card, k_store, uint32_t(((co + 7) / 8 + 63) / 64), uint32_t(nr));
        submit_wait(*card);
    }
    acc_conv += now_ms() - tc;
}

void Runner::snake(const Snake &S, float *x, int C, int L) {
    k_snake.group_size(64);
    k_snake.arg_ptr(0, x);
    k_snake.arg_ptr(1, wa(S.aoff));
    k_snake.arg_ptr(2, wa(S.boff));
    k_snake.arg_i32(3, C);
    k_snake.arg_i32(4, L);
    launch(*card, k_snake, uint32_t(((L + 3) / 4 + 63) / 64), uint32_t(nb * C));
    submit_wait(*card);
}

void Runner::alias_free(const Snake &S, const char *tag, const float *x, float *y, int C, int L) {
    const double ta = now_ms();
    int pad, pad_left, pad_right, dn_left;
    alias_free_geom(kRatio, kFilterTaps, pad, pad_left, pad_right, dn_left);
    const int L2 = kRatio * L;
    float *u = static_cast<float *>(up.p);
    if (size_t(nb) * C * L2 > up_floats) die("audio: alias-free scratch too small");

    k_ups.group_size(64);
    k_ups.arg_ptr(0, u);
    k_ups.arg_ptr(1, const_cast<float *>(x));
    k_ups.arg_ptr(2, wa(S.upoff));
    k_ups.arg_i32(3, C);
    k_ups.arg_i32(4, L);
    k_ups.arg_i32(5, kRatio);
    k_ups.arg_i32(6, kFilterTaps);
    k_ups.arg_i32(7, pad);
    k_ups.arg_i32(8, pad_left);
    double tt = now_ms();
    launch(*card, k_ups, uint32_t((L2 + 63) / 64), uint32_t(nb * C));
    submit_wait(*card);
    acc_up += now_ms() - tt;
    tt = now_ms();
    if (on_stage) {
        char t[200];
        std::snprintf(t, sizeof t, "%s.upsample", tag);
        on_stage(t, u, C, L2);
    }

    k_snake.group_size(64);
    k_snake.arg_ptr(0, u);
    k_snake.arg_ptr(1, wa(S.aoff));
    k_snake.arg_ptr(2, wa(S.boff));
    k_snake.arg_i32(3, C);
    k_snake.arg_i32(4, L2);
    launch(*card, k_snake, uint32_t(((L2 + 3) / 4 + 63) / 64), uint32_t(nb * C));
    submit_wait(*card);
    acc_snake += now_ms() - tt;
    tt = now_ms();
    if (on_stage) {
        char t[200];
        std::snprintf(t, sizeof t, "%s.act", tag);
        on_stage(t, u, C, L2);
    }

    k_dn.group_size(64);
    k_dn.arg_ptr(0, y);
    k_dn.arg_ptr(1, u);
    k_dn.arg_ptr(2, wa(S.dnoff));
    k_dn.arg_i32(3, L2);
    k_dn.arg_i32(4, L);
    k_dn.arg_i32(5, kRatio);
    k_dn.arg_i32(6, kFilterTaps);
    k_dn.arg_i32(7, dn_left);
    launch(*card, k_dn, uint32_t((L + 63) / 64), uint32_t(nb * C));
    submit_wait(*card);
    acc_dn += now_ms() - tt;
    if (on_stage) {
        char t[200];
        std::snprintf(t, sizeof t, "%s.downsample.lowpass", tag);
        on_stage(t, y, C, L);
    }
    acc_af += now_ms() - ta;
}

void Runner::decode(const float *lat, float *out) {
    const bool trace_conv = getenv("AUDIO_TRACE_CONV") != nullptr;
    // dec_in_proj (32 -> 2048, k=1)
    const int lat_frames = W.lat_frames;
    copy_h2d(*card, b[0].p, lat, size_t(nb) * kLatCh * lat_frames * 4);
    submit_wait(*card);
    conv(W.dec_in, static_cast<float *>(b[0].p), static_cast<float *>(b[1].p), lat_frames,
         lat_frames, lat_frames, false, 1.0f, false);
    if (on_stage) on_stage("dec_in_proj", static_cast<float *>(b[1].p), W.dec_in.co, lat_frames);

    // conv_pre (2048 -> 1024, k=7, pad 3)
    conv(W.pre, static_cast<float *>(b[1].p), static_cast<float *>(b[0].p), lat_frames, lat_frames,
         lat_frames, false, 1.0f, false);
    if (on_stage) on_stage("decoder.conv_pre", static_cast<float *>(b[0].p), W.pre.co, lat_frames);

    int C = W.pre.co, L = lat_frames;
    float *cur = static_cast<float *>(b[0].p);
    for (int s = 0; s < kStages; ++s) {
        const ConvT &u = W.ups[s];
        const int Lout = (L - 1) * u.stride - 2 * u.pad + u.k;
        for (const Conv &c : u.phase)
            conv(c, cur, static_cast<float *>(b[2].p), L, c.rows_pb, Lout, false, 1.0f, false);
        if (on_stage) {
            char t[96];
            std::snprintf(t, sizeof t, "decoder.ups.%d.0", s);
            on_stage(t, static_cast<float *>(b[2].p), u.co, Lout);
        }
        C = u.co;
        L = Lout;
        const size_t n = size_t(nb) * C * L;
        for (int bi = 0; bi < kBlocksPerStage; ++bi) {
            const int blk = s * kBlocksPerStage + bi;
            const Block &B = W.blocks[blk];
            copy(static_cast<float *>(b[3].p), static_cast<float *>(b[2].p), n);   // hidden = input
            for (int d = 0; d < 3; ++d) {
                char tag[200];
                std::snprintf(tag, sizeof tag, "decoder.resblocks.%d.activations.%d", blk, 2 * d);
                alias_free(B.act[2 * d], tag, static_cast<float *>(b[3].p),
                           static_cast<float *>(b[4].p), C, L);
                conv(B.conv1[d], static_cast<float *>(b[4].p), static_cast<float *>(b[5].p), L, L, L,
                     false, 1.0f, false);
                if (trace_conv && on_stage) {
                    char t[96];
                    std::snprintf(t, sizeof t, "decoder.resblocks.%d.convs1.%d", blk, d);
                    on_stage(t, static_cast<float *>(b[5].p), C, L);
                }
                // act2 is the full alias-free activation too (upsample -> SnakeBeta ->
                // downsample), not a bare SnakeBeta on the conv output
                {
                    char t2[200];
                    std::snprintf(t2, sizeof t2, "decoder.resblocks.%d.activations.%d", blk, 2 * d + 1);
                    alias_free(B.act[2 * d + 1], t2, static_cast<float *>(b[5].p),
                               static_cast<float *>(b[4].p), C, L);
                }
                conv(B.conv2[d], static_cast<float *>(b[4].p), static_cast<float *>(b[6].p), L, L, L,
                     false, 1.0f, false);
                if (trace_conv && on_stage) {
                    char t[96];
                    std::snprintf(t, sizeof t, "decoder.resblocks.%d.convs2.%d", blk, d);
                    on_stage(t, static_cast<float *>(b[6].p), C, L);
                }
                add(static_cast<float *>(b[3].p), static_cast<float *>(b[6].p), n, 1.0f);
            }
            if (on_stage) {
                char t[96];
                std::snprintf(t, sizeof t, "decoder.resblocks.%d", blk);
                on_stage(t, static_cast<float *>(b[3].p), C, L);
            }
            if (bi == 0)
                copy(static_cast<float *>(b[1].p), static_cast<float *>(b[3].p), n);
            else
                add(static_cast<float *>(b[1].p), static_cast<float *>(b[3].p), n, 1.0f);
        }
        scale(static_cast<float *>(b[1].p), n, 1.0f / float(kBlocksPerStage));
        cur = static_cast<float *>(b[1].p);
    }

    // activation_post + conv_post (-> [nb][1][256000], clamped to [-1, 1])
    alias_free(W.act_post, "decoder.activation_post", cur, static_cast<float *>(b[2].p), C, L);
    conv(W.post, static_cast<float *>(b[2].p), static_cast<float *>(b[3].p), L, L, L, false, 1.0f,
         true);
    if (on_stage) on_stage("decoder.conv_post", static_cast<float *>(b[3].p), 1, L);
    copy_d2h(*card, out, b[3].p, size_t(nb) * L * 4);
    submit_wait(*card);
}

void Runner::read(const float *dev, int C, int L, std::vector<float> &out) {
    out.resize(size_t(nb) * C * L);
    copy_d2h(*card, out.data(), const_cast<float *>(dev), out.size() * 4);
    submit_wait(*card);
}

}  // namespace audio
