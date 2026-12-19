// audio_weights.cpp -- the audio VAE decoder's f32 weight arena (see audio_weights.h).
#include "audio_weights.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "real_io.h"
#include "rt.h"

namespace audio {
namespace {

struct Ldr {
    SafeTensors st;
    std::string err;

    bool get(const std::string &name, std::vector<float> &out) {
        const StTensor *t = st.find(name);
        if (!t) {
            err = "missing tensor " + name;
            return false;
        }
        return st_to_f32(*t, out, err);
    }
    bool need(const std::string &name, std::vector<float> &out) {
        if (!get(name, out)) die("audio weights: %s", err.c_str());
        return true;
    }
};

float row_norm(const float *v, size_t n) {
    double s = 0;
    for (size_t i = 0; i < n; ++i) s += double(v[i]) * double(v[i]);
    return float(std::sqrt(s));
}

}  // namespace

const float kLatMean[kLatCh] = {
    -0.0202116875f, 0.387646648f, -0.043982798f, -0.285915149f, 0.0817968621f, -0.357826414f,
    0.04062381f, -0.015525345f, -0.223362482f, 0.182100684f, 0.294177878f, -0.079011676f,
    -0.0568150728f, -0.369902822f, -0.316163156f, 0.590595138f, -0.0521395681f, 0.0136731603f,
    -0.0369164786f, 0.0973266065f, -0.339466233f, -0.306856775f, -0.245045989f, -0.0346985245f,
    0.0286803218f, -0.212177793f, -0.167826317f, 0.322128789f, -0.122305585f, 0.435660493f,
    -0.0502599202f, 0.397925838f};
const float kLatStd[kLatCh] = {
    1.68955242f, 2.76263727f, 1.79453443f, 1.68016818f, 1.63902265f, 2.77882983f, 1.76590901f,
    1.61997576f, 2.63365256f, 1.85393567f, 2.50564979f, 1.81101924f, 1.95796578f, 1.66854982f,
    1.49224693f, 3.2986702f, 1.94918045f, 1.87200033f, 1.83340801f, 1.64880704f, 1.61769577f,
    1.91314492f, 1.56952454f, 1.69436599f, 1.83184208f, 1.55406374f, 1.93449303f, 1.59919822f,
    1.71804599f, 1.63072192f, 1.86612261f, 1.56137682f};

void latents_from_rows(const float *rows, float *lat, int lat_frames) {
    // rows[c * lat_frames + t][ch] with c the stereo channel; lat[b][ch][t]
    for (int b = 0; b < kAudioCh; ++b)
        for (int t = 0; t < lat_frames; ++t)
            for (int ch = 0; ch < kLatCh; ++ch)
                lat[(size_t(b) * kLatCh + ch) * lat_frames + t] =
                        rows[(size_t(b) * lat_frames + t) * kLatCh + ch] * kLatStd[ch] +
                        kLatMean[ch];
}

void alias_free_geom(int ratio, int ksize, int &pad, int &pad_left, int &pad_right, int &dn_left) {
    const bool even = (ksize % 2) == 0;
    pad = ksize / ratio - 1;
    pad_left = pad * ratio + (ksize - ratio) / 2;
    pad_right = pad * ratio + (ksize - ratio + 1) / 2;
    dn_left = ksize / 2 - (even ? 1 : 0);
}

bool Weights::load(const std::string &dir, std::string &err, int lat_frames_) {
    lat_frames = lat_frames_;
    Ldr L;
    if (!L.st.open(dir + "/diffusion_pytorch_model.safetensors", err)) return false;
    arena.clear();
    arena.reserve(size_t(400) << 20);

    auto push = [&](size_t n) {
        const size_t off = arena.size();
        arena.resize(off + n, 0.0f);
        return off;
    };
    auto put = [&](size_t off, const void *src, size_t nfloats) {
        std::memcpy(&arena[off], src, nfloats * 4);
    };
    // One GEMM matrix into the arena.  `v` is the *unfolded* checkpoint tensor:
    // [co][ci][k] for a Conv1d, [ci][co][k] for a ConvTranspose1d.  `g` is the
    // weight_norm magnitude (null when the tensor is a plain weight).
    auto add_matrix = [&](const std::vector<float> &v, const std::vector<float> *g, int ci, int co,
                          int k, bool convt, int phase, int stride, int kp, Conv &c) {
        const size_t off = push(size_t(ci) * kp * co);
        if (convt) {
            std::vector<float> scale(size_t(ci), 1.0f);
            for (int i = 0; i < ci; ++i) {
                const float nrm = row_norm(&v[size_t(i) * co * k], size_t(co) * k);
                scale[i] = g ? (*g)[i] / (nrm > 0 ? nrm : 1.0f) : 1.0f;
            }
            for (int i = 0; i < ci; ++i)
                for (int j = 0; j < kp; ++j) {
                    const int tap = phase + (kp - 1 - j) * stride;
                    for (int o = 0; o < co; ++o)
                        arena[off + (size_t(i) * kp + j) * co + o] =
                                v[(size_t(i) * co + o) * k + tap] * scale[i];
                }
        } else {
            std::vector<float> scale(size_t(co), 1.0f);
            for (int o = 0; o < co; ++o) {
                const float nrm = row_norm(&v[size_t(o) * ci * k], size_t(ci) * k);
                scale[o] = g ? (*g)[o] / (nrm > 0 ? nrm : 1.0f) : 1.0f;
            }
            for (int i = 0; i < ci; ++i)
                for (int j = 0; j < k; ++j)
                    for (int o = 0; o < co; ++o)
                        arena[off + (size_t(i) * k + j) * co + o] =
                                v[(size_t(o) * ci + i) * k + j] * scale[o];
        }
        c.woff = off;
    };

    // ---- dec_in_proj: Conv1d(32 -> 2048, k=1), plain weights ----
    {
        std::vector<float> v, b;
        L.need("dec_in_proj.weight", v);
        L.need("dec_in_proj.bias", b);
        Conv &c = dec_in;
        c.ci = kLatCh;
        c.co = C0 * 2;
        c.k = 1;
        c.dil = 1;
        c.pad = 0;
        add_matrix(v, nullptr, c.ci, c.co, 1, false, 0, 1, 1, c);
        c.boff = push(size_t(c.co));
        put(c.boff, b.data(), size_t(c.co));
    }
    // ---- conv_pre: Conv1d(2048 -> 1024, k=7, pad 3) ----
    {
        std::vector<float> v, g, b;
        L.need("decoder.conv_pre.weight_v", v);
        L.need("decoder.conv_pre.weight_g", g);
        L.need("decoder.conv_pre.bias", b);
        Conv &c = pre;
        c.ci = C0 * 2;
        c.co = C0;
        c.k = 7;
        c.pad = 3;
        add_matrix(v, &g, c.ci, c.co, c.k, false, 0, 1, c.k, c);
        c.boff = push(size_t(c.co));
        put(c.boff, b.data(), size_t(c.co));
    }

    // ---- 7 upsamplers: ConvTranspose1d, one Conv per output phase ----
    static const int kRate[kStages] = {5, 5, 2, 2, 2, 2, 2};
    static const int kUpK[kStages] = {9, 9, 4, 4, 4, 4, 4};
    int Cin = C0, Lin = lat_frames;
    for (int s = 0; s < kStages; ++s) {
        const int co = Cin / 2, k = kUpK[s], r = kRate[s], pp = (k - r) / 2;
        const int Lout = (Lin - 1) * r - 2 * pp + k;
        const std::string base = "decoder.ups." + std::to_string(s) + ".0";
        std::vector<float> v, g, b;
        L.need(base + ".weight_v", v);
        L.need(base + ".weight_g", g);
        L.need(base + ".bias", b);
        ConvT &t = ups[s];
        t.ci = Cin;
        t.co = co;
        t.k = k;
        t.stride = r;
        t.pad = pp;
        t.phase.resize(size_t(r));
        for (int p = 0; p < r; ++p) {
            const int kp = (k - 1 - p) / r + 1;
            const int t0 = (p < pp) ? 1 : 0;
            const int tlast = (Lout - 1 - p + pp) / r;
            if (tlast + 1 - t0 <= 0) die("audio: convT phase %d of stage %d is empty", p, s);
            Conv &c = t.phase[size_t(p)];
            c.ci = Cin;
            c.co = co;
            c.k = kp;
            c.dil = 1;
            // im2col reads x[t + j - pad] with t the *local* phase position, while
            // the phase starts at absolute position t0: fold t0 into the padding.
            c.pad = kp - 1 - t0;
            c.jstep = r;
            c.joff = p - pp + r * t0;
            c.rows_pb = tlast + 1 - t0;
            add_matrix(v, &g, Cin, co, k, true, p, r, kp, c);
            c.boff = push(size_t(co));
            put(c.boff, b.data(), size_t(co));
        }
        Cin = co;
        Lin = Lout;
    }
    if (Lin != lat_frames * 800)
        die("audio: decoder produced %d samples, expected %d for %d latents", Lin,
            lat_frames * 800, lat_frames);
    if (Lin > kAudioLen) die("audio: %d samples exceed the %d-sample stage buffers", Lin, kAudioLen);
    audio_len = Lin;

    // ---- 21 AMPBlocks ----
    for (int s = 0; s < kStages; ++s) {
        const int C = C0 >> (s + 1);
        for (int bi = 0; bi < kBlocksPerStage; ++bi) {
            const int blk = s * kBlocksPerStage + bi;
            const int k = kResTaps[bi];
            Block &B = blocks[blk];
            const std::string pb = "decoder.resblocks." + std::to_string(blk);
            for (int d = 0; d < 3; ++d) {
                for (int which = 0; which < 2; ++which) {
                    const std::string p = pb + (which ? ".convs2." : ".convs1.") + std::to_string(d);
                    std::vector<float> v, g, b;
                    L.need(p + ".weight_v", v);
                    L.need(p + ".weight_g", g);
                    L.need(p + ".bias", b);
                    Conv &c = which ? B.conv2[d] : B.conv1[d];
                    c.ci = C;
                    c.co = C;
                    c.k = k;
                    c.dil = which ? 1 : kDil[d];
                    c.pad = which ? (k - 1) / 2 : (k * kDil[d] - kDil[d]) / 2;
                    add_matrix(v, &g, C, C, k, false, 0, 1, k, c);
                    c.boff = push(size_t(C));
                    put(c.boff, b.data(), size_t(C));
                }
                for (int a = 0; a < 2; ++a) {
                    const std::string pa = pb + ".activations." + std::to_string(2 * d + a);
                    Snake &S = B.act[2 * d + a];
                    S.C = C;
                    std::vector<float> al, be, up, dn;
                    L.need(pa + ".act.alpha", al);
                    L.need(pa + ".act.beta", be);
                    L.need(pa + ".upsample.filter", up);
                    L.need(pa + ".downsample.lowpass.filter", dn);
                    S.aoff = push(size_t(C));
                    for (int i = 0; i < C; ++i) arena[S.aoff + i] = std::exp(al[size_t(i)]);
                    S.boff = push(size_t(C));
                    for (int i = 0; i < C; ++i) arena[S.boff + i] = std::exp(be[size_t(i)]);
                    S.upoff = push(kFilterTaps);
                    put(S.upoff, up.data(), kFilterTaps);
                    S.dnoff = push(kFilterTaps);
                    put(S.dnoff, dn.data(), kFilterTaps);
                }
            }
        }
    }

    // ---- activation_post (SnakeBeta + resamplers, last channel count) ----
    {
        const int C = C0 >> kStages;
        Snake &S = act_post;
        S.C = C;
        std::vector<float> al, be, up, dn;
        L.need("decoder.activation_post.act.alpha", al);
        L.need("decoder.activation_post.act.beta", be);
        L.need("decoder.activation_post.upsample.filter", up);
        L.need("decoder.activation_post.downsample.lowpass.filter", dn);
        S.aoff = push(size_t(C));
        for (int i = 0; i < C; ++i) arena[S.aoff + i] = std::exp(al[size_t(i)]);
        S.boff = push(size_t(C));
        for (int i = 0; i < C; ++i) arena[S.boff + i] = std::exp(be[size_t(i)]);
        S.upoff = push(kFilterTaps);
        put(S.upoff, up.data(), kFilterTaps);
        S.dnoff = push(kFilterTaps);
        put(S.dnoff, dn.data(), kFilterTaps);

        // ---- conv_post: Conv1d(8 -> 1, k=7, pad 3), no bias ----
        std::vector<float> v, g;
        L.need("decoder.conv_post.weight_v", v);
        L.need("decoder.conv_post.weight_g", g);
        Conv &c = post;
        c.ci = C;
        c.co = 1;
        c.k = 7;
        c.pad = 3;
        add_matrix(v, &g, c.ci, c.co, c.k, false, 0, 1, c.k, c);
        c.boff = SIZE_MAX;
    }

    logf("audio weights: %.1f MiB (dec_in %dx%d k%d, pre %dx%d, %d upsamplers, %d blocks, post %dx%d)",
         double(arena.size() * 4) / (1024 * 1024), dec_in.ci, dec_in.co, dec_in.k, pre.ci, pre.co,
         kStages, kBlocks, post.ci, post.co);
    return true;
}

}  // namespace audio
