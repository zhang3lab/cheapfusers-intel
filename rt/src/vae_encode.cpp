// vae_encode.cpp -- native MiniMax-H3 video VAE encoder (P0-3).
//
// Geometry and numerics follow diffusers' AutoencoderKLMiniMaxH3:
//   encoder.* + quant_conv.*, all FP32, causal Conv3d with reflected spatial
//   padding, per-frame GroupNorm(32, eps=1e-6) + SiLU, 17-frame temporal chunks,
//   official spatial tiling 256/64 and _stitch_tiles, token_drop=3, posterior
//   sample(seed=42) -> fp16 -> latents_mean/std normalization.
//
// The convolution itself is oneDNN's direct FP32 3D convolution on the Arc GPU.
// The small companion kernels (reflect pad, GroupNorm+SiLU, residual add) are in
// kernels/vae_enc.cl.  All spatial/temporal units are independent official units,
// so chunks and tiles are distributed over the requested cards and stitched on
// the host.

#include "vae_encode.h"

#include "torch_rng.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "oneapi/dnnl/dnnl.hpp"
#include "oneapi/dnnl/dnnl_ze.hpp"

#include "real_io.h"
#include "rt.h"
#include "vae_weights.h"

namespace vae {
namespace {

constexpr int kGroups = 32;
constexpr float kGroupEps = 1e-6f;
constexpr int kRatio = 16;                 // spatial compression
constexpr int kClipLength = 17;
constexpr int kTokenDrop = 3;
constexpr int kTemporalCompression = 4;

// Released vae/config.json.  Kept local (rather than linking vae_run.cpp) so the
// encoder is usable as an independent operator entry.
const float kEncMean[kLatent] = {
    0.858090341091156f, -0.9606591463088989f, 1.0661640167236328f, -0.5090325474739075f,
    -0.2727581858634949f, -1.3675414323806763f, -0.2553254961967468f, -0.26907554268836975f,
    -0.5376840829849243f, -0.0464097298681736f, 0.6657370328903198f, 0.19690127670764923f,
    -0.5460608005523682f, -0.4035342037677765f, -0.23683024942874908f, 0.25928452610969543f,
    -0.30133944749832153f, 0.211341992020607f, -1.1206848621368408f, 0.3581933379173279f,
    -0.04225143790245056f, 0.2604829967021942f, 0.22864092886447906f, 0.7056031823158264f};
const float kEncStd[kLatent] = {
    1.2223774194717407f, 1.2767263650894165f, 1.6831774711608887f, 1.7549455165863037f,
    1.5636216402053833f, 2.194143533706665f, 0.9653137922286987f, 1.0569885969161987f,
    0.841948926448822f, 0.7729952931404114f, 1.8955937623977661f, 0.946841835975647f,
    0.7996809482574463f, 0.44988900423049927f, 0.7197399735450745f, 0.6936293244361877f,
    2.961095094680786f, 2.7694199085235596f, 3.0496184825897217f, 2.1088054180145264f,
    3.276226282119751f, 3.1627357006073f, 2.2816812992095947f, 2.6127843856811523f};

struct Conv3dW {
    int id = 0;
    int cin = 0, cout = 0;
    int kt = 3, kh = 3, kw = 3;
    int st = 1, ss = 1;
    int pad_t = 1, pad_b = 1, pad_l = 1, pad_r = 1;   // reflected, spatial
    std::vector<float> w;                              // [O][I][kt][kh][kw]
    std::vector<float> b;                              // [O]
};

struct NormW {
    int id = 0;
    int c = 0;
    std::vector<float> w, b;
};

struct ResnetW {
    NormW n1, n2;
    Conv3dW c1, c2;
    bool has_shortcut = false;
    Conv3dW shortcut;
};

struct DownBlockW {
    ResnetW res[2];
    bool has_down = false;
    Conv3dW down;
};

struct EncoderWeights {
    Conv3dW conv_in, conv_out, quant;
    NormW norm_out;
    DownBlockW blocks[6];
    std::vector<NormW *> norms;
};

// ---------------------------------------------------------------------------
// Checkpoint reader (encoder + quant_conv only; decoder weights are not read).
// ---------------------------------------------------------------------------
struct TensorReader {
    std::string dir;
    StIndex idx;
    std::map<std::string, std::unique_ptr<SafeTensors>> shards;
    std::string *err = nullptr;

    SafeTensors *open_shard(const std::string &name) {
        const std::string shard = idx.shard_for(name);
        if (shard.empty()) {
            *err = "checkpoint has no tensor " + name;
            return nullptr;
        }
        auto it = shards.find(shard);
        if (it != shards.end()) return it->second.get();
        auto st = std::make_unique<SafeTensors>();
        std::string e;
        if (!st->open(dir + "/" + shard, e)) {
            *err = "open " + shard + ": " + e;
            return nullptr;
        }
        SafeTensors *p = st.get();
        shards.emplace(shard, std::move(st));
        return p;
    }

    bool read(const std::string &name, std::vector<float> &out,
              const std::vector<int64_t> &shape) {
        SafeTensors *s = open_shard(name);
        if (!s) return false;
        const StTensor *t = s->find(name);
        if (!t) {
            *err = "tensor missing from shard: " + name;
            return false;
        }
        if (t->shape != shape) {
            *err = "shape mismatch for " + name + ": got [";
            for (size_t i = 0; i < t->shape.size(); ++i)
                *err += (i ? "," : "") + std::to_string(t->shape[i]);
            *err += "], expected [";
            for (size_t i = 0; i < shape.size(); ++i)
                *err += (i ? "," : "") + std::to_string(shape[i]);
            *err += "]";
            return false;
        }
        std::string e;
        if (!st_to_f32(*t, out, e)) {
            *err = name + ": " + e;
            return false;
        }
        return true;
    }
};

bool load_conv(TensorReader &rd, const std::string &p, int cin, int cout, int k,
               int st, int ss, int padt, int padb, int padl, int padr, Conv3dW &c,
               std::string &err) {
    c.cin = cin; c.cout = cout;
    c.kt = c.kh = c.kw = k;
    c.st = st; c.ss = ss;
    c.pad_t = padt; c.pad_b = padb; c.pad_l = padl; c.pad_r = padr;
    if (!rd.read(p + ".weight", c.w, {cout, cin, k, k, k}) ||
        !rd.read(p + ".bias", c.b, {cout})) {
        err = rd.err ? *rd.err : "conv load failed";
        return false;
    }
    return true;
}

bool load_norm(TensorReader &rd, const std::string &p, int c, NormW &n, std::string &err) {
    n.c = c;
    if (!rd.read(p + ".weight", n.w, {c}) || !rd.read(p + ".bias", n.b, {c})) {
        err = rd.err ? *rd.err : "norm load failed";
        return false;
    }
    return true;
}

bool load_encoder_weights(const std::string &dir, EncoderWeights &w, std::string &err) {
    TensorReader rd;
    rd.dir = dir;
    rd.err = &err;
    if (!rd.idx.load(dir + "/diffusion_pytorch_model.safetensors.index.json", err)) return false;

    const int ch[6] = {128, 256, 256, 512, 512, 1024};
    const int tf[6] = {1, 2, 2, 1, 1, 1};
    const int sf[6] = {2, 2, 2, 2, 1, 1};

    if (!load_conv(rd, "encoder.conv_in", 3, ch[0], 3, 1, 1, 1, 1, 1, 1, w.conv_in, err))
        return false;
    for (int bi = 0; bi < 6; ++bi) {
        DownBlockW &db = w.blocks[bi];
        const int block_in = bi == 0 ? ch[0] : ch[bi - 1];
        for (int ri = 0; ri < 2; ++ri) {
            ResnetW &rb = db.res[ri];
            const int in = ri == 0 ? block_in : ch[bi];
            const int out = ch[bi];
            const std::string base = fmt("encoder.down_blocks.%d.resnets.%d", bi, ri);
            if (!load_norm(rd, base + ".norm1", in, rb.n1, err)) return false;
            if (!load_conv(rd, base + ".conv1", in, out, 3, 1, 1, 1, 1, 1, 1, rb.c1, err))
                return false;
            if (!load_norm(rd, base + ".norm2", out, rb.n2, err)) return false;
            if (!load_conv(rd, base + ".conv2", out, out, 3, 1, 1, 1, 1, 1, 1, rb.c2, err))
                return false;
            if (in != out) {
                rb.has_shortcut = true;
                if (!load_conv(rd, base + ".conv_shortcut", in, out, 1, 1, 1, 0, 0, 0, 0,
                               rb.shortcut, err))
                    return false;
            }
        }
        if (tf[bi] * sf[bi] > 1) {
            db.has_down = true;
            // The official downsampler reflect-pads the bottom/right by one,
            // then applies a stride-2 3x3x3 causal convolution.
            if (!load_conv(rd, fmt("encoder.down_blocks.%d.downsamplers.0.conv", bi),
                           ch[bi], ch[bi], 3, tf[bi], sf[bi], 0, 1, 0, 1, db.down, err))
                return false;
        }
    }
    if (!load_norm(rd, "encoder.norm_out", ch[5], w.norm_out, err)) return false;
    if (!load_conv(rd, "encoder.conv_out", ch[5], 48, 3, 1, 1, 1, 1, 1, 1, w.conv_out, err))
        return false;
    if (!load_conv(rd, "quant_conv", 48, 48, 1, 1, 1, 0, 0, 0, 0, w.quant, err)) return false;

    int cid = 0, nid = 0;
    auto set_conv = [&](Conv3dW &c) { c.id = cid++; };
    auto set_norm = [&](NormW &n) { n.id = nid++; w.norms.push_back(&n); };
    set_conv(w.conv_in);
    for (int bi = 0; bi < 6; ++bi) {
        for (int ri = 0; ri < 2; ++ri) {
            ResnetW &rb = w.blocks[bi].res[ri];
            set_norm(rb.n1);
            set_conv(rb.c1);
            set_norm(rb.n2);
            set_conv(rb.c2);
            if (rb.has_shortcut) set_conv(rb.shortcut);
        }
        if (w.blocks[bi].has_down) set_conv(w.blocks[bi].down);
    }
    set_norm(w.norm_out);
    set_conv(w.conv_out);
    set_conv(w.quant);
    return true;
}

// ---------------------------------------------------------------------------
// Small CUDA-free helpers used by the host-side geometry and posterior.
// ---------------------------------------------------------------------------
int conv_dim(int in, int pad, int k, int stride) {
    return (in + pad - k) / stride + 1;
}

int downsample_spatial(int v) {
    for (int i = 0; i < 4; ++i) v = conv_dim(v, 1, 3, 2);
    return v;
}

int downsample_temporal(int v) {
    // tf = (1,2,2,1,1,1); only the two temporal stride-2 blocks shrink time.
    v = conv_dim(v, 2, 3, 2);
    v = conv_dim(v, 2, 3, 2);
    return v;
}

// Official AutoencoderKLMiniMaxH3._split_tiles, in pixel space.
bool split_tiles(int length, int tile_size, int min_overlap, std::vector<int> &starts,
                 std::vector<int> &lengths, std::vector<int> &overlaps, std::string &err) {
    if (tile_size <= 0 || min_overlap < 0 || min_overlap >= tile_size ||
        tile_size % kRatio != 0 || min_overlap % kRatio != 0) {
        err = "invalid tile geometry";
        return false;
    }
    starts.clear(); lengths.clear(); overlaps.clear();
    if (tile_size >= length) {
        starts.push_back(0);
        lengths.push_back(length);
        return true;
    }
    int nt = (length + tile_size - 1) / tile_size;
    while (tile_size * nt - min_overlap * (nt - 1) - length < 0) ++nt;
    overlaps.assign(nt - 1, min_overlap);
    int remaining = tile_size * nt - min_overlap * (nt - 1) - length;
    for (int i = 0; i < remaining / kRatio; ++i) overlaps[i % (nt - 1)] += kRatio;
    starts.push_back(0);
    for (int i = 0; i < nt - 1; ++i)
        starts.push_back(starts.back() + tile_size - overlaps[i]);
    lengths.assign(nt, tile_size);
    return true;
}

// ---------------------------------------------------------------------------
// Device state for one card.
// ---------------------------------------------------------------------------
struct EncoderCard {
    Ze *ze = nullptr;
    Card *card = nullptr;
    const EncoderWeights *w = nullptr;
    std::unique_ptr<dnnl::engine> eng;
    std::unique_ptr<dnnl::stream> strm;
    Module mod;
    Kernel kpad, kgn, kadd;
    std::vector<Buf> norm_w, norm_b;

    struct Prim {
        std::unique_ptr<dnnl::convolution_forward::primitive_desc> pd;
        std::unique_ptr<dnnl::convolution_forward> prim;
        Buf wpack, bias;
        int od = 0, oh = 0, ow = 0;
    };
    std::map<std::array<int, 4>, std::unique_ptr<Prim>> prims;   // {conv id, D, H, W}

    Buf in, a, b, c, p;   // input, main activation, two scratch, reflected-pad scratch

    ~EncoderCard() { mod.destroy(); }

    bool init(Ze &z, Card &cd, const EncoderWeights &weights, const std::string &kernels,
              std::string &err) {
        ze = &z;
        card = &cd;
        w = &weights;
        try {
            eng.reset(new dnnl::engine(dnnl::ze_interop::make_engine(z.driver, cd.dev, z.ctx)));
            strm.reset(new dnnl::stream(dnnl::ze_interop::make_stream(*eng, cd.imm)));
        } catch (const std::exception &e) {
            err = std::string("oneDNN ZE engine: ") + e.what();
            return false;
        }
        {
            std::ifstream kf(kernels, std::ios::binary);
            if (!kf) {
                err = "encoder kernel binary not found: " + kernels;
                return false;
            }
        }
        mod.load(z, cd.dev, kernels);
        kpad = Kernel{mod.kernel("vae_reflect_pad3d")};
        kgn = Kernel{mod.kernel("vae_group_norm_silu")};
        kadd = Kernel{mod.kernel("vae_add3d")};

        norm_w.resize(w->norms.size());
        norm_b.resize(w->norms.size());
        batch_reset(cd);
        for (size_t i = 0; i < w->norms.size(); ++i) {
            const NormW &n = *w->norms[i];
            norm_w[i].dev_alloc(z, cd.dev, n.w.size() * 4, "enc_gn_w");
            norm_b[i].dev_alloc(z, cd.dev, n.b.size() * 4, "enc_gn_b");
            copy_h2d(cd, norm_w[i].p, n.w.data(), n.w.size() * 4);
            copy_h2d(cd, norm_b[i].p, n.b.data(), n.b.size() * 4);
        }
        submit_wait(cd);
        return true;
    }

    static bool ensure(Buf &buf, size_t bytes, Ze &z, Card &cd, const char *tag) {
        if (buf.p && buf.bytes >= bytes) return true;
        buf.free();
        buf.dev_alloc(z, cd.dev, bytes, tag);
        return true;
    }

    bool pad3d(const Conv3dW &cv, const void *src, int D, int H, int W, std::string &err) {
        const int hp = H + cv.pad_t + cv.pad_b;
        const int wp = W + cv.pad_l + cv.pad_r;
        const size_t bytes = size_t(cv.cin) * D * hp * wp * 4;
        ensure(p, bytes, *ze, *card, "enc_pad");
        batch_reset(*card);
        kpad.group_size(256);
        kpad.arg_ptr(0, const_cast<void *>(src));
        kpad.arg_ptr(1, p.p);
        kpad.arg_i32(2, cv.cin);
        kpad.arg_i32(3, D);
        kpad.arg_i32(4, H);
        kpad.arg_i32(5, W);
        kpad.arg_i32(6, cv.pad_t);
        kpad.arg_i32(7, cv.pad_b);
        kpad.arg_i32(8, cv.pad_l);
        kpad.arg_i32(9, cv.pad_r);
        const uint64_t total = uint64_t(cv.cin) * D * hp * wp;
        const uint32_t gx = uint32_t(std::min<uint64_t>((total + 255) / 256, 8192));
        launch(*card, kpad, std::max(1u, gx));
        submit_wait(*card);
        return true;
    }

    Prim *prim_for(const Conv3dW &cv, int D, int H, int W, std::string &err) {
        const std::array<int, 4> key{cv.id, D, H, W};
        auto it = prims.find(key);
        if (it != prims.end()) return it->second.get();

        const int hp = H + cv.pad_t + cv.pad_b;
        const int wp = W + cv.pad_l + cv.pad_r;
        const int od = conv_dim(D, cv.kt - 1, cv.kt, cv.st);
        const int oh = conv_dim(hp, 0, cv.kh, cv.ss);
        const int ow = conv_dim(wp, 0, cv.kw, cv.ss);
        try {
            auto P = std::make_unique<Prim>();
            auto src_md = dnnl::memory::desc({1, cv.cin, D, hp, wp},
                                             dnnl::memory::data_type::f32,
                                             dnnl::memory::format_tag::ncdhw);
            auto wei_any = dnnl::memory::desc({cv.cout, cv.cin, cv.kt, cv.kh, cv.kw},
                                              dnnl::memory::data_type::f32,
                                              dnnl::memory::format_tag::any);
            auto bias_md = dnnl::memory::desc({cv.cout}, dnnl::memory::data_type::f32,
                                              dnnl::memory::format_tag::a);
            auto dst_md = dnnl::memory::desc({1, cv.cout, od, oh, ow},
                                             dnnl::memory::data_type::f32,
                                             dnnl::memory::format_tag::ncdhw);
            dnnl::primitive_attr attr;
            attr.set_fpmath_mode(dnnl::fpmath_mode::strict, false);
            attr.set_deterministic(true);
            P->pd.reset(new dnnl::convolution_forward::primitive_desc(
                    *eng, dnnl::prop_kind::forward_inference,
                    dnnl::algorithm::convolution_direct, src_md, wei_any, bias_md, dst_md,
                    dnnl::memory::dims{cv.st, cv.ss, cv.ss},
                    dnnl::memory::dims{0, 0, 0},
                    dnnl::memory::dims{cv.kt - 1, 0, 0},
                    dnnl::memory::dims{0, 0, 0}, attr));
            P->prim.reset(new dnnl::convolution_forward(*P->pd));
            P->od = od; P->oh = oh; P->ow = ow;

            // The checkpoint stores OIHW.  Ask oneDNN for its preferred weight
            // layout and repack once; every tile/chunk of this geometry reuses it.
            Buf plain;
            plain.dev_alloc(*ze, card->dev, cv.w.size() * 4, "enc_wplain");
            batch_reset(*card);
            copy_h2d(*card, plain.p, cv.w.data(), cv.w.size() * 4);
            submit_wait(*card);
            auto plain_md = dnnl::memory::desc({cv.cout, cv.cin, cv.kt, cv.kh, cv.kw},
                                               dnnl::memory::data_type::f32,
                                               dnnl::memory::format_tag::oidhw);
            const auto &packed_md = P->pd->weights_desc();
            P->wpack.dev_alloc(*ze, card->dev, packed_md.get_size(), "enc_wpack");
            auto src_mem = dnnl::ze_interop::make_memory(plain_md, *eng, plain.p);
            auto dst_mem = dnnl::ze_interop::make_memory(packed_md, *eng, P->wpack.p);
            dnnl::reorder::primitive_desc rpd(*eng, plain_md, *eng, packed_md);
            dnnl::reorder rp(rpd);
            rp.execute(*strm, src_mem, dst_mem);
            strm->wait();
            plain.free();

            P->bias.dev_alloc(*ze, card->dev, cv.b.size() * 4, "enc_bias");
            batch_reset(*card);
            copy_h2d(*card, P->bias.p, cv.b.data(), cv.b.size() * 4);
            submit_wait(*card);

            Prim *raw = P.get();
            prims.emplace(key, std::move(P));
            return raw;
        } catch (const std::exception &e) {
            err = std::string("oneDNN conv3d: ") + e.what();
            return nullptr;
        }
    }

    // src is [cin][D][H][W].  dst receives [cout][od][oh][ow].
    bool conv3d(const Conv3dW &cv, const void *src, int D, int H, int W, Buf &dst,
                int *p_od, int *p_oh, int *p_ow, std::string &err) {
        const void *conv_src = src;
        if (cv.pad_t || cv.pad_b || cv.pad_l || cv.pad_r) {
            pad3d(cv, src, D, H, W, err);
            conv_src = p.p;
        }
        Prim *P = prim_for(cv, D, H, W, err);
        if (!P) return false;
        ensure(dst, size_t(cv.cout) * P->od * P->oh * P->ow * 4, *ze, *card, "enc_act");
        try {
            auto src_mem = dnnl::ze_interop::make_memory(P->pd->src_desc(), *eng,
                                                        const_cast<void *>(conv_src));
            auto wei_mem = dnnl::ze_interop::make_memory(P->pd->weights_desc(), *eng, P->wpack.p);
            auto bias_mem = dnnl::ze_interop::make_memory(P->pd->bias_desc(), *eng, P->bias.p);
            auto dst_mem = dnnl::ze_interop::make_memory(P->pd->dst_desc(), *eng, dst.p);
            std::unordered_map<int, dnnl::memory> args = {
                    {DNNL_ARG_SRC, src_mem}, {DNNL_ARG_WEIGHTS, wei_mem},
                    {DNNL_ARG_BIAS, bias_mem}, {DNNL_ARG_DST, dst_mem}};
            P->prim->execute(*strm, args);
            strm->wait();
        } catch (const std::exception &e) {
            err = std::string("oneDNN conv3d execute: ") + e.what();
            return false;
        }
        if (p_od) *p_od = P->od;
        if (p_oh) *p_oh = P->oh;
        if (p_ow) *p_ow = P->ow;
        return true;
    }

    bool group_norm_silu(const NormW &n, const void *src, Buf &dst, int D, int H, int W,
                         std::string &err) {
        ensure(dst, size_t(n.c) * D * H * W * 4, *ze, *card, "enc_norm");
        batch_reset(*card);
        kgn.group_size(256);
        kgn.arg_ptr(0, const_cast<void *>(src));
        kgn.arg_ptr(1, norm_w[n.id].p);
        kgn.arg_ptr(2, norm_b[n.id].p);
        kgn.arg_ptr(3, dst.p);
        kgn.arg_i32(4, n.c);
        kgn.arg_i32(5, D);
        kgn.arg_i32(6, H);
        kgn.arg_i32(7, W);
        kgn.arg_i32(8, kGroups);
        kgn.arg_f32(9, kGroupEps);
        launch(*card, kgn, kGroups, D);
        submit_wait(*card);
        (void)err;
        return true;
    }

    bool add(const void *a_ptr, const void *b_ptr, Buf &out, size_t n, std::string &err) {
        ensure(out, n * 4, *ze, *card, "enc_add");
        batch_reset(*card);
        kadd.group_size(256);
        kadd.arg_ptr(0, out.p);
        kadd.arg_ptr(1, const_cast<void *>(a_ptr));
        kadd.arg_ptr(2, const_cast<void *>(b_ptr));
        kadd.arg_i32(3, int(n));
        const uint32_t gx = uint32_t(std::min<size_t>((n + 255) / 256, 8192));
        launch(*card, kadd, std::max(1u, gx));
        submit_wait(*card);
        (void)err;
        return true;
    }

    // One official (clip, tile) unit.  host_in is [3][clip_t][th][tw].
    bool encode_unit(const float *host_in, int clip_t, int th, int tw,
                     float *host_out, int &out_t, int &out_h, int &out_w,
                     std::string &err) {
        const size_t in_elems = size_t(3) * clip_t * th * tw;
        ensure(in, in_elems * 4, *ze, *card, "enc_in");
        batch_reset(*card);
        copy_h2d(*card, in.p, host_in, in_elems * 4);
        submit_wait(*card);

        int D = clip_t, H = th, W = tw;
        if (!conv3d(w->conv_in, in.p, D, H, W, a, &D, &H, &W, err)) return false;
        int ch = w->conv_in.cout;

        for (int bi = 0; bi < 6; ++bi) {
            const DownBlockW &db = w->blocks[bi];
            for (int ri = 0; ri < 2; ++ri) {
                const ResnetW &rb = db.res[ri];
                if (rb.n1.c != ch) {
                    err = fmt("encoder channels mismatch at block %d resnet %d", bi, ri);
                    return false;
                }
                if (!group_norm_silu(rb.n1, a.p, b, D, H, W, err)) return false;
                if (!conv3d(rb.c1, b.p, D, H, W, c, &D, &H, &W, err)) return false;
                if (!group_norm_silu(rb.n2, c.p, b, D, H, W, err)) return false;
                if (!conv3d(rb.c2, b.p, D, H, W, c, &D, &H, &W, err)) return false;
                if (rb.has_shortcut) {
                    if (!conv3d(rb.shortcut, a.p, D, H, W, p, &D, &H, &W, err)) return false;
                    if (!add(p.p, c.p, a, size_t(rb.c2.cout) * D * H * W, err)) return false;
                } else {
                    if (!add(a.p, c.p, a, size_t(rb.c2.cout) * D * H * W, err)) return false;
                }
                ch = rb.c2.cout;
            }
            if (db.has_down) {
                if (!conv3d(db.down, a.p, D, H, W, a, &D, &H, &W, err)) return false;
                ch = db.down.cout;
            }
        }
        if (!group_norm_silu(w->norm_out, a.p, b, D, H, W, err)) return false;
        if (!conv3d(w->conv_out, b.p, D, H, W, a, &D, &H, &W, err)) return false;
        if (!conv3d(w->quant, a.p, D, H, W, c, &D, &H, &W, err)) return false;

        const size_t out_elems = size_t(48) * D * H * W;
        batch_reset(*card);
        copy_d2h(*card, host_out, c.p, out_elems * 4);
        submit_wait(*card);
        out_t = D; out_h = H; out_w = W;
        return true;
    }
};

// ---------------------------------------------------------------------------
// Host-side tile stitching, exactly AutoencoderKLMiniMaxH3._stitch_tiles.
// ---------------------------------------------------------------------------
struct TileTensor {
    int c = 0, t = 0, h = 0, w = 0;
    std::vector<float> d;
    float *at(int ci, int ti, int yi, int xi) {
        return d.data() + (((size_t(ci) * t + ti) * h + yi) * w + xi);
    }
    const float *at(int ci, int ti, int yi, int xi) const {
        return d.data() + (((size_t(ci) * t + ti) * h + yi) * w + xi);
    }
};

TileTensor blend_height(const TileTensor &a, const TileTensor &b, int overlap) {
    TileTensor o = b;
    const int e = std::min({overlap, a.h, b.h});
    for (int ci = 0; ci < b.c; ++ci)
        for (int ti = 0; ti < b.t; ++ti)
            for (int y = 0; y < e; ++y) {
                const float wa = 1.0f - float(y) / float(e);
                const float wb = float(y) / float(e);
                for (int x = 0; x < b.w; ++x)
                    *o.at(ci, ti, y, x) = (*a.at(ci, ti, a.h - e + y, x)) * wa +
                                          (*b.at(ci, ti, y, x)) * wb;
            }
    return o;
}

TileTensor blend_width(const TileTensor &a, const TileTensor &b, int overlap) {
    TileTensor o = b;
    const int e = std::min({overlap, a.w, b.w});
    for (int ci = 0; ci < b.c; ++ci)
        for (int ti = 0; ti < b.t; ++ti)
            for (int y = 0; y < b.h; ++y)
                for (int x = 0; x < e; ++x) {
                    const float wa = 1.0f - float(x) / float(e);
                    const float wb = float(x) / float(e);
                    *o.at(ci, ti, y, x) = (*a.at(ci, ti, y, a.w - e + x)) * wa +
                                          (*b.at(ci, ti, y, x)) * wb;
                }
    return o;
}

TileTensor trim_height(TileTensor a, int overlap) {
    if (overlap <= 0) return a;
    TileTensor o;
    o.c = a.c; o.t = a.t; o.w = a.w; o.h = a.h - overlap;
    o.d.resize(size_t(o.c) * o.t * o.h * o.w);
    for (int ci = 0; ci < o.c; ++ci)
        for (int ti = 0; ti < o.t; ++ti)
            std::memcpy(o.at(ci, ti, 0, 0), a.at(ci, ti, 0, 0),
                        size_t(o.h) * o.w * 4);
    return o;
}

TileTensor trim_width(TileTensor a, int overlap) {
    if (overlap <= 0) return a;
    TileTensor o;
    o.c = a.c; o.t = a.t; o.h = a.h; o.w = a.w - overlap;
    o.d.resize(size_t(o.c) * o.t * o.h * o.w);
    for (int ci = 0; ci < o.c; ++ci)
        for (int ti = 0; ti < o.t; ++ti)
            for (int y = 0; y < o.h; ++y)
                std::memcpy(o.at(ci, ti, y, 0), a.at(ci, ti, y, 0), size_t(o.w) * 4);
    return o;
}

TileTensor concat_width(const std::vector<TileTensor> &row) {
    if (row.empty()) return {};
    TileTensor o;
    o.c = row[0].c; o.t = row[0].t; o.h = row[0].h;
    for (auto &v : row) o.w += v.w;
    o.d.resize(size_t(o.c) * o.t * o.h * o.w);
    int x0 = 0;
    for (auto &v : row) {
        for (int ci = 0; ci < o.c; ++ci)
            for (int ti = 0; ti < o.t; ++ti)
                for (int y = 0; y < o.h; ++y)
                    std::memcpy(o.at(ci, ti, y, x0), v.at(ci, ti, y, 0), size_t(v.w) * 4);
        x0 += v.w;
    }
    return o;
}

TileTensor concat_height(const std::vector<TileTensor> &rows) {
    if (rows.empty()) return {};
    TileTensor o;
    o.c = rows[0].c; o.t = rows[0].t; o.w = rows[0].w;
    for (auto &v : rows) o.h += v.h;
    o.d.resize(size_t(o.c) * o.t * o.h * o.w);
    int y0 = 0;
    for (auto &v : rows) {
        for (int ci = 0; ci < o.c; ++ci)
            for (int ti = 0; ti < o.t; ++ti)
                for (int y = 0; y < v.h; ++y)
                    std::memcpy(o.at(ci, ti, y0 + y, 0), v.at(ci, ti, y, 0),
                                size_t(o.w) * 4);
        y0 += v.h;
    }
    return o;
}

bool stitch_tiles(const std::vector<TileTensor> &raw, int ny, int nx,
                  const std::vector<int> &yo, const std::vector<int> &xo,
                  TileTensor &out, std::string &err) {
    std::vector<TileTensor> rows;
    for (int i = 0; i < ny; ++i) {
        std::vector<TileTensor> row;
        for (int j = 0; j < nx; ++j) {
            TileTensor cur = raw[size_t(i) * nx + j];
            if (i > 0) cur = blend_height(raw[size_t(i - 1) * nx + j], cur, yo[i - 1]);
            // The reference blends against the raw tile to the left, not the
            // already trimmed result (row is the current raw input row).
            if (j > 0) cur = blend_width(raw[size_t(i) * nx + j - 1], cur, xo[j - 1]);
            if (i < ny - 1) cur = trim_height(std::move(cur), yo[i]);
            if (j < nx - 1) cur = trim_width(std::move(cur), xo[j]);
            row.push_back(std::move(cur));
        }
        rows.push_back(concat_width(row));
    }
    out = concat_height(rows);
    if (out.d.empty()) {
        err = "empty stitched latent";
        return false;
    }
    return true;
}

float f16_to_f32(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    if (e == 0) {
        float f = float(m) * std::ldexp(1.0f, -24);
        return s ? -f : f;
    }
    if (e == 31) {
        uint32_t b = (s << 31) | 0x7f800000u | (m << 13);
        float f; std::memcpy(&f, &b, 4); return f;
    }
    uint32_t b = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
    float f; std::memcpy(&f, &b, 4); return f;
}

// Normalized RGB frame tile, [3][tclip][th][tw].  Headless consumer: the caller
// feeds already-normalized f32 frames (same contract as vae.encode).
void extract_tile(const float *pixels_nchw, int frames, int height, int width,
                  int clip, int tclip, int y0, int th, int x0, int tw,
                  float *dst) {
    for (int ci = 0; ci < 3; ++ci)
        for (int fi = 0; fi < tclip; ++fi) {
            const int sf = std::min(clip * kClipLength + fi, frames - 1);
            const float *src = pixels_nchw + ((size_t(ci) * frames + sf) * height + y0) * width + x0;
            float *d = dst + ((size_t(ci) * tclip + fi) * th) * tw;
            for (int y = 0; y < th; ++y)
                std::memcpy(d + size_t(y) * tw, src + size_t(y) * width, size_t(tw) * 4);
        }
}

}  // namespace

// ---------------------------------------------------------------------------
// Public entry
// ---------------------------------------------------------------------------
bool encode_video(Ze &ze, const std::string &vae_dir, const float *pixels_nchw,
                  int frames, int height, int width, const EncoderOptions &opt,
                  EncoderOutput &out, EncoderStats &st, std::string &err) {
    st = EncoderStats{};
    out = EncoderOutput{};
    err.clear();
    if (!pixels_nchw) { err = "encode_video: null pixels"; return false; }
    if (frames < 1) { err = "encode_video: frames must be >= 1"; return false; }
    if (height < 16 || width < 16 || height % kRatio || width % kRatio) {
        err = fmt("encode_video: target %dx%d must be >=16 and divisible by %d",
                  width, height, kRatio);
        return false;
    }
    if (opt.tile_size % kRatio || opt.tile_overlap % kRatio ||
        opt.tile_overlap < 0 || opt.tile_overlap >= opt.tile_size) {
        err = "encode_video: tile_size/tile_overlap must be multiples of 16 and overlap < size";
        return false;
    }
    if (ze.cards.empty()) { err = "encode_video: no Level Zero cards"; return false; }
    const int nc = std::max(1, std::min<int>(opt.cards, int(ze.cards.size())));

    double t0 = now_ms();
    EncoderWeights w;
    if (!load_encoder_weights(vae_dir, w, err)) return false;
    st.weights_s = (now_ms() - t0) / 1000.0;

    // Official temporal plan.
    const bool single = frames == 1;
    const int nclips = single ? 1 : (frames + kClipLength - 1) / kClipLength;
    const int clip_t = single ? 1 : kClipLength;
    const int total_t = downsample_temporal(clip_t) * nclips;
    const int keep_t = single ? total_t : total_t - kTokenDrop;
    if (keep_t < 1) { err = "encode_video: temporal geometry too short"; return false; }
    const int lat_h = downsample_spatial(height);
    const int lat_w = downsample_spatial(width);

    // Official spatial tiling, per input frame.
    std::vector<int> ys, yl, yo, xs, xl, xo;
    if (opt.use_tiling) {
        if (!split_tiles(height, opt.tile_size, opt.tile_overlap, ys, yl, yo, err) ||
            !split_tiles(width, opt.tile_size, opt.tile_overlap, xs, xl, xo, err))
            return false;
    } else {
        ys = {0}; yl = {height}; yo.clear();
        xs = {0}; xl = {width}; xo.clear();
    }
    const int ny = int(ys.size()), nx = int(xs.size());
    std::vector<int> ylo(yo.size()), xlo(xo.size());
    for (size_t i = 0; i < yo.size(); ++i) {
        if (yo[i] % kRatio) { err = "encode_video: y overlap not latent aligned"; return false; }
        ylo[i] = yo[i] / kRatio;
    }
    for (size_t i = 0; i < xo.size(); ++i) {
        if (xo[i] % kRatio) { err = "encode_video: x overlap not latent aligned"; return false; }
        xlo[i] = xo[i] / kRatio;
    }
    for (int i = 1; i < ny; ++i)
        if (yl[i] != yl[0]) { err = "encode_video: non-uniform tile heights"; return false; }
    for (int j = 1; j < nx; ++j)
        if (xl[j] != xl[0]) { err = "encode_video: non-uniform tile widths"; return false; }
    const int tile_h = yl[0], tile_w = xl[0];
    const int tile_th = downsample_temporal(clip_t);
    const int tile_lh = downsample_spatial(tile_h);
    const int tile_lw = downsample_spatial(tile_w);
    if (std::max(tile_lh, tile_lw) <= 0) {
        err = "encode_video: tile is too small for the spatial compression ratio";
        return false;
    }

    st.cards = nc;
    st.chunks = nclips;
    st.latent_frames = keep_t;

    // Per-card engines/kernels/norm weights.
    t0 = now_ms();
    std::vector<std::unique_ptr<EncoderCard>> cards;
    for (int c = 0; c < nc; ++c) {
        auto ec = std::make_unique<EncoderCard>();
        if (!ec->init(ze, ze.cards[c], w, opt.kernels, err)) return false;
        cards.push_back(std::move(ec));
    }
    st.init_s = (now_ms() - t0) / 1000.0;

    // The final moments buffer is assembled directly; each temporal chunk is
    // stitched on the host as soon as its tiles finish.
    std::vector<float> moments(size_t(48) * keep_t * lat_h * lat_w, 0.0f);

    double encode_s = 0, stitch_s = 0;
    int tpos = 0;
    for (int clip = 0; clip < nclips; ++clip) {
        std::vector<TileTensor> tiles(size_t(ny) * nx);
        for (auto &t : tiles) {
            t.c = 48; t.t = tile_th; t.h = tile_lh; t.w = tile_lw;
            t.d.resize(size_t(48) * tile_th * tile_lh * tile_lw);
        }
        const double te0 = now_ms();
        std::atomic<int> next{0};
        std::atomic<int> failed{0};
        std::mutex err_mu;
        std::string first_err;
        std::vector<std::thread> th;
        for (int c = 0; c < nc; ++c) {
            th.emplace_back([&, c]() {
                std::string local_err;
                std::vector<float> host_in(size_t(3) * clip_t * tile_h * tile_w);
                for (;;) {
                    const int u = next.fetch_add(1);
                    if (u >= ny * nx) break;
                    const int i = u / nx, j = u % nx;
                    extract_tile(pixels_nchw, frames, height, width, clip, clip_t,
                                 ys[i], tile_h, xs[j], tile_w, host_in.data());
                    int ot = 0, oh = 0, ow = 0;
                    TileTensor &tt = tiles[size_t(u)];
                    if (!cards[c]->encode_unit(host_in.data(), clip_t, tile_h, tile_w,
                                               tt.d.data(), ot, oh, ow, local_err)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (first_err.empty()) first_err = local_err;
                        failed.store(1);
                        break;
                    }
                    if (ot != tile_th || oh != tile_lh || ow != tile_lw) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (first_err.empty())
                            first_err = fmt("encoder output geometry mismatch: got %dx%dx%d, "
                                            "expected %dx%dx%d", ot, oh, ow, tile_th,
                                            tile_lh, tile_lw);
                        failed.store(1);
                        break;
                    }
                }
            });
        }
        for (auto &x : th) x.join();
        if (failed.load()) {
            err = first_err.empty() ? "tile encode failed" : first_err;
            return false;
        }
        encode_s += (now_ms() - te0) / 1000.0;
        st.tiles += ny * nx;
        const double ts0 = now_ms();
        TileTensor chunk;
        if (!stitch_tiles(tiles, ny, nx, ylo, xlo, chunk, err)) return false;
        stitch_s += (now_ms() - ts0) / 1000.0;
        if (chunk.c != 48 || chunk.t != tile_th || chunk.h != lat_h || chunk.w != lat_w) {
            err = fmt("stitched chunk geometry mismatch: got %dx%dx%dx%d, "
                      "expected 48x%dx%dx%d", chunk.c, chunk.t, chunk.h, chunk.w,
                      tile_th, lat_h, lat_w);
            return false;
        }
        for (int ci = 0; ci < 48; ++ci) {
            for (int ti = 0; ti < chunk.t; ++ti) {
                const int gt = tpos + ti;
                if (gt >= keep_t) continue;
                std::memcpy(moments.data() + ((size_t(ci) * keep_t + gt) * lat_h) * lat_w,
                            chunk.at(ci, ti, 0, 0), size_t(lat_h) * lat_w * 4);
            }
        }
        tpos += chunk.t;
    }
    st.encode_s = encode_s;
    st.stitch_s = stitch_s;

    // Posterior + normalization.
    t0 = now_ms();
    const size_t plane = size_t(keep_t) * lat_h * lat_w;
    const size_t sample_n = size_t(kLatent) * plane;
    std::vector<float> noise(sample_n);
    if (opt.posterior == PosteriorMode::Sample) {
        TorchRng rng(opt.seed);
        rng.normal_fill(noise);
    } else {
        std::fill(noise.begin(), noise.end(), 0.0f);
    }
    out.latents.resize(sample_n);
    for (int ch = 0; ch < kLatent; ++ch) {
        const float *mean = moments.data() + size_t(ch) * plane;
        const float *logv = moments.data() + size_t(kLatent + ch) * plane;
        float *dst = out.latents.data() + size_t(ch) * plane;
        const float *nz = noise.data() + size_t(ch) * plane;
        for (size_t i = 0; i < plane; ++i) {
            const float lv = std::min(20.0f, std::max(-30.0f, logv[i]));
            const float stdv = std::exp(0.5f * lv);
            float x = mean[i] + stdv * nz[i];
            if (opt.round_to_f16) x = f16_to_f32(f32_to_f16_rne(x));
            if (opt.normalize) x = (x - kEncMean[ch]) / kEncStd[ch];
            dst[i] = x;
        }
    }
    if (opt.keep_moments) out.moments = std::move(moments);
    out.channels = kLatent;
    out.latent_frames = keep_t;
    out.height = lat_h;
    out.width = lat_w;
    st.post_s = (now_ms() - t0) / 1000.0;
    return true;
}

}  // namespace vae
