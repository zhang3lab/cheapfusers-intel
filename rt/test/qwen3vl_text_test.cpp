// qwen3vl_text_test.cpp -- native Qwen3-VL language tower vs HF BF16 reference.
//
//   ./build/qwen3vl_text_test --which t2va|image --cards 4 --layers 50 [--loose]
//
// The reference hidden_states[L] files were produced by rt/tools/qwen3vl_ref.py.
// The image case uses the HF vision pooler + deepstack streams, isolating the
// language tower; the end-to-end vision->text check lives in the vision test's
// companion runs.
//
// The towers read their GEMM weights from the cinfba escape package (--pkg,
// default ../out/qwen3vl_w.cinfba).  Escape mode is lossless, so the text tower
// matches the BF16-weight tower: T2VA 0.41%, image 0.90%, Ref2VA 2.54%, all
// under the tight threshold.  --loose is a debug fallback for clamp-only
// streams and is not needed for the escape package.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/l0.h"
#include "../src/qwen3vl_common.h"
#include "../src/qwen3vl_pkg.h"
#include "../src/qwen3vl_text.h"
#include "../src/real_io.h"
#include "../src/rt.h"

using namespace qwen3vl;

struct Metrics { double cos, rel, maxabs; };

static Metrics metrics(const uint16_t *got, const uint16_t *ref, size_t n) {
    double dot = 0, ng = 0, nr = 0, mx = 0, err2 = 0, r2 = 0;
    for (size_t i = 0; i < n; ++i) {
        const double a = bf16_to_f32(got[i]);
        const double b = bf16_to_f32(ref[i]);
        dot += a * b;
        ng += a * a;
        nr += b * b;
        err2 += (a - b) * (a - b);
        r2 += b * b;
        mx = std::max(mx, std::fabs(a - b));
    }
    return {dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-30),
            std::sqrt(err2 / (r2 + 1e-30)), mx};
}

static std::vector<uint16_t> load_u16(const std::string &path, std::vector<int64_t> *shape = nullptr) {
    NpyArray a;
    std::string e;
    if (!npy_read(path, a, e)) die("read %s: %s", path.c_str(), e.c_str());
    if (a.dtype != NpDtype::U16) die("%s is not uint16", path.c_str());
    if (shape) *shape = a.shape;
    return std::vector<uint16_t>(a.u16(), a.u16() + a.count());
}

static std::vector<uint16_t> load_f32_bits(const std::string &path) {
    NpyArray a;
    std::string e;
    if (!npy_read(path, a, e)) die("read %s: %s", path.c_str(), e.c_str());
    if (a.dtype != NpDtype::F32) die("%s is not f32", path.c_str());
    std::vector<uint16_t> out(a.count());
    const float *p = a.f32();
    for (size_t i = 0; i < out.size(); ++i) out[i] = bf16_rne(p[i]);
    return out;
}

static std::vector<int32_t> load_i32(const std::string &path, std::vector<int64_t> *shape = nullptr) {
    NpyArray a;
    std::string e;
    if (!npy_read(path, a, e)) die("read %s: %s", path.c_str(), e.c_str());
    if (a.dtype != NpDtype::I32) die("%s is not int32", path.c_str());
    if (shape) *shape = a.shape;
    return std::vector<int32_t>(a.i32(), a.i32() + a.count());
}

static std::vector<int64_t> load_i64(const std::string &path, std::vector<int64_t> *shape = nullptr) {
    NpyArray a;
    std::string e;
    if (!npy_read(path, a, e)) die("read %s: %s", path.c_str(), e.c_str());
    if (a.dtype != NpDtype::I64) die("%s is not int64", path.c_str());
    if (shape) *shape = a.shape;
    return std::vector<int64_t>(a.i64(), a.i64() + a.count());
}

int main(int argc, char **argv) {
    std::string refdir = "test/ref/qwen3vl";
    std::string ckpt = "/mnt/dache/models/MiniMax-H3/text_encoder";
    std::string pkgpath = "../out/qwen3vl_w.cinfba";
    std::string which = "t2va";
    int cards = 1;
    int layers = 1;
    bool loose = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ref" && i + 1 < argc) refdir = argv[++i];
        else if (a == "--ckpt" && i + 1 < argc) ckpt = argv[++i];
        else if (a == "--pkg" && i + 1 < argc) pkgpath = argv[++i];
        else if (a == "--which" && i + 1 < argc) which = argv[++i];
        else if (a == "--cards" && i + 1 < argc) cards = std::atoi(argv[++i]);
        else if (a == "--layers" && i + 1 < argc) layers = std::atoi(argv[++i]);
        else if (a == "--loose") loose = true;
        else die("unknown argument %s", a.c_str());
    }
    const bool image = which == "image";
    const std::string tag = image ? "text_image" : "text_t2va";
    auto ids = load_i32(refdir + "/" + tag + "_ids.npy");
    auto pos = load_i64(refdir + "/" + tag + "_positions.npy");
    auto vpos = load_i32(refdir + "/" + tag + "_visual_pos.npy");
    const int S = int(ids.size());
    if (int(pos.size()) != 3 * S) die("positions size %zu for S=%d", pos.size(), S);
    const int S_pad = text_pad_rows(S, cards);
    std::vector<int32_t> vpos_pad(S_pad, -1);
    std::copy(vpos.begin(), vpos.end(), vpos_pad.begin());

    std::array<std::vector<uint16_t>, 3> deep;
    std::vector<uint16_t> pooler;
    if (image) {
        pooler = load_f32_bits(refdir + "/vision_image_pooler.npy");
        for (int i = 0; i < 3; ++i)
            deep[i] = load_f32_bits(fmt("%s/vision_image_deepstack%d.npy", refdir.c_str(), i));
    }

    Ckpt ck;
    std::string err;
    if (!ck.open(ckpt, err)) die("checkpoint: %s", err.c_str());
    QwenPkg pkg;
    if (!pkg.open(pkgpath, err)) die("package: %s", err.c_str());
    std::vector<uint16_t> embeds;
    if (!build_text_embeds(pkg, ids.data(), S, image ? vpos_pad.data() : nullptr,
                           image ? pooler.data() : nullptr, S_pad, embeds, err))
        die("embeds: %s", err.c_str());

    // layer-0 reference is the input embedding stream
    {
        auto h0 = load_u16(fmt("%s/%s_hidden_l0.npy", refdir.c_str(), tag.c_str()));
        if (int(h0.size()) != S * kTextHidden) die("l0 size");
        const Metrics m = metrics(embeds.data(), h0.data(), size_t(S) * kTextHidden);
        std::printf("l0 embeds: cos=%.8f rel=%.4g maxabs=%.4g\n", m.cos, m.rel, m.maxabs);
        if (m.maxabs != 0) std::printf("  WARNING: layer-0 embedding scatter is not bit-exact\n");
    }

    TextRunInput in;
    in.n_tokens = S;
    in.P = cards;
    in.layers = layers;
    in.embeds = embeds.data();
    in.visual_pos = image ? vpos_pad.data() : nullptr;
    in.positions = pos.data();
    in.has_vision = image;
    in.output_f32 = true;
    in.pkg = &pkg;
    if (image) in.deepstack = &deep;

    Ze z;
    z.init(cards);
    TextRunOutput out;
    if (!text_run(z, ckpt, in, out, err)) die("text_run: %s", err.c_str());
    auto ref = load_u16(fmt("%s/%s_hidden_l%d.npy", refdir.c_str(), tag.c_str(), layers));
    if (int(ref.size()) != S * kTextHidden) die("ref size %zu", ref.size());
    // HF's hidden_states[k] hook records a decoder layer *before* the deepstack
    // injection that follows it.  For image cases at k=1..3, add that
    // injection back so the reference is the stream our tower emits.
    std::vector<uint16_t> ref_adj = ref;
    if (image && layers >= 1 && layers <= 3) {
        const auto &ds = deep[layers - 1];
        for (int r = 0; r < S; ++r) {
            const int k = vpos[r];
            if (k < 0) continue;
            for (int j = 0; j < kTextHidden; ++j) {
                const size_t o = size_t(r) * kTextHidden + j;
                ref_adj[o] = bf16_rne(bf16_to_f32(ref_adj[o]) +
                                      bf16_to_f32(ds[size_t(k) * kTextHidden + j]));
            }
        }
        std::printf("  (adjusted reference for the post-deepstack capture difference)\n");
    }
    const Metrics m = metrics(out.hidden.data(), ref_adj.data(), size_t(S) * kTextHidden);
    std::printf("%s P=%d layers=%d: cos=%.8f rel=%.4g maxabs=%.4g\n",
                tag.c_str(), cards, layers, m.cos, m.rel, m.maxabs);
    // padding rows must not be NaN and should be zero
    bool pad_ok = true;
    for (int r = S; r < S_pad; ++r)
        for (int j = 0; j < kTextHidden; ++j)
            if (out.hidden[size_t(r) * kTextHidden + j] != 0) { pad_ok = false; break; }
    std::printf("padding rows zero: %s\n", pad_ok ? "yes" : "no");
    bool f32_ok = out.hidden_f32.size() == size_t(S) * kTextHidden;
    if (f32_ok)
        for (size_t i = 0; i < out.hidden_f32.size(); ++i)
            if (out.hidden_f32[i] != bf16_to_f32(out.hidden[i])) { f32_ok = false; break; }
    std::printf("output_f32 exact widen: %s\n", f32_ok ? "yes" : "no");

    // The escape package is lossless and passes the tight threshold.  --loose
    // remains as a debug fallback for a legacy clamp-only stream (cos>0.98,
    // rel<0.18).
    const bool pass = (loose ? (m.cos > 0.98 && m.rel < 0.18)
                             : (m.cos > 0.999 && m.rel < 0.05)) && pad_ok && f32_ok;
    std::printf("%s\n", pass ? "QWEN3VL TEXT TEST PASS" : "QWEN3VL TEXT TEST FAIL");
    return pass ? 0 : 1;
}
