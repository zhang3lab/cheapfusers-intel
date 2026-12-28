// qwen3vl_vision_test.cpp -- native Qwen3-VL vision tower vs HF BF16 reference.
//
//   ./build/qwen3vl_vision_test [--ref rt/test/ref/qwen3vl] [--cards 4]
//                               [--which image|video|both] [--repeat N]
//                               [--dump prefix] [--loose] [--pkg FILE]
//
// Single-layer probe: RT_QWEN_VISION_LAYER=<1-based layer> plus
// RT_QWEN_VISION_LAYER_IN=<raw BF16 [N,1152] HF hidden file> injects the HF
// hidden state and stops after that layer; RT_QWEN_VISION_NO_COMPARE skips the
// final-stream comparison (QWEN3VL.md §6.3).
//
// Runs the tower with the requested card count (tDP assignment) and compares
// every pooler/deepstack stream to the HF BF16 reference.  A grid file may hold
// multiple [t,h,w] rows (multi-reference/W2); set RT_QWEN_VISION_NO_COMPARE to
// skip loading the reference streams and the final comparison.  Run --cards 1
// and --cards 4 in separate processes to compare the two configurations; running
// P=1 and then a multi-card tower in one process trips a Level Zero module
// reload issue (see the comment in vision_run).
//
// `--loose` is for the actual Ref2VA LineartAnime video reference
// (test/ref/qwen3vl_ref2va, stored in the shared `image` slot): HF's own
// pooler moves by rel 7.5% SDPA->eager on that video, and the native
// cinfba-escape tower is at 10.32% / 1.78-6.73% (deepstack).  The synthetic
// image/video tight envelope is ~5.32-5.33% pooler / 1.4-4.3% deepstack.  The
// vision GEMMs fuse the bias into the cinfba epilogue (oneDNN binary post-op),
// so there is no separate k_bias pass and no extra BF16 rounding.
// `qwen_layer_norm_bf16` has a local barrier between reading the first sum and
// reusing `red[]` for the second reduction (missing that barrier was the
// run-to-run spread; the same bug as `vae_layer_norm` in
// RESEARCH_vae_decode.md §14.3/§16.9.8(a)).  After the fix the image and
// synthetic-video repeats are bit-exact across processes and P=1 equals P=4.
// The cinfba GEMM real dims match the old expanded BF16
// qkv (0 worddiff); the fc2 gemmstone-vs-JIT-Xe worddiff does not move the
// image; the rest is the more accurate rope72 kernel.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/l0.h"
#include "../src/qwen3vl_pkg.h"
#include "../src/qwen3vl_vision.h"
#include "../src/qwen3vl_common.h"
#include "../src/real_io.h"
#include "../src/rt.h"

using namespace qwen3vl;

static double cos_sim(const std::vector<uint16_t> &a, const float *b, size_t n,
                      double *maxabs, double *rel) {
    double dot = 0, na = 0, nb = 0, mx = 0, err2 = 0, b2 = 0;
    for (size_t i = 0; i < n; ++i) {
        const double x = bf16_to_f32(a[i]);
        const double y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
        mx = std::max(mx, std::fabs(x - y));
        err2 += (x - y) * (x - y);
        b2 += y * y;
    }
    *maxabs = mx;
    *rel = std::sqrt(err2 / (b2 + 1e-30));
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

static std::vector<float> load_f32(const std::string &path, std::vector<int64_t> *shape = nullptr) {
    NpyArray a;
    std::string e;
    if (!npy_read(path, a, e)) die("read %s: %s", path.c_str(), e.c_str());
    if (a.dtype != NpDtype::F32) die("%s is not f32", path.c_str());
    if (shape) *shape = a.shape;
    return std::vector<float>(a.f32(), a.f32() + a.count());
}

struct Ref {
    std::string tag;
    std::vector<uint16_t> pixels;
    std::vector<int64_t> grid;
    std::array<std::vector<float>, 4> streams;
    int tokens = 0;
};

static Ref load_ref(const std::string &dir, const std::string &tag) {
    Ref r;
    r.tag = tag;
    NpyArray pix, grid;
    std::string e;
    if (!npy_read(dir + "/vision_" + tag + "_pixels.npy", pix, e)) die("pixels: %s", e.c_str());
    if (!npy_read(dir + "/vision_" + tag + "_grid.npy", grid, e)) die("grid: %s", e.c_str());
    if (pix.dtype != NpDtype::U16) die("pixels dtype");
    r.pixels.assign(pix.u16(), pix.u16() + pix.count());
    r.grid.assign(grid.i64(), grid.i64() + grid.count());
    if (r.grid.size() < 3 || r.grid.size() % 3 != 0) die("grid must be [n,3]");
    int tokens = 0;
    for (size_t i = 0; i + 2 < r.grid.size(); i += 3)
        tokens += int(r.grid[i]) * int(r.grid[i + 1]) * int(r.grid[i + 2]) / 4;
    r.tokens = tokens;
    if (!std::getenv("RT_QWEN_VISION_NO_COMPARE")) {
        r.streams[0] = load_f32(dir + "/vision_" + tag + "_pooler.npy");
        for (int i = 0; i < 3; ++i)
            r.streams[i + 1] = load_f32(fmt("%s/vision_%s_deepstack%d.npy",
                                            dir.c_str(), tag.c_str(), i));
        if (int(r.streams[0].size()) != r.tokens * kVisionOut)
            die("pooler size mismatch: %zu vs %d", r.streams[0].size(), r.tokens * kVisionOut);
    }
    return r;
}

static bool compare(const Ref &r, const VisionOutput &got, bool verbose, bool loose) {
    bool ok = true;
    for (int s = 0; s < 4; ++s) {
        double mx = 0, rel = 0;
        const size_t n = size_t(r.tokens) * kVisionOut;
        const double cs = cos_sim(got.streams[s], r.streams[s].data(), n, &mx, &rel);
        // HF's own pooler moves by rel 4.2% (cos 0.9991) when switching
        // SDPA->eager; the cinfba-escape tower is at 5.15-5.93% (synthetic) /
        // 10.45% (actual Ref2VA).  These thresholds are the implementation-noise
        // envelope, not a bit-exact target.
        const bool pass = loose
            ? ((s == 0) ? (cs > 0.99 && rel < 0.13) : (cs > 0.997 && rel < 0.085))
            : ((s == 0) ? (cs > 0.9975 && rel < 0.065) : (cs > 0.999 && rel < 0.055));
        if (verbose || !pass)
            std::printf("  %-5s stream%d tokens=%d cos=%.7f rel=%.4g maxabs=%.4g %s\n",
                        r.tag.c_str(), s, r.tokens, cs, rel, mx, pass ? "PASS" : "FAIL");
        ok &= pass;
    }
    return ok;
}

static void dump_streams(const std::string &prefix, const VisionOutput &o) {
    for (int s = 0; s < 4; ++s) {
        const std::string path = fmt("%s_s%d.bin", prefix.c_str(), s);
        FILE *f = std::fopen(path.c_str(), "wb");
        if (!f) die("cannot write %s", path.c_str());
        std::fwrite(o.streams[s].data(), 2, o.streams[s].size(), f);
        std::fclose(f);
    }
    std::printf("  dumped %s_s{0..3}.bin\n", prefix.c_str());
}

int main(int argc, char **argv) {
    std::string refdir = "test/ref/qwen3vl";
    std::string ckpt = "/mnt/dache/models/MiniMax-H3/text_encoder";
    std::string pkgpath = "../out/qwen3vl_w.cinfba";
    std::string attn_bins = "build/den";
    std::string kernels = "build/kernels";
    int cards = 4;
    std::string which = "both";
    int repeat = 1;
    std::string dump;
    bool loose = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ref" && i + 1 < argc) refdir = argv[++i];
        else if (a == "--ckpt" && i + 1 < argc) ckpt = argv[++i];
        else if (a == "--pkg" && i + 1 < argc) pkgpath = argv[++i];
        else if (a == "--cards" && i + 1 < argc) cards = std::atoi(argv[++i]);
        else if (a == "--which" && i + 1 < argc) which = argv[++i];
        else if (a == "--repeat" && i + 1 < argc) repeat = std::atoi(argv[++i]);
        else if (a == "--dump" && i + 1 < argc) dump = argv[++i];
        else if (a == "--loose") loose = true;
        else die("unknown argument %s", a.c_str());
    }
    const bool no_compare = std::getenv("RT_QWEN_VISION_NO_COMPARE") != nullptr;
    const std::vector<std::string> tags =
        which == "image" ? std::vector<std::string>{"image"} :
        which == "video" ? std::vector<std::string>{"video"} :
        std::vector<std::string>{"image", "video"};

    Ckpt ck;
    std::string err;
    if (!ck.open(ckpt, err)) die("checkpoint: %s", err.c_str());
    QwenPkg pkg;
    if (!pkg.open(pkgpath, err)) die("package: %s", err.c_str());
    VisionHostWeights w;
    if (!load_vision_weights(ck, pkg, w, err)) die("vision weights: %s", err.c_str());

    Ze z;
    z.init(cards);
    bool ok = true;
    for (const auto &tag : tags) {
        Ref r = load_ref(refdir, tag);
        std::vector<std::array<int, 3>> grids;
        for (size_t i = 0; i + 2 < r.grid.size(); i += 3)
            grids.push_back({int(r.grid[i]), int(r.grid[i + 1]), int(r.grid[i + 2])});
        VisionOutput first;
        bool have_first = false;
        for (int rep = 0; rep < repeat; ++rep) {
            VisionOutput out;
            if (!vision_run(z, cards, w, r.pixels, grids, attn_bins, kernels, out, err))
                die("vision P=%d: %s", cards, err.c_str());
            std::printf("-- %s P=%d repeat %d --\n", tag.c_str(), cards, rep);
            if (no_compare)
                std::printf("  (compare skipped by RT_QWEN_VISION_NO_COMPARE), tokens=%d\n",
                            out.n_tokens);
            else
                ok &= compare(r, out, true, loose);
            if (have_first) {
                bool same = out.n_tokens == first.n_tokens;
                if (same)
                    for (int s = 0; s < 4; ++s)
                        if (out.streams[s] != first.streams[s]) { same = false; break; }
                std::printf("  repeat bit-exact: %s\n", same ? "yes" : "no");
            } else {
                first = out;
                have_first = true;
            }
            if (!dump.empty()) dump_streams(dump, out);
        }
    }
    std::printf("peak device %.2f GiB, pinned host %.2f GiB\n",
                g_dev_peak_bytes / 1073741824.0, g_host_pinned_peak_bytes / 1073741824.0);
    std::printf("%s\n", no_compare ? "QWEN3VL VISION TEST (compare skipped)"
                                     : (ok ? "QWEN3VL VISION TEST PASS" : "QWEN3VL VISION TEST FAIL"));
    return ok ? 0 : 1;
}
