// vae_encoder_test.cpp -- fixed-tensor native video VAE encoder vs diffusers.
//
//   ./build/vae_encoder_test --pixels pixels_norm.npy [--ref latent.npy]
//                            [--ref-moments moments.npy] [--cards 4]
//                            [--mean] [--out latent_rt.npy]
//
// `pixels_norm.npy` is f32 [3, frames, height, width] already in the VAE's
// ImageNet-normalized pixel space.  The reference files are captured from
// diffusers' AutoencoderKLMiniMaxH3 encoder (`encoder.*` + `quant_conv.*`) in
// fp32 with the released geometry; the test reports cosine/relative/max-abs
// errors for the raw 48-channel moments and the final normalized 24-channel
// sample.  A final latent normally needs the same small tolerance as the
// reference VAE itself: CPU thread-count/GN reduction order moves it slightly,
// and the official path rounds the posterior sample to fp16.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/l0.h"
#include "../src/real_io.h"
#include "../src/rt.h"
#include "../src/vae_encode.h"

using namespace vae;

struct Metrics {
    double cos = 0, rel = 0, maxabs = 0;
};

static Metrics compare(const std::vector<float> &got, const std::vector<float> &ref) {
    Metrics m;
    double dot = 0, ng = 0, nr = 0, err2 = 0, r2 = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double a = got[i], b = ref[i];
        dot += a * b; ng += a * a; nr += b * b;
        err2 += (a - b) * (a - b); r2 += b * b;
        m.maxabs = std::max(m.maxabs, std::fabs(a - b));
    }
    m.cos = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-300);
    m.rel = std::sqrt(err2 / (r2 + 1e-300));
    return m;
}

static std::vector<float> load_f32(const std::string &path, std::vector<int64_t> &shape) {
    NpyArray a;
    std::string e;
    if (!npy_read(path, a, e)) die("read %s: %s", path.c_str(), e.c_str());
    if (a.dtype != NpDtype::F32) die("%s is not f32", path.c_str());
    shape = a.shape;
    return std::vector<float>(a.f32(), a.f32() + a.count());
}

int main(int argc, char **argv) {
    std::string pixels_path, ref_path, ref_mom_path, out_path;
    std::string vae_dir = "/mnt/dache/models/MiniMax-H3/vae";
    int cards = 1;
    uint64_t seed = 42;
    bool mean = false;
    bool compare_latent = true;
    bool tiling = true;
    bool round_f16 = true;
    bool normalize = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--pixels" && i + 1 < argc) pixels_path = argv[++i];
        else if (a == "--ref" && i + 1 < argc) ref_path = argv[++i];
        else if (a == "--ref-moments" && i + 1 < argc) ref_mom_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--vae" && i + 1 < argc) vae_dir = argv[++i];
        else if (a == "--cards" && i + 1 < argc) cards = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--mean") mean = true;
        else if (a == "--no-compare") compare_latent = false;
        else if (a == "--no-tiling") tiling = false;
        else if (a == "--no-f16") round_f16 = false;
        else if (a == "--no-normalize") normalize = false;
        else die("unknown argument %s", a.c_str());
    }
    if (pixels_path.empty()) die("--pixels is required");
    std::vector<int64_t> ps;
    auto pixels = load_f32(pixels_path, ps);
    if (ps.size() != 4 || (ps[0] != 3 && ps[1] != 3))
        die("pixels must be [3,F,H,W] (or [F,3,H,W]) f32");
    bool nchw = ps[0] == 3;
    if (!nchw) die("pixels must be NCHW [3,F,H,W]");
    const int frames = int(ps[1]), height = int(ps[2]), width = int(ps[3]);
    if (size_t(frames) * 3 * height * width != pixels.size()) die("pixels shape mismatch");

    EncoderOptions opt;
    opt.cards = cards;
    opt.seed = seed;
    opt.posterior = mean ? PosteriorMode::Mean : PosteriorMode::Sample;
    opt.keep_moments = !ref_mom_path.empty();
    opt.use_tiling = tiling;
    opt.round_to_f16 = round_f16;
    opt.normalize = normalize;
    EncoderOutput out;
    EncoderStats st;
    std::string err;
    Ze z;
    z.init(cards);
    if (!encode_video(z, vae_dir, pixels.data(), frames, height, width, opt, out, st, err))
        die("encode_video: %s", err.c_str());
    std::printf("encoded %dx%dx%d: latency=%d cards=%d tiles=%d chunks=%d\n",
                frames, height, width, out.latent_frames, st.cards, st.tiles, st.chunks);
    std::printf("  weights %.2f s, init %.2f s, encode %.2f s, stitch %.2f s, post %.2f s\n",
                st.weights_s, st.init_s, st.encode_s, st.stitch_s, st.post_s);
    std::printf("  latent shape [24,%d,%d,%d], moments [48,%d,%d,%d]\n",
                out.latent_frames, out.height, out.width, out.latent_frames, out.height, out.width);

    bool ok = true;
    if (!ref_mom_path.empty()) {
        std::vector<int64_t> ms;
        auto refm = load_f32(ref_mom_path, ms);
        if (ms.size() != 4 || ms[0] != 48 || ms[1] != out.latent_frames ||
            ms[2] != out.height || ms[3] != out.width)
            die("moments reference shape mismatch");
        if (out.moments.size() != refm.size()) die("moments size mismatch");
        const Metrics m = compare(out.moments, refm);
        const bool pass = m.cos > 0.9999 && m.rel < 0.01;
        std::printf("  moments cos=%.9f rel=%.4g maxabs=%.4g %s\n", m.cos, m.rel,
                    m.maxabs, pass ? "PASS" : "FAIL");
        ok &= pass;
    }
    if (compare_latent && !ref_path.empty()) {
        std::vector<int64_t> rs;
        auto ref = load_f32(ref_path, rs);
        if (rs.size() != 4 || rs[0] != 24 || rs[1] != out.latent_frames ||
            rs[2] != out.height || rs[3] != out.width)
            die("latent reference shape mismatch");
        if (out.latents.size() != ref.size()) die("latent size mismatch");
        const Metrics m = compare(out.latents, ref);
        // These envelopes are for the FP32 native oneDNN encoder against the
        // fp32 diffusers reference; the official posterior sample is rounded to
        // f16, so the reference itself is not bit-exact across PyTorch builds.
        const bool pass = m.cos > 0.9999 && m.rel < 0.02;
        std::printf("  latent  cos=%.9f rel=%.4g maxabs=%.4g %s\n", m.cos, m.rel,
                    m.maxabs, pass ? "PASS" : "FAIL");
        ok &= pass;
    }
    if (!out_path.empty()) {
        std::string e;
        if (!npy_write_f32(out_path, out.latents.data(),
                           {24, out.latent_frames, out.height, out.width}, e))
            die("write %s: %s", out_path.c_str(), e.c_str());
        std::printf("  wrote %s\n", out_path.c_str());
    }
    std::printf("%s\n", ok ? "VAE ENCODER TEST PASS" : "VAE ENCODER TEST FAIL");
    return ok ? 0 : 1;
}
