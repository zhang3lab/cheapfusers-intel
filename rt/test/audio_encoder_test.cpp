// audio_encoder_test.cpp -- fixed-tensor native audio VAE encoder vs diffusers.
//
//   ./build/audio_encoder_test --audio wav.npy [--ref-mean mean.npy]
//                              [--ref-rows rows.npy] [--card 0]
//                              [--out-mean out_mean.npy] [--out-rows out_rows.npy]
//
// wav.npy is f32 [batch, samples] at 32 kHz (batch=2 for stereo).  The reference
// is AutoencoderKLMiniMaxH3Audio.encode(...).latent_dist.mode(), plus the
// channel-major normalized rows that the packed layout consumes.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/audio_encode.h"
#include "../src/l0.h"
#include "../src/real_io.h"
#include "../src/rt.h"

struct Metrics { double cos = 0, rel = 0, maxabs = 0; };

static Metrics compare(const std::vector<float> &a, const std::vector<float> &b) {
    Metrics m;
    double dot = 0, na = 0, nb = 0, e2 = 0, b2 = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = a[i], y = b[i];
        dot += x * y; na += x * x; nb += y * y; e2 += (x - y) * (x - y); b2 += y * y;
        m.maxabs = std::max(m.maxabs, std::fabs(x - y));
    }
    m.cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-300);
    m.rel = std::sqrt(e2 / (b2 + 1e-300));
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
    std::string wav_path, ref_mean_path, ref_rows_path, out_mean_path, out_rows_path, out_trunk_path;
    std::string audio_dir = "/mnt/dache/models/MiniMax-H3/audio_vae";
    int card = 0;
    bool normalize_rows = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--audio" && i + 1 < argc) wav_path = argv[++i];
        else if (a == "--ref-mean" && i + 1 < argc) ref_mean_path = argv[++i];
        else if (a == "--ref-rows" && i + 1 < argc) ref_rows_path = argv[++i];
        else if (a == "--out-mean" && i + 1 < argc) out_mean_path = argv[++i];
        else if (a == "--out-rows" && i + 1 < argc) out_rows_path = argv[++i];
        else if (a == "--out-trunk" && i + 1 < argc) out_trunk_path = argv[++i];
        else if (a == "--audio-vae" && i + 1 < argc) audio_dir = argv[++i];
        else if (a == "--card" && i + 1 < argc) card = std::atoi(argv[++i]);
        else if (a == "--no-normalize") normalize_rows = false;
        else die("unknown argument %s", a.c_str());
    }
    if (wav_path.empty()) die("--audio is required");
    std::vector<int64_t> ws;
    auto wav = load_f32(wav_path, ws);
    if (ws.size() != 2) die("audio must be [batch,samples] f32");
    const int batch = int(ws[0]), samples = int(ws[1]);
    if (size_t(batch) * samples != wav.size()) die("audio shape mismatch");

    audio::EncoderOptions opt;
    opt.card = card;
    opt.normalize_rows = normalize_rows;
    opt.keep_trunk = !out_trunk_path.empty();
    audio::EncoderOutput out;
    audio::EncoderStats st;
    std::string err;
    Ze z;
    z.init(std::max(1, card + 1));
    if (!audio::encode_audio(z, audio_dir, wav.data(), batch, samples, opt, out, st, err))
        die("encode_audio: %s", err.c_str());
    std::printf("encoded audio %d x %d (padded %d): latent [%d,32,%d]\n",
                batch, samples, st.padded_samples, batch, out.latent_frames);
    std::printf("  weights %.2f s, init %.2f s, conv %.2f s, pre_block %.2f s\n",
                st.weights_s, st.init_s, st.conv_s, st.pre_s);

    bool ok = true;
    if (!ref_mean_path.empty()) {
        std::vector<int64_t> rs;
        auto ref = load_f32(ref_mean_path, rs);
        if (rs.size() != 3 || rs[0] != batch || rs[1] != 32 || rs[2] != out.latent_frames)
            die("mean reference shape mismatch");
        const Metrics m = compare(out.mean, ref);
        const bool pass = m.cos > 0.9999 && m.rel < 0.01;
        std::printf("  mean   cos=%.9f rel=%.4g maxabs=%.4g %s\n", m.cos, m.rel,
                    m.maxabs, pass ? "PASS" : "FAIL");
        ok &= pass;
    }
    if (!ref_rows_path.empty()) {
        std::vector<int64_t> rs;
        auto ref = load_f32(ref_rows_path, rs);
        if (rs.size() != 2 || rs[0] != batch * out.latent_frames || rs[1] != 32)
            die("rows reference shape mismatch");
        if (out.rows.size() != ref.size()) die("rows size mismatch");
        const Metrics m = compare(out.rows, ref);
        const bool pass = m.cos > 0.9999 && m.rel < 0.01;
        std::printf("  rows   cos=%.9f rel=%.4g maxabs=%.4g %s\n", m.cos, m.rel,
                    m.maxabs, pass ? "PASS" : "FAIL");
        ok &= pass;
    }
    if (!out_trunk_path.empty()) {
        std::string e;
        if (!npy_write_f32(out_trunk_path, out.trunk.data(),
                           {batch, 2048, out.latent_frames}, e))
            die("write trunk: %s", e.c_str());
        std::printf("  wrote %s\n", out_trunk_path.c_str());
    }
    if (!out_mean_path.empty()) {
        std::string e;
        if (!npy_write_f32(out_mean_path, out.mean.data(),
                           {batch, 32, out.latent_frames}, e))
            die("write mean: %s", e.c_str());
        std::printf("  wrote %s\n", out_mean_path.c_str());
    }
    if (!out_rows_path.empty()) {
        if (out.rows.empty()) die("rows were not produced (--no-normalize)");
        std::string e;
        if (!npy_write_f32(out_rows_path, out.rows.data(),
                           {batch * out.latent_frames, 32}, e))
            die("write rows: %s", e.c_str());
        std::printf("  wrote %s\n", out_rows_path.c_str());
    }
    std::printf("%s\n", ok ? "AUDIO ENCODER TEST PASS" : "AUDIO ENCODER TEST FAIL");
    return ok ? 0 : 1;
}
