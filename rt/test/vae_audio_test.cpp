// vae_audio_test.cpp -- M4-C: the audio VAE decoder against the fp32 reference.
//
//   ./build/vae_audio_test <audio_vae_dir> <ref_dir> [out_dir]
//
// <ref_dir> is `vae_ref_audio.py`'s output: `lat.npy` (the denormalised [2,32,320]
// latents), `stages/<module>.npy` (one fp32 array per decoder module) and
// `audio.npy` ([2,1,256000]).  Every stage the runner reaches is compared with its
// reference and the final waveform SNR is the acceptance number (>= 60 dB).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "audio_run.h"
#include "audio_weights.h"
#include "gemm.h"
#include "l0.h"
#include "real_io.h"
#include "rt.h"

namespace {

double snr_db(const float *a, const float *b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(a[i]) - double(b[i]);
        num += d * d;
        den += double(b[i]) * double(b[i]);
    }
    return num == 0 ? 999.0 : 10.0 * std::log10(den / num);
}

struct Cmp {
    std::string ref_dir;
    int shown = 0, missing = 0;
    double worst = 999.0;
    std::string worst_name;
    bool verbose = false;

    void operator()(const char *tag, const float *host, size_t n) {
        NpyArray ref;
        std::string err;
        const std::string path = ref_dir + "/stages/" + tag + ".npy";
        if (!npy_read(path, ref, err)) {
            ++missing;
            if (verbose) logf("  %-56s (no reference)", tag);
            return;
        }
        if (ref.count() != n) {
            logf("  %-56s SIZE MISMATCH ref %lld vs %lld", tag, (long long)ref.count(),
                 (long long)n);
            return;
        }
        const double s = snr_db(host, ref.f32(), n);
        if (s < worst) {
            worst = s;
            worst_name = tag;
        }
        if (s < 60.0 || verbose)
            logf("  %-56s SNR %7.2f dB  (%lld values)", tag, s, (long long)n);
        ++shown;
    }
};

}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <audio_vae_dir> <ref_dir> [out_dir] [verbose]\n", argv[0]);
        return 2;
    }
    const std::string audio_dir = argv[1], ref_dir = argv[2];
    const std::string out_dir = argc > 3 ? argv[3] : "";
    std::string err;

    NpyArray lat;
    if (!npy_read(ref_dir + "/lat.npy", lat, err)) die("lat: %s", err.c_str());
    if (lat.dtype != NpDtype::F32 || lat.count() != size_t(audio::kAudioCh) * 32 * 320)
        die("lat.npy shape %lld", (long long)lat.count());

    Ze ze;
    ze.init(1);
    Card &card = ze.cards[0];
    Gemm g;
    g.init(card, ze.driver, ze.ctx);

    audio::Runner R;
    const double t0 = now_ms();
    if (!R.init(ze, card, g, audio_dir, "build/kernels/audio_dg2.bin", err))
        die("audio runner: %s", err.c_str());

    Cmp cmp;
    cmp.ref_dir = ref_dir;
    cmp.verbose = argc > 4;
    std::vector<float> out(size_t(audio::kAudioCh) * audio::kAudioLen);
    const char *dump_dir = getenv("AUDIO_DUMP_DIR");
    const bool no_stage = getenv("AUDIO_NO_STAGE") != nullptr;
    if (!no_stage) R.on_stage = [&](const char *tag, const float *dev, int C, int L) {
        std::vector<float> hv;
        R.read(dev, C, L, hv);
        cmp(tag, hv.data(), hv.size());
        if (dump_dir && *dump_dir) {
            std::string e2;
            if (!npy_write_f32(std::string(dump_dir) + "/" + tag + ".npy", hv.data(), {2, C, L}, e2))
                logf("  dump %s: %s", tag, e2.c_str());
        }
    };
    const double t1 = now_ms();
    R.decode(lat.f32(), out.data());
    const double t2 = now_ms();

    // final waveform: [2][256000] vs the reference's [2][1][256000]
    NpyArray ref_audio;
    if (!npy_read(ref_dir + "/audio.npy", ref_audio, err)) die("audio.npy: %s", err.c_str());
    if (ref_audio.count() != out.size()) die("audio.npy size mismatch");
    const double final_snr = snr_db(out.data(), ref_audio.f32(), out.size());
    logf("audio: conv %.2f s | alias-free %.2f s | add/scale/copy %.2f s | total %.2f s",
         R.acc_conv / 1000.0, R.acc_af / 1000.0, R.acc_misc / 1000.0, (t2 - t1) / 1000.0);
    logf("audio:   alias-free split: upsample %.2f s, snake %.2f s, lowpass %.2f s",
         R.acc_up / 1000.0, R.acc_snake / 1000.0, R.acc_dn / 1000.0);
    logf("audio: runner up %.1f s, decode %.1f s, %d stages compared (%d without reference)",
         (t1 - t0) / 1000.0, (t2 - t1) / 1000.0, cmp.shown, cmp.missing);
    logf("audio: worst stage %s (%.2f dB); final waveform SNR %.2f dB", cmp.worst_name.c_str(),
         cmp.worst, final_snr);
    if (!out_dir.empty()) {
        if (!npy_write_f32(out_dir + "/audio_rt.npy", out.data(), {2, 1, 256000}, err))
            die("write: %s", err.c_str());
        logf("wrote %s/audio_rt.npy", out_dir.c_str());
    }
    const bool ok = final_snr > 60.0 && cmp.worst > 40.0;
    logf("%s", ok ? "M4-C PASS (SNR >= 60 dB)" : "M4-C FAIL");
    return ok ? 0 : 1;
}
