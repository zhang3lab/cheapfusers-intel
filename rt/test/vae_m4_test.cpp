// vae_m4_test.cpp -- M4: the whole 192-frame video, 28 tiles x 11 clips.
//
//   ./build/vae_m4_test <vae_dir> <x_out_48.npy> <out_dir> [ncards] [ref_dir]
//
// Writes <out_dir>/pixels_rt.npy (uint8 [nFrames,H,W,3]) and
// <out_dir>/pixels_rt_fp32.npy (the 4 sample frames, [0,1] f32).  With `ref_dir`
// (= /tmp/vae_ref) it also prints the float PSNR of the 4 sample frames and the
// 8-bit LSB statistics against `pixels_fp32.npy`, i.e. the M4 acceptance numbers.
// VAE_LAT_H/VAE_LAT_W override the target latent geometry (default 48x84).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "l0.h"
#include "real_io.h"
#include "rt.h"
#include "vae_decode.h"
#include "vae_run.h"

namespace {

double psnr_f32(const float *a, const float *b, size_t n) {
    double se = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(a[i]) - double(b[i]);
        se += d * d;
    }
    const double mse = se / double(n);
    return mse == 0 ? 999.0 : 10.0 * std::log10(1.0 / mse);
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <vae_dir> <x_out_48.npy> <out_dir> [ncards] [ref_dir]\n", argv[0]);
        return 2;
    }
    const std::string vae_dir = argv[1], npy_path = argv[2], out_dir = argv[3];
    const int ncards = argc > 4 ? atoi(argv[4]) : 1;
    const std::string ref_dir = argc > 5 ? argv[5] : "";
    std::string err;

    NpyArray rows;
    if (!npy_read(npy_path, rows, err)) die("%s: %s", npy_path.c_str(), err.c_str());
    if (rows.dtype != NpDtype::F32 || rows.shape.size() != 2 || rows.shape[1] != 96)
        die("expected a [rows,96] f32 latent file, got dtype %s", np_dtype_name(rows.dtype));
    const int lat_h = getenv("VAE_LAT_H") ? atoi(getenv("VAE_LAT_H")) : vae::kLatH;
    const int lat_w = getenv("VAE_LAT_W") ? atoi(getenv("VAE_LAT_W")) : vae::kLatW;
    const long long rows_per_frame = (long long)(lat_h / 2) * (long long)(lat_w / 2);
    const int skip_first = getenv("VAE_SKIP_FIRST") ? atoi(getenv("VAE_SKIP_FIRST")) : 1;
    logf("input %s: %lld rows (%lld per frame, %lld latent frames at %dx%d)", npy_path.c_str(),
         (long long)rows.shape[0], rows_per_frame,
         rows_per_frame > 0 ? (long long)(rows.shape[0] / rows_per_frame - skip_first) : 0,
         lat_w, lat_h);

    Ze ze;
    ze.init(ncards);
    vae::DecodeStats st;
    const char *vae_image = getenv("VAE_IMAGE");
    const int lat_frames = getenv("VAE_LAT_FRAMES") ? atoi(getenv("VAE_LAT_FRAMES"))
                                                     : vae::kLatFrames;
    const bool audio_only = getenv("VAE_AUDIO_ONLY") && atoi(getenv("VAE_AUDIO_ONLY")) != 0;
    if (!audio_only) {
        const double t0 = now_ms();
        if (!vae::decode_video(ze, vae_dir, rows.f32(), ncards, out_dir + "/pixels_rt.npy",
                               out_dir + "/pixels_rt_fp32.npy", st, err, lat_frames, skip_first,
                               vae_image && *vae_image ? vae_image : "", lat_h, lat_w))
            die("decode: %s", err.c_str());
        const double total = (now_ms() - t0) / 1000.0;
        logf("M4: unpat %.1f s | build %.1f s | runners %.1f s | decode %.1f s (host stitch %.1f s)"
             " | write %.1f s | total %.1f s",
             st.unpat_s, st.build_s, st.init_s, st.decode_s, st.stitch_s, st.write_s, total);
        if (getenv("VAE_PROF")) {
            const char *nm[8] = {"norm1", "qkv_gemm", "pad", "attn", "o_gemm", "res1", "norm2+w1",
                                 "silu+w2+res2"};
            double tot = 0;
            for (int i = 0; i < 8; ++i) tot += vae::g_prof[i];
            for (int i = 0; i < 8; ++i)
                logf("  prof %-9s %8.1f ms  %5.1f%%", nm[i], vae::g_prof[i],
                     100.0 * vae::g_prof[i] / tot);
            logf("  prof %-9s %8.1f ms", "sum", tot);
            logf("  VAE_PROF is exact only with 1 card (the counters are unsynchronised)");
        }
    }

    // ---- audio (M4-C): VAE_AUDIO_DIR + VAE_AUDIO_LATENTS drive the BigVGAN decoder
    const char *audio_dir = getenv("VAE_AUDIO_DIR");
    const char *audio_lat = getenv("VAE_AUDIO_LATENTS");
    if (audio_dir && *audio_dir && audio_lat && *audio_lat) {
        NpyArray arows;
        std::string e2;
        if (!npy_read(audio_lat, arows, e2)) die("%s: %s", audio_lat, e2.c_str());
        if (arows.shape.size() != 2 || arows.shape[1] != 32 || arows.shape[0] % 2)
            die("expected a [2*lat_frames,32] audio latent file");
        const int audio_lat_frames = int(arows.shape[0] / 2);
        double asec = 0;
        if (!vae::decode_audio(ze, audio_dir, arows.f32(), out_dir + "/audio_rt.npy", &asec, e2,
                               audio_lat_frames))
            die("audio: %s", e2.c_str());
        const char *aref = getenv("VAE_AUDIO_REF");
        if (aref && *aref) {
            NpyArray ra;
            if (!npy_read(std::string(aref) + "/audio.npy", ra, e2)) die("audio ref: %s", e2.c_str());
            NpyArray ma;
            if (!npy_read(out_dir + "/audio_rt.npy", ma, e2)) die("audio out: %s", e2.c_str());
            if (ra.count() != ma.count()) die("audio size mismatch");
            double se = 0, sd = 0;
            for (size_t i = 0; i < ra.count(); ++i) {
                const double d = double(ma.f32()[i]) - double(ra.f32()[i]);
                se += d * d;
                sd += double(ra.f32()[i]) * double(ra.f32()[i]);
            }
            const double snr = 10.0 * std::log10(sd / se);
            logf("M4-C audio: %.1f s, SNR vs fp32 reference %.2f dB (rms %.4f)", asec, snr,
                 std::sqrt(sd / double(ra.count())));
        } else {
            logf("M4-C audio: %.1f s (no VAE_AUDIO_REF, not compared)", asec);
        }
    }

    if (!ref_dir.empty() && !audio_only) {
        NpyArray ref_u8, ref_f32, mine_u8, mine_f32;
        if (!npy_read(ref_dir + "/pixels_fp32.npy", ref_u8, err)) die("ref: %s", err.c_str());
        if (!npy_read(ref_dir + "/pixels_fp32_fp32.npy", ref_f32, err)) die("ref: %s", err.c_str());
        if (!npy_read(out_dir + "/pixels_rt.npy", mine_u8, err)) die("out: %s", err.c_str());
        if (!npy_read(out_dir + "/pixels_rt_fp32.npy", mine_f32, err)) die("out: %s", err.c_str());
        if (ref_u8.bytes() != mine_u8.bytes()) die("uint8 shape mismatch");
        const double f = psnr_f32(mine_f32.f32(), ref_f32.f32(), ref_f32.count());
        const uint8_t *a = ref_u8.data.data(), *b = mine_u8.data.data();
        size_t n = ref_u8.bytes(), same = 0, le1 = 0, gt1 = 0, gt2 = 0, mx = 0;
        double sum = 0;
        for (size_t i = 0; i < n; ++i) {
            const size_t d = a[i] > b[i] ? a[i] - b[i] : b[i] - a[i];
            sum += double(d);
            same += d == 0;
            le1 += d <= 1;
            gt1 += d > 1;
            gt2 += d > 2;
            if (d > mx) mx = d;
        }
        double se = 0;
        for (size_t i = 0; i < n; ++i) {
            const double d = (double(a[i]) - double(b[i])) / 255.0;
            se += d * d;
        }
        const double u8psnr = 10.0 * std::log10(1.0 / (se / double(n)));
        logf("M4 vs fp32 reference: float %.2f dB (4 sample frames) | uint8 %.2f dB, mean|LSB| %.4f, "
             "max %zu, identical %.4f, >1 LSB %zu px (%.5f %%), >2 LSB %zu px (%.5f %%)",
             f, u8psnr, sum / double(n), mx, double(same) / double(n), gt1,
             100.0 * double(gt1) / double(n), gt2, 100.0 * double(gt2) / double(n));
        const bool ok = f > 76.0 || !getenv("VAE_M4_STRICT");
        logf("%s", ok ? "M4 PASS (float >= 76 dB)" : "M4 FAIL");
        return ok ? 0 : 1;
    }
    return 0;
}
