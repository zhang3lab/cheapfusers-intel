// vae_decode.cpp -- M4: the reference's spatial tiling + host `_stitch_tiles`.
#include "vae_decode.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "audio_run.h"
#include "gemm.h"
#include "raw_vec.h"
#include "real_io.h"
#include "rt.h"
#include "vae_run.h"
#include "vae_weights.h"

namespace vae {
namespace {

constexpr int kTilesY = 4, kTilesX = 7, kTiles = kTilesY * kTilesX;
constexpr int kFrameW = kLatW * kRatio;   // 1344
constexpr int kFrameH = kLatH * kRatio;   // 768
constexpr size_t kTileFloats = size_t(kTileFrames) * kTilePixels * 3;
constexpr size_t kFrameFloats = size_t(kTilePixels) * 3;

// The reference's `_split_tiles(length, 256, 64)`, in pixel space (see
// RESEARCH_vae_decode §3.2): 7 columns and 4 rows, every boundary latent-aligned.
const int kYStart[kTilesY] = {0, 160, 336, 512};
const int kYOver[kTilesY - 1] = {96, 80, 80};
const int kXStart[kTilesX] = {0, 176, 352, 528, 704, 896, 1088};
const int kXOver[kTilesX - 1] = {80, 80, 80, 80, 64, 64};

// ImageNet denormalisation, then the reference's (x*255).round() (half to even).
const float kPixelMean[3] = {0.485f, 0.456f, 0.406f};
const float kPixelStd[3] = {0.229f, 0.224f, 0.225f};
constexpr int kMaxOver = 96;                      // max overlap rows/cols (x overlap is 80/64)

struct Stitch {
    UninitVec<uint8_t> *out = nullptr;
    UninitVec<float> *sample = nullptr;   // [4][H][W][3] in [0,1], or null
    UninitVec<float> top[kTilesX];        // previous row's raw bottom band
    UninitVec<float> hband, hband_next;   // previous column's raw right band
    int nthreads = 8;
    int nFrames = 0;                        // output frames (runtime; 192 for I2VA)
    int sampleFrame[4] = {0, 64, 128, 191}; // vae_ref_decode.py's 4 reference frames
};

// Pixel conversion of the tile's kept region (parallel over frames).
void convert(const float *cur, int i, int j, int rows_keep, int cols_keep, Stitch &st) {
    const int y0 = kYStart[i], x0 = kXStart[j];
    auto one = [&](int f, int ylo, int yhi) {
        const int s = (f == st.sampleFrame[0]) ? 0 : (f == st.sampleFrame[1]) ? 1
                      : (f == st.sampleFrame[2]) ? 2 : (f == st.sampleFrame[3]) ? 3 : -1;
        for (int y = ylo; y < yhi; ++y) {
            const float *src = cur + (size_t(f) * kTilePixels + size_t(y) * kTilePx) * 3;
            uint8_t *d8 = st.out->data() + ((size_t(f) * kFrameH + y0 + y) * kFrameW + x0) * 3;
            float *df = s >= 0 ? st.sample->data() + ((size_t(s) * kFrameH + y0 + y) * kFrameW + x0) * 3
                               : nullptr;
            for (int x = 0; x < cols_keep; ++x) {
                for (int c = 0; c < 3; ++c) {
                    float v = src[x * 3 + c] * kPixelStd[c] + kPixelMean[c];
                    v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
                    d8[x * 3 + c] = uint8_t(std::nearbyint(v * 255.0f));
                    if (df) df[x * 3 + c] = v;
                }
            }
        }
    };
    const int nt = std::max(1, std::min(st.nthreads, st.nFrames));
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t) {
        const int lo = st.nFrames * t / nt, hi = st.nFrames * (t + 1) / nt;
        th.emplace_back([&one, lo, hi] { for (int f = lo; f < hi; ++f) one(f, 0, kTilePx); });
    }
    for (auto &x : th) x.join();
}

void stitch_tile(Stitch &st, const float *src, int t) {
    const int i = t / kTilesX, j = t % kTilesX;
    float *cur = const_cast<float *>(src);
    const int ve = i > 0 ? kYOver[i - 1] : 0;   // rows blended with the tile above
    const int he = j > 0 ? kXOver[j - 1] : 0;   // cols blended with the tile to the left
    const int hb = i < kTilesY - 1 ? kYOver[i] : 0;   // rows the next row will read
    const int wb = j < kTilesX - 1 ? kXOver[j] : 0;   // cols the next column will read
    // (1) the raw right band first: the vertical blend below touches this tile's
    // top rows, but the reference blends the next column against the *raw* left
    // tile (it reads `tiles[i][j-1]`, not the blended result).
    if (wb) {
        float *dst = st.hband_next.data();
        for (int f = 0; f < st.nFrames; ++f)
            for (int y = 0; y < kTilePx; ++y)
                std::memcpy(dst + ((size_t(f) * kTilePx + y) * wb) * 3,
                            cur + f * kFrameFloats + size_t(y * kTilePx + (kTilePx - wb)) * 3,
                            size_t(wb) * 3 * 4);
    }
    // (2) vertical blend against the previous row's raw bottom band.
    if (ve) {
        const float *above = st.top[j].data();   // [192][ve][256][3]
        for (int f = 0; f < st.nFrames; ++f)
            for (int y = 0; y < ve; ++y) {
                float *d = cur + f * kFrameFloats + size_t(y) * kTilePx * 3;
                const float *a = above + (size_t(f) * ve + y) * kTilePx * 3;
                const float w = float(y) / float(ve), u = 1.0f - w;
                for (int k = 0; k < kTilePx * 3; ++k) d[k] = u * a[k] + w * d[k];
            }
    }
    // (3) save this tile's raw bottom band for the next row (rows [256-hb,256)
    // are untouched by the vertical blend: hb >= 160 > ve).
    if (hb) {
        float *dst = st.top[j].data();
        for (int f = 0; f < st.nFrames; ++f)
            std::memcpy(dst + (size_t(f) * hb) * kTilePx * 3,
                        cur + f * kFrameFloats + size_t(kTilePx - hb) * kTilePx * 3,
                        size_t(hb) * kTilePx * 3 * 4);
    }
    // (4) horizontal blend against the raw band of the tile to the left.
    if (he) {
        const float *left = st.hband.data();   // [192][256][he][3]
        for (int f = 0; f < st.nFrames; ++f)
            for (int y = 0; y < kTilePx; ++y) {
                float *d = cur + f * kFrameFloats + size_t(y) * kTilePx * 3;
                const float *a = left + ((size_t(f) * kTilePx + y) * he) * 3;
                for (int x = 0; x < he; ++x) {
                    const float w = float(x) / float(he), u = 1.0f - w;
                    for (int c = 0; c < 3; ++c) d[x * 3 + c] = u * a[x * 3 + c] + w * d[x * 3 + c];
                }
            }
    }
    std::swap(st.hband, st.hband_next);
    convert(cur, i, j, kTilePx - hb, kTilePx - wb, st);
    (void)kMaxOver;
}

}  // namespace

bool decode_video(Ze &ze, const std::string &vae_dir, const float *rows96, int ncards,
                  const std::string &out_u8, const std::string &out_sample_f32, DecodeStats &st,
                  std::string &err, int lat_frames, int skip_first, const std::string &vae_image) {
    const int nc = std::max(1, std::min<int>(ncards, int(ze.cards.size())));
    st.tiles = kTiles;
    if (lat_frames < 2 || (lat_frames - 2) % 5 != 0) {
        err = "decode_video: " + std::to_string(lat_frames) +
              " latent frames is not a 5n+2 decoder geometry";
        return false;
    }
    if (skip_first < 0) { err = "decode_video: negative skip_first"; return false; }
    const int nClips = (lat_frames - 2) / 5;
    const int nFrames = nClips * kNewFrames + kFrameOverlap;

    double t0 = now_ms();
    std::vector<float> z(size_t(kLatent) * size_t(lat_frames) * kLatH * kLatW);
    unpatchify(rows96, z.data(), lat_frames, skip_first);
    st.unpat_s = (now_ms() - t0) / 1000.0;

    t0 = now_ms();
    VaeWeights w;
    if (!build(vae_dir, w, kBlocks, 32, err, vae_image)) return false;
    st.build_s = (now_ms() - t0) / 1000.0;

    std::vector<std::unique_ptr<Gemm>> gems(nc);
    std::vector<std::unique_ptr<Runner>> runners(nc);
    t0 = now_ms();
    for (int c = 0; c < nc; ++c) {
        gems[c].reset(new Gemm);
        gems[c]->init(ze.cards[c], ze.driver, ze.ctx);
        runners[c].reset(new Runner);
        if (!runners[c]->init(ze, ze.cards[c], *gems[c], w, "build/kernels/vae_dg2.bin", err))
            return false;
    }
    // the GEMM JIT is host CPU work: warm all cards at once
    {
        std::vector<std::thread> wt;
        for (int c = 0; c < nc; ++c) wt.emplace_back([&, c] { runners[c]->warmup(); });
        for (auto &x : wt) x.join();
    }
    st.init_s = (now_ms() - t0) / 1000.0;
    logf("M4: %d card(s), z %.0f MB, weights %.1f s, runners up %.1f s (%.2f GiB device/card)",
         nc, z.size() * 4 / 1e6, st.build_s, st.init_s, g_dev_bytes / double(nc) / 1073741824.0);

    // ---- pass-level scheduling -------------------------------------------------
    // A tile is 6 passes (5 clip pairs + the odd clip) and its passes are strictly
    // sequential, but nothing forces them onto the same card: each pass uploads the
    // 5-frame overlap the previous one produced and downloads its 17 new frames, so
    // the *tile* is assembled on the host.  Distributing the 168 passes over 3 cards
    // (instead of 28 whole tiles -> 10/9/9) removes the 7 % tail (RESEARCH §17.11).
    struct TileState {
        UninitVec<float> frames;     // nFrames x 256 x 256 x 3
        UninitVec<float> ov;         // kFrameOverlap x 256 x 256 x 3
        int next_clip = 0;
        bool busy = false;
    };
    std::vector<TileState> tiles(kTiles);
    for (auto &t : tiles) {
        t.frames.reset(size_t(nFrames) * kTilePixels * 3);
        t.ov.reset(size_t(kFrameOverlap) * kTilePixels * 3);
    }

    UninitVec<uint8_t> out;
    out.reset(size_t(nFrames) * kFrameH * kFrameW * 3);
    UninitVec<float> sample;
    Stitch stc;
    stc.out = &out;
    stc.nFrames = nFrames;
    if (nFrames != 192) {
        const int last = nFrames - 1;
        stc.sampleFrame[0] = 0;
        stc.sampleFrame[1] = last / 3;
        stc.sampleFrame[2] = (2 * last) / 3;
        stc.sampleFrame[3] = last;
    }
    if (!out_sample_f32.empty()) {
        sample.reset(size_t(4) * kFrameH * kFrameW * 3);
        stc.sample = &sample;
    }
    stc.nthreads = std::max(2, std::min(16, int(std::thread::hardware_concurrency()) / 4));
    stc.hband.reset(size_t(nFrames) * kTilePx * 80 * 3);
    stc.hband_next.reset(stc.hband.size());
    for (auto &b : stc.top) b.reset(size_t(nFrames) * kMaxOver * kTilePx * 3);

    std::mutex mu;
    std::condition_variable cv;
    int tiles_done = 0, rot = 0;
    std::atomic<int> failed{0};
    const size_t kPassFloats = size_t(kClipsPerPass * kNewFrames) * kTilePixels * 3;
    const size_t kOvFloats = size_t(kFrameOverlap) * kTilePixels * 3;
    std::vector<Buf> passbuf(nc), ovbuf(nc);
    for (int c = 0; c < nc; ++c) {
        passbuf[c].host_alloc(ze, kPassFloats * 4, "pass_frames");
        ovbuf[c].host_alloc(ze, kOvFloats * 4, "pass_ov");
    }

    const double td = now_ms();
    std::vector<std::thread> th;
    for (int c = 0; c < nc; ++c)
        th.emplace_back([&, c]() {
            Runner &R = *runners[c];
            for (;;) {
                int t = -1, clip0 = 0, np = 0;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    for (;;) {
                        if (tiles_done == kTiles) return;
                        for (int i = 0; i < kTiles; ++i) {
                            const int cand = (rot + i) % kTiles;
                            if (!tiles[cand].busy && tiles[cand].next_clip < nClips) {
                                t = cand;
                                break;
                            }
                        }
                        if (t >= 0) {
                            clip0 = tiles[t].next_clip;
                            np = std::min(kClipsPerPass, nClips - clip0);
                            tiles[t].busy = true;
                            rot = (t + 1) % kTiles;
                            break;
                        }
                        cv.wait(lk);
                    }
                }
                const int i = t / kTilesX, j = t % kTilesX;
                const int th0 = kYStart[i] / kRatio, tw0 = kXStart[j] / kRatio;
                const double tt = now_ms();
                if (clip0 > 0) R.overlap_upload(tiles[t].ov.data());
                R.set_z(z.data(), th0, tw0, clip0, np, lat_frames);
                for (int b = 0; b < kBlocks; ++b) R.block(b);
                R.norm_out_proj();
                for (int k = 0; k < np; ++k)
                    R.tile_blend(k, clip0 + k == 0, k * kClipRows);
                R.pass_read(static_cast<float *>(passbuf[c].p), np * kNewFrames);
                std::memcpy(&tiles[t].frames[size_t(clip0 * kNewFrames) * kTilePixels * 3],
                            passbuf[c].p, size_t(np * kNewFrames) * kTilePixels * 3 * 4);
                R.overlap_read(static_cast<float *>(ovbuf[c].p));
                if (clip0 + np >= nClips)
                    std::memcpy(&tiles[t].frames[size_t(nFrames - kFrameOverlap) * kTilePixels * 3],
                                ovbuf[c].p, kOvFloats * 4);
                else
                    std::memcpy(tiles[t].ov.data(), ovbuf[c].p, kOvFloats * 4);
                logf("  card %d tile %2d (row %d col %d) clips %d+%d %.2f s", c, t, i, j, clip0, np,
                     (now_ms() - tt) / 1000.0);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    tiles[t].busy = false;
                    tiles[t].next_clip += np;
                    if (tiles[t].next_clip >= nClips) ++tiles_done;
                }
                cv.notify_all();
            }
        });
    double stitch_ms = 0;
    for (int t = 0; t < kTiles; ++t) {
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return tiles[t].next_clip >= nClips; });
        }
        const double ts = now_ms();
        stitch_tile(stc, tiles[t].frames.data(), t);
        stitch_ms += now_ms() - ts;
        tiles[t].frames.clear();   // 151 MB back to the OS
    }
    for (auto &x : th) x.join();
    st.decode_s = (now_ms() - td) / 1000.0;
    st.stitch_s = stitch_ms / 1000.0;   // CPU time of the host stitch (inside decode_s)
    if (failed) {
        err = "a card failed";
        return false;
    }

    t0 = now_ms();
    if (!npy_write_u8(out_u8, out.data(), {nFrames, kFrameH, kFrameW, 3}, err)) return false;
    if (stc.sample && !npy_write_f32(out_sample_f32, sample.data(), {4, kFrameH, kFrameW, 3}, err))
        return false;
    st.write_s = (now_ms() - t0) / 1000.0;
    return true;
}

bool decode_audio(Ze &ze, const std::string &audio_dir, const float *audio_rows,
                  const std::string &out_audio, double *secs, std::string &err, int lat_frames) {
    const double t0 = now_ms();
    Gemm g;
    g.init(ze.cards[0], ze.driver, ze.ctx);
    audio::Runner R;
    if (!R.init(ze, ze.cards[0], g, audio_dir, "build/kernels/audio_dg2.bin", err, lat_frames))
        return false;
    std::vector<float> lat(size_t(audio::kAudioCh) * audio::kLatCh * size_t(lat_frames));
    audio::latents_from_rows(audio_rows, lat.data(), lat_frames);
    std::vector<float> out(size_t(audio::kAudioCh) * size_t(R.W.audio_len));
    R.decode(lat.data(), out.data());
    if (!npy_write_f32(out_audio, out.data(), {audio::kAudioCh, 1, R.W.audio_len}, err))
        return false;
    if (secs) *secs = (now_ms() - t0) / 1000.0;
    return true;
}

}  // namespace vae
