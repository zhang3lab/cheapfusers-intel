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

constexpr size_t kFrameFloats = size_t(kTilePixels) * 3;

struct TileAxis {
    std::vector<int> start;    // pixel start of every tile
    std::vector<int> overlap;  // pixel overlap with the next tile
};

// The reference's `_split_tiles(length, 256, 64)` with `spatial_compression_ratio`
// 16: the smallest number of 256 px tiles that cover `length` with every overlap
// at least 64, then the slack distributed round-robin in whole latent steps.
// For H3's 32-aligned canvases the result always consists of full 256x256 tiles
// whose starts and overlaps are latent-aligned.
TileAxis split_axis(int length) {
    constexpr int kTile = kTilePx, kMinOverlap = 64, kRatio = vae::kRatio;
    TileAxis a;
    if (kTile >= length) {
        a.start = {0};
        return a;
    }
    int num = (length + kTile - 1) / kTile;   // math.ceil(length / tile)
    while (kTile * num - kMinOverlap * (num - 1) - length < 0) ++num;
    a.overlap.assign(size_t(num - 1), kMinOverlap);
    int remaining = kTile * num - kMinOverlap * (num - 1) - length;
    for (int i = 0; i < remaining / kRatio; ++i)
        a.overlap[size_t(i % (num - 1))] += kRatio;
    a.start.resize(size_t(num));
    a.start[0] = 0;
    for (int i = 1; i < num; ++i)
        a.start[size_t(i)] = a.start[size_t(i - 1)] + kTile - a.overlap[size_t(i - 1)];
    return a;
}

// ImageNet denormalisation, then the reference's (x*255).round() (half to even).
const float kPixelMean[3] = {0.485f, 0.456f, 0.406f};
const float kPixelStd[3] = {0.229f, 0.224f, 0.225f};

struct Stitch {
    UninitVec<uint8_t> *out = nullptr;
    UninitVec<float> *sample = nullptr;   // [4][H][W][3] in [0,1], or null
    std::vector<UninitVec<float>> top;    // previous row's raw bottom band per column
    UninitVec<float> bottom_next;         // this tile's raw bottom band (then swapped into top[j])
    UninitVec<float> hband, hband_next;   // previous column's raw right band
    int nthreads = 8;
    int nFrames = 0;                        // output frames (runtime; 192 for I2VA)
    int sampleFrame[4] = {0, 64, 128, 191}; // vae_ref_decode.py's 4 reference frames
    int frame_h = 0, frame_w = 0;
    int tiles_x = 0, tiles_y = 0;
    std::vector<int> y_start, y_over, x_start, x_over;
};

// Pixel conversion of the tile's kept region (parallel over frames).
void convert(const float *cur, int i, int j, int rows_keep, int cols_keep, Stitch &st) {
    const int y0 = st.y_start[size_t(i)], x0 = st.x_start[size_t(j)];
    auto one = [&](int f, int ylo, int yhi) {
        const int s = (f == st.sampleFrame[0]) ? 0 : (f == st.sampleFrame[1]) ? 1
                      : (f == st.sampleFrame[2]) ? 2 : (f == st.sampleFrame[3]) ? 3 : -1;
        for (int y = ylo; y < yhi; ++y) {
            const float *src = cur + (size_t(f) * kTilePixels + size_t(y) * kTilePx) * 3;
            uint8_t *d8 = st.out->data() +
                          ((size_t(f) * st.frame_h + y0 + y) * st.frame_w + x0) * 3;
            float *df = s >= 0 ? st.sample->data() +
                                     ((size_t(s) * st.frame_h + y0 + y) * st.frame_w + x0) * 3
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
    const int i = t / st.tiles_x, j = t % st.tiles_x;
    float *cur = const_cast<float *>(src);
    const int ve = i > 0 ? st.y_over[size_t(i - 1)] : 0;   // rows blended with the tile above
    const int he = j > 0 ? st.x_over[size_t(j - 1)] : 0;   // cols blended with the tile to the left
    const int hb = i < st.tiles_y - 1 ? st.y_over[size_t(i)] : 0;   // rows the next row will read
    const int wb = j < st.tiles_x - 1 ? st.x_over[size_t(j)] : 0;   // cols the next column will read
    // Save both raw bands BEFORE any blend.  The reference blends against the
    // original tile (tiles[i-1][j] / tiles[i][j-1]), and an overlap can reach
    // more than half a tile, so a "bottom band" saved after the vertical blend
    // would no longer be raw.
    if (wb) {
        float *dst = st.hband_next.data();
        for (int f = 0; f < st.nFrames; ++f)
            for (int y = 0; y < kTilePx; ++y)
                std::memcpy(dst + ((size_t(f) * kTilePx + y) * wb) * 3,
                            cur + f * kFrameFloats + size_t(y * kTilePx + (kTilePx - wb)) * 3,
                            size_t(wb) * 3 * 4);
    }
    if (hb) {
        float *dst = st.bottom_next.data();
        for (int f = 0; f < st.nFrames; ++f)
            std::memcpy(dst + (size_t(f) * hb) * kTilePx * 3,
                        cur + f * kFrameFloats + size_t(kTilePx - hb) * kTilePx * 3,
                        size_t(hb) * kTilePx * 3 * 4);
    }
    // Vertical blend against the previous row's raw bottom band.
    if (ve) {
        const float *above = st.top[size_t(j)].data();   // [nFrames][ve][256][3]
        for (int f = 0; f < st.nFrames; ++f)
            for (int y = 0; y < ve; ++y) {
                float *d = cur + f * kFrameFloats + size_t(y) * kTilePx * 3;
                const float *a = above + (size_t(f) * ve + y) * kTilePx * 3;
                const float w = float(y) / float(ve), u = 1.0f - w;
                for (int k = 0; k < kTilePx * 3; ++k) d[k] = u * a[k] + w * d[k];
            }
    }
    if (hb) std::swap(st.top[size_t(j)], st.bottom_next);
    // Horizontal blend against the raw band of the tile to the left.
    if (he) {
        const float *left = st.hband.data();   // [nFrames][256][he][3]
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
}

}  // namespace

bool decode_video(Ze &ze, const std::string &vae_dir, const float *rows96, int ncards,
                  const std::string &out_u8, const std::string &out_sample_f32, DecodeStats &st,
                  std::string &err, int lat_frames, int skip_first, const std::string &vae_image,
                  int latent_h, int latent_w) {
    const int nc = std::max(1, std::min<int>(ncards, int(ze.cards.size())));
    if (latent_h <= 0 || latent_w <= 0) {
        err = "decode_video: negative latent geometry";
        return false;
    }
    // The reference's tiling uses 256 px tiles; an axis shorter than one tile
    // would be decoded as one smaller tile (its own position grid and token
    // count), which this runner does not implement.  Reject it explicitly.
    if (latent_h * kRatio < kTilePx || latent_w * kRatio < kTilePx) {
        err = "decode_video: target latent " + std::to_string(latent_w) + "x" +
              std::to_string(latent_h) + " (" + std::to_string(latent_w * kRatio) + "x" +
              std::to_string(latent_h * kRatio) +
              " px) has an axis shorter than the 256 px decoder tile";
        return false;
    }
    const int frame_h = latent_h * kRatio, frame_w = latent_w * kRatio;
    const TileAxis yaxis = split_axis(frame_h), xaxis = split_axis(frame_w);
    const int tiles_y = int(yaxis.start.size()), tiles_x = int(xaxis.start.size());
    const int nTiles = tiles_y * tiles_x;
    for (int i = 0; i < tiles_y; ++i) {
        if (yaxis.start[size_t(i)] % kRatio) {
            err = "decode_video: vertical tile start is not latent-aligned";
            return false;
        }
    }
    for (int j = 0; j < tiles_x; ++j) {
        if (xaxis.start[size_t(j)] % kRatio) {
            err = "decode_video: horizontal tile start is not latent-aligned";
            return false;
        }
    }
    for (int i = 0; i < int(yaxis.overlap.size()); ++i)
        if (yaxis.overlap[size_t(i)] % kRatio) {
            err = "decode_video: vertical tile overlap is not latent-aligned";
            return false;
        }
    for (int j = 0; j < int(xaxis.overlap.size()); ++j)
        if (xaxis.overlap[size_t(j)] % kRatio) {
            err = "decode_video: horizontal tile overlap is not latent-aligned";
            return false;
        }
    st.tiles = nTiles;
    if (lat_frames < 2 || (lat_frames - 2) % 5 != 0) {
        err = "decode_video: " + std::to_string(lat_frames) +
              " latent frames is not a 5n+2 decoder geometry";
        return false;
    }
    if (skip_first < 0) { err = "decode_video: negative skip_first"; return false; }
    const int nClips = (lat_frames - 2) / 5;
    const int nFrames = nClips * kNewFrames + kFrameOverlap;

    double t0 = now_ms();
    std::vector<float> z(size_t(kLatent) * size_t(lat_frames) * size_t(latent_h) *
                         size_t(latent_w));
    unpatchify(rows96, z.data(), lat_frames, skip_first, latent_h, latent_w);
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
    logf("M4: %d card(s), %dx%d latent (%dx%d px, %dx%d tiles), z %.0f MB, weights %.1f s, "
         "runners up %.1f s (%.2f GiB device/card)",
         nc, latent_w, latent_h, frame_w, frame_h, tiles_x, tiles_y, z.size() * 4 / 1e6,
         st.build_s, st.init_s, g_dev_bytes / double(nc) / 1073741824.0);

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
    std::vector<TileState> tiles(static_cast<size_t>(nTiles));
    for (auto &t : tiles) {
        t.frames.reset(size_t(nFrames) * kTilePixels * 3);
        t.ov.reset(size_t(kFrameOverlap) * kTilePixels * 3);
    }

    UninitVec<uint8_t> out;
    out.reset(size_t(nFrames) * frame_h * frame_w * 3);
    UninitVec<float> sample;
    Stitch stc;
    stc.out = &out;
    stc.nFrames = nFrames;
    stc.frame_h = frame_h;
    stc.frame_w = frame_w;
    stc.tiles_x = tiles_x;
    stc.tiles_y = tiles_y;
    stc.y_start = yaxis.start;
    stc.y_over = yaxis.overlap;
    stc.x_start = xaxis.start;
    stc.x_over = xaxis.overlap;
    if (nFrames != 192) {
        const int last = nFrames - 1;
        stc.sampleFrame[0] = 0;
        stc.sampleFrame[1] = last / 3;
        stc.sampleFrame[2] = (2 * last) / 3;
        stc.sampleFrame[3] = last;
    }
    if (!out_sample_f32.empty()) {
        sample.reset(size_t(4) * frame_h * frame_w * 3);
        stc.sample = &sample;
    }
    stc.nthreads = std::max(2, std::min(16, int(std::thread::hardware_concurrency()) / 4));
    const int max_over_y =
            yaxis.overlap.empty() ? 0 : *std::max_element(yaxis.overlap.begin(), yaxis.overlap.end());
    const int max_over_x =
            xaxis.overlap.empty() ? 0 : *std::max_element(xaxis.overlap.begin(), xaxis.overlap.end());
    stc.hband.reset(size_t(nFrames) * kTilePx * size_t(max_over_x) * 3);
    stc.hband_next.reset(stc.hband.size());
    stc.bottom_next.reset(size_t(nFrames) * size_t(max_over_y) * kTilePx * 3);
    stc.top.resize(size_t(tiles_x));
    for (auto &b : stc.top)
        b.reset(size_t(nFrames) * size_t(max_over_y) * kTilePx * 3);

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
                        if (tiles_done == nTiles) return;
                        for (int i = 0; i < nTiles; ++i) {
                            const int cand = (rot + i) % nTiles;
                            if (!tiles[cand].busy && tiles[cand].next_clip < nClips) {
                                t = cand;
                                break;
                            }
                        }
                        if (t >= 0) {
                            clip0 = tiles[t].next_clip;
                            np = std::min(kClipsPerPass, nClips - clip0);
                            tiles[t].busy = true;
                            rot = (t + 1) % nTiles;
                            break;
                        }
                        cv.wait(lk);
                    }
                }
                const int i = t / tiles_x, j = t % tiles_x;
                const int th0 = yaxis.start[size_t(i)] / kRatio;
                const int tw0 = xaxis.start[size_t(j)] / kRatio;
                const double tt = now_ms();
                if (clip0 > 0) R.overlap_upload(tiles[t].ov.data());
                R.set_z(z.data(), th0, tw0, clip0, np, lat_frames, latent_h, latent_w);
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
    for (int t = 0; t < nTiles; ++t) {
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
    if (!npy_write_u8(out_u8, out.data(), {nFrames, frame_h, frame_w, 3}, err)) return false;
    if (stc.sample && !npy_write_f32(out_sample_f32, sample.data(), {4, frame_h, frame_w, 3}, err))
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
