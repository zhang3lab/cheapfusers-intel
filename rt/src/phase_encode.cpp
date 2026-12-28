// phase_encode.cpp -- P0-4 native encode phase: Qwen3-VL + VAE encoders in one
// executable, with explicit weight/cache release between phases.
//
// P0 inputs are fixed preprocessing tensors (not raw media).  The DiT phase, if
// requested, is the existing real-input path invoked by main() after this
// function returns; all Qwen/VAE weight objects and Level Zero contexts created
// here are destroyed before that handoff.
#include "phase_encode.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

#include "audio_encode.h"
#include "h3_input_pack.h"
#include "h3_media_pack.h"
#include "h3_presentation.h"
#include "h3_processor.h"
#include "h3_tokenizer.h"
#include "l0.h"
#include "qwen3vl_common.h"
#include "qwen3vl_pkg.h"
#include "qwen3vl_text.h"
#include "qwen3vl_vision.h"
#include "real_io.h"
#include "rt.h"
#include "vae_encode.h"

using namespace qwen3vl;

namespace {

struct QwenReport {
    bool ran = false;
    int tokens = 0;
    int vision_tokens = 0;
    int layers = 0;
    double seconds = 0;
    double ref_cos = 0, ref_rel = 0;
    bool has_ref = false;
};

struct TensorReport {
    bool ran = false;
    int batch = 0, channels = 0, frames = 0, height = 0, width = 0;
    double seconds = 0;
};

struct PhaseReport {
    QwenReport qwen;
    TensorReport image, video, audio;
    bool has_media = false;
    std::string media_task;
    int media_target_frames = 0, media_target_height = 0, media_target_width = 0;
    int media_conditions = 0;
    double total_seconds = 0;
    size_t peak_dev_bytes = 0, peak_pinned_bytes = 0;
    long vm_hwm_kb = -1;
};

static long proc_status_kb(const char *key) {
    FILE *f = std::fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long v = -1;
    while (std::fgets(line, sizeof line, f))
        if (!std::strncmp(line, key, std::strlen(key))) {
            v = std::atol(line + std::strlen(key));
            break;
        }
    std::fclose(f);
    return v;
}

static void log_phase_memory(const char *tag) {
    logf("phase %-10s: device %.2f GiB (peak %.2f), pinned %.2f GiB (peak %.2f), "
         "RSS %.2f GiB, VmHWM %.2f GiB", tag,
         g_dev_bytes / 1073741824.0, g_dev_peak_bytes / 1073741824.0,
         g_host_pinned_bytes / 1073741824.0, g_host_pinned_peak_bytes / 1073741824.0,
         proc_status_kb("VmRSS:") / 1048576.0, proc_status_kb("VmHWM:") / 1048576.0);
}

static std::vector<uint16_t> load_u16(const std::string &p, std::vector<int64_t> *shape = nullptr) {
    NpyArray a;
    std::string e;
    if (!npy_read(p, a, e)) die("read %s: %s", p.c_str(), e.c_str());
    if (a.dtype != NpDtype::U16) die("%s is not u16", p.c_str());
    if (shape) *shape = a.shape;
    return std::vector<uint16_t>(a.u16(), a.u16() + a.count());
}

static std::vector<int32_t> load_i32(const std::string &p) {
    NpyArray a;
    std::string e;
    if (!npy_read(p, a, e)) die("read %s: %s", p.c_str(), e.c_str());
    if (a.dtype != NpDtype::I32) die("%s is not i32", p.c_str());
    return std::vector<int32_t>(a.i32(), a.i32() + a.count());
}

static std::vector<int64_t> load_i64(const std::string &p) {
    NpyArray a;
    std::string e;
    if (!npy_read(p, a, e)) die("read %s: %s", p.c_str(), e.c_str());
    if (a.dtype != NpDtype::I64) die("%s is not i64", p.c_str());
    return std::vector<int64_t>(a.i64(), a.i64() + a.count());
}

static std::vector<float> load_f32(const std::string &p, std::vector<int64_t> *shape = nullptr) {
    NpyArray a;
    std::string e;
    if (!npy_read(p, a, e)) die("read %s: %s", p.c_str(), e.c_str());
    if (a.dtype != NpDtype::F32) die("%s is not f32", p.c_str());
    if (shape) *shape = a.shape;
    return std::vector<float>(a.f32(), a.f32() + a.count());
}

static bool write_f32(const std::string &path, const std::vector<float> &a,
                      const std::vector<int64_t> &shape, std::string &err) {
    if (!npy_write_f32(path, a.data(), shape, err)) {
        err = "write " + path + ": " + err;
        return false;
    }
    return true;
}

static bool drop_cache_file(const std::string &path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
    return true;
}

static void drop_qwen_page_cache(const Config &cfg) {
    if (getenv("RT_KEEP_PHASE_CACHE")) return;
    const double t0 = now_ms();
    size_t files = 0;
    if (drop_cache_file(cfg.qwen_pkg)) ++files;
    std::error_code ec;
    for (auto &e : std::filesystem::directory_iterator(cfg.text_encoder_model, ec)) {
        if (ec) break;
        if (!e.is_regular_file(ec)) continue;
        const auto p = e.path();
        if (p.extension() != ".safetensors") continue;
        if (drop_cache_file(p.string())) ++files;
    }
    logf("phase qwen      : dropped page cache for %zu files in %.2f s", files,
         (now_ms() - t0) / 1000.0);
}

struct Metrics { double cos = 0, rel = 0, maxabs = 0; };
static Metrics bf16_metrics(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b,
                            size_t n) {
    Metrics m;
    double dot = 0, na = 0, nb = 0, e2 = 0, b2 = 0;
    for (size_t i = 0; i < n; ++i) {
        const double x = bf16_to_f32(a[i]), y = bf16_to_f32(b[i]);
        dot += x * y; na += x * x; nb += y * y; e2 += (x - y) * (x - y); b2 += y * y;
        m.maxabs = std::max(m.maxabs, std::fabs(x - y));
    }
    m.cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-300);
    m.rel = std::sqrt(e2 / (b2 + 1e-300));
    return m;
}

struct QwenInputs {
    std::vector<uint16_t> pixels;
    std::vector<std::array<int, 3>> grids;
    std::vector<int32_t> ids;
    std::vector<int64_t> pos;
    std::vector<int32_t> vpos;
    bool has_vision = false;
    bool check_ref = false;
};

// Runs one Qwen3-VL presentation through vision tDP then text A.  The
// package/checkpoint objects are scoped so they are released before the VAE
// phases.
static bool run_qwen_inputs(const Config &cfg, Ze &z, const std::string &attn_bins,
                            const std::string &out_dir, const QwenInputs &in,
                            QwenReport &rep, std::string &err,
                            std::vector<float> *prompt_out = nullptr) {
    const double t0 = now_ms();
    const int S = int(in.ids.size());
    if (S <= 0 || in.pos.size() != size_t(S) * 3 || in.vpos.size() != size_t(S)) {
        err = "qwen input: text/shape mismatch";
        return false;
    }
    if (in.has_vision && in.grids.empty()) {
        err = "qwen input: vision without grids";
        return false;
    }
    if (!in.has_vision && !in.grids.empty()) {
        err = "qwen input: grids without vision";
        return false;
    }
    const int S_pad = text_pad_rows(S, cfg.P);
    std::vector<int32_t> vpos_pad(S_pad, -1);
    std::copy(in.vpos.begin(), in.vpos.end(), vpos_pad.begin());

    Ckpt ck;
    if (!ck.open(cfg.text_encoder_model, err)) return false;
    QwenPkg pkg;
    if (!pkg.open(cfg.qwen_pkg, err)) return false;

    VisionOutput vout;
    if (in.has_vision) {
        VisionHostWeights vw;
        if (!load_vision_weights(ck, pkg, vw, err)) return false;
        if (!vision_run(z, cfg.P, vw, in.pixels, in.grids, attn_bins, cfg.kernels, vout,
                        err))
            return false;
    }
    rep.vision_tokens = vout.n_tokens;

    std::vector<uint16_t> embeds;
    const uint16_t *pooler = vout.streams[0].empty() ? nullptr : vout.streams[0].data();
    if (!build_text_embeds(pkg, in.ids.data(), S, vpos_pad.data(), pooler, S_pad, embeds,
                           err))
        return false;
    std::array<std::vector<uint16_t>, 3> deep;
    if (in.has_vision)
        for (int i = 0; i < 3; ++i) deep[i] = std::move(vout.streams[i + 1]);

    TextRunInput tin;
    tin.n_tokens = S;
    tin.P = cfg.P;
    tin.layers = cfg.qwen_layers;
    tin.embeds = embeds.data();
    tin.visual_pos = vpos_pad.data();
    tin.positions = in.pos.data();
    tin.has_vision = in.has_vision;
    tin.deepstack = &deep;
    tin.output_f32 = true;
    tin.pkg = &pkg;
    tin.kernels = cfg.kernels;
    tin.gqa_bins = cfg.qwen_gqa_bins;
    TextRunOutput tout;
    if (!text_run(z, cfg.text_encoder_model, tin, tout, err)) return false;

    // Fixed-input reference, when present, is only a quality check; the
    // integration itself needs no Python/reference files at runtime.
    if (in.check_ref) {
        const std::string ref_path =
            fmt("%s/text_image_hidden_l%d.npy", cfg.qwen_ref.c_str(), cfg.qwen_layers);
        std::ifstream rf(ref_path, std::ios::binary);
        if (rf.good()) {
            try {
                auto ref = load_u16(ref_path);
                const size_t n = size_t(S) * kTextHidden;
                if (ref.size() >= n) {
                    const Metrics m = bf16_metrics(tout.hidden, ref, n);
                    rep.ref_cos = m.cos;
                    rep.ref_rel = m.rel;
                    rep.has_ref = true;
                    logf("phase qwen      : text hidden vs fixed ref: cos %.7f rel %.4g max %.4g",
                         m.cos, m.rel, m.maxabs);
                }
            } catch (...) {
                // optional reference only
            }
        }
    }
    if (tout.hidden_f32.size() != size_t(S) * kTextHidden) {
        err = "qwen text output has unexpected shape";
        return false;
    }
    if (!write_f32(out_dir + "/prompt_embeds.npy", tout.hidden_f32, {S, kTextHidden}, err))
        return false;
    if (prompt_out) *prompt_out = tout.hidden_f32;

    rep.ran = true;
    rep.tokens = S;
    rep.layers = cfg.qwen_layers;
    rep.seconds = (now_ms() - t0) / 1000.0;
    logf("phase qwen      : vision %d tokens, text %d tokens, %d layers, %.2f s",
         rep.vision_tokens, S, cfg.qwen_layers, rep.seconds);
    return true;
}

static bool run_qwen_phase(const Config &cfg, Ze &z, const std::string &attn_bins,
                           const std::string &out_dir, QwenReport &rep, std::string &err) {
    const std::string refdir = cfg.qwen_ref;
    QwenInputs in;
    in.pixels = load_u16(refdir + "/vision_image_pixels.npy");
    auto grid = load_i64(refdir + "/vision_image_grid.npy");
    in.ids = load_i32(refdir + "/text_image_ids.npy");
    in.pos = load_i64(refdir + "/text_image_positions.npy");
    in.vpos = load_i32(refdir + "/text_image_visual_pos.npy");
    for (size_t i = 0; i + 2 < grid.size(); i += 3)
        in.grids.push_back({int(grid[i]), int(grid[i + 1]), int(grid[i + 2])});
    if (in.ids.empty() || in.pos.size() != in.ids.size() * 3 ||
        in.vpos.size() != in.ids.size()) {
        err = "qwen fixed input: text/shape mismatch";
        return false;
    }
    in.has_vision = true;
    in.check_ref = true;
    return run_qwen_inputs(cfg, z, attn_bins, out_dir, in, rep, err);
}

struct MediaSelection {
    QwenInputs qwen;
    std::vector<int> visual_conditions;   // pack condition indices, request order
    std::vector<int> audio_conditions;    // audio-bearing pack conditions, request order
    std::vector<int32_t> text_token_tags;
};

static bool load_h3_tokenizer(const Config &cfg, h3::Qwen2Tokenizer &tok, std::string &err) {
    std::string dir = cfg.tokenizer;
    if (dir.empty()) {
        dir = (std::filesystem::path(cfg.text_encoder_model).parent_path() / "tokenizer")
                  .string();
    }
    if (!tok.load(dir, err)) {
        err = "tokenizer " + dir + ": " + err;
        return false;
    }
    return true;
}

// Turns a media pack into the native presentation and the Qwen processor's
// pixel grid.  All references in the pack are consumed; the vision tower sees
// one grid per visual reference in request order.
static bool build_media_inputs(const Config &cfg, const h3::H3MediaPack &pack,
                               MediaSelection &sel, std::string &err) {
    int nvisual = 0, naudio = 0;
    for (const auto &c : pack.conditions) {
        if (c.kind == h3::H3MediaKind::Image || c.kind == h3::H3MediaKind::Video) ++nvisual;
        if (c.kind == h3::H3MediaKind::Audio ||
            (c.kind == h3::H3MediaKind::Video && c.audio.present))
            ++naudio;
    }
    if (pack.task == "t2va") {
        if (nvisual || naudio) {
            err = "media pack: t2va must not carry visual/audio references";
            return false;
        }
    } else if (pack.task == "ref2va") {
        if (nvisual == 0) {
            err = "media pack: ref2va needs an image or video reference";
            return false;
        }
        std::vector<int> indices;
        int nreferences = 0;
        for (const auto &c : pack.conditions) {
            if (c.role == "keyframe") {
                if (c.kind != h3::H3MediaKind::Image) {
                    err = "media pack: ref2va keyframes must be image conditions";
                    return false;
                }
                indices.push_back(c.frame_index);
                continue;
            }
            if (c.role != "reference") {
                err = "media pack: ref2va condition role must be 'keyframe' or "
                      "'reference', got " + c.role;
                return false;
            }
            ++nreferences;
        }
        if (nreferences == 0) {
            err = "media pack: ref2va requires at least one reference condition; "
                  "use task fl2va for keyframe-only generation";
            return false;
        }
        if (!indices.empty() &&
            indices != std::vector<int>{0} && indices != std::vector<int>{-1} &&
            indices != std::vector<int>{0, -1}) {
            err = "media pack: ref2va keyframe frame_index must be [0], [-1] or [0, -1]";
            return false;
        }
    } else if (pack.task == "fl2va") {
        // fl2va (I2VA is its single first-frame keyframe case) carries one or
        // two ordered image keyframes, anchored at 0 and/or -1.
        std::vector<int> indices;
        for (const auto &c : pack.conditions) {
            if (c.role != "keyframe" || c.kind != h3::H3MediaKind::Image) {
                err = "media pack: fl2va only accepts image keyframe conditions";
                return false;
            }
            indices.push_back(c.frame_index);
        }
        const bool valid_signature =
                indices == std::vector<int>{0} || indices == std::vector<int>{-1} ||
                indices == std::vector<int>{0, -1};
        if (!valid_signature) {
            err = "media pack: fl2va keyframe frame_index must be [0], [-1] or [0, -1]";
            return false;
        }
    } else {
        err = "media pack: unsupported task " + pack.task;
        return false;
    }

    std::vector<h3::H3Condition> conditions;
    conditions.reserve(pack.presentation.size());
    for (const auto &e : pack.presentation) {
        const auto &c = pack.conditions[size_t(e.condition)];
        h3::H3Condition hc;
        hc.ordinal = e.ordinal;
        if (e.kind == h3::H3MediaKind::Image) {
            if (c.kind != h3::H3MediaKind::Image) {
                err = "media pack: image presentation entry points at a non-image condition";
                return false;
            }
            hc.type = h3::H3ConditionType::Image;
            hc.grid = c.qwen_grid;
        } else if (e.kind == h3::H3MediaKind::Video) {
            if (c.kind != h3::H3MediaKind::Video) {
                err = "media pack: video presentation entry points at a non-video condition";
                return false;
            }
            hc.type = h3::H3ConditionType::Video;
            hc.grid = c.qwen_grid;
            hc.video_block_timestamps = c.block_timestamps;
        } else {
            if (c.kind == h3::H3MediaKind::Audio) {
                // label only
            } else if (!(c.kind == h3::H3MediaKind::Video && c.audio.present)) {
                err = "media pack: audio presentation entry has no audio media";
                return false;
            }
            hc.type = h3::H3ConditionType::Audio;
        }
        conditions.push_back(std::move(hc));
    }

    h3::Qwen2Tokenizer tok;
    if (!load_h3_tokenizer(cfg, tok, err)) return false;
    h3::H3Presentation pres;
    if (!h3::h3_build_presentation(tok, pack.prompt, conditions, pres, err)) return false;

    sel = MediaSelection{};
    sel.qwen.ids = pres.ids;
    sel.qwen.pos = pres.positions;
    sel.qwen.vpos = pres.visual_pos;
    sel.text_token_tags = pres.token_tags;
    int total_grid_tokens = 0;

    for (int i = 0; i < int(pack.conditions.size()); ++i) {
        const auto &c = pack.conditions[size_t(i)];
        if (c.kind == h3::H3MediaKind::Image || c.kind == h3::H3MediaKind::Video) {
            h3::H3Pixels px;
            if (c.kind == h3::H3MediaKind::Image) {
                if (!h3::h3_process_image_rgb(c.rgb.data(), c.height, c.width, px, err))
                    return false;
            } else {
                if (!h3::h3_process_video_rgb(c.qwen_rgb.data(), c.qwen_frames, c.qwen_height,
                                              c.qwen_width, c.qwen_fps, c.qwen_fps, px, err))
                    return false;
                std::vector<int> counts;
                std::vector<double> computed_ts;
                if (!h3::h3_sample_video_blocks(c.qwen_frames, c.qwen_fps, c.qwen_fps, 2,
                                                px.grid, counts, computed_ts, err))
                    return false;
                if (computed_ts.size() != c.block_timestamps.size()) {
                    err = "media pack: video block timestamp count mismatch";
                    return false;
                }
                for (size_t k = 0; k < computed_ts.size(); ++k) {
                    if (std::fabs(computed_ts[k] - c.block_timestamps[k]) > 1e-12) {
                        err = "media pack: video block timestamp mismatch";
                        return false;
                    }
                }
            }
            if (px.grid.t != c.qwen_grid.t || px.grid.h != c.qwen_grid.h ||
                px.grid.w != c.qwen_grid.w) {
                err = "media pack: processor grid does not match the pack grid";
                return false;
            }
            total_grid_tokens += int(h3::h3_grid_tokens(px.grid));
            sel.qwen.pixels.insert(sel.qwen.pixels.end(), px.data.begin(), px.data.end());
            sel.qwen.grids.push_back({px.grid.t, px.grid.h, px.grid.w});
            sel.visual_conditions.push_back(i);
        }
        if (c.kind == h3::H3MediaKind::Audio ||
            (c.kind == h3::H3MediaKind::Video && c.audio.present)) {
            sel.audio_conditions.push_back(i);
        }
    }

    int visual_tokens = 0;
    for (int32_t t : pres.mm_token_type_ids)
        if (t != 0) ++visual_tokens;
    if (visual_tokens != total_grid_tokens) {
        err = "media pack: presentation visual rows do not match the vision grids";
        return false;
    }
    sel.qwen.has_vision = !sel.visual_conditions.empty();
    sel.qwen.check_ref = false;
    return true;
}

// ImageNet-normalize raw uint8 RGB frames into the video VAE's [3,F,H,W] f32
// layout (same float32 operation as vae_encoder_inputs.py).
static std::vector<float> normalize_vae_rgb(const std::vector<uint8_t> &rgb, int frames,
                                            int height, int width) {
    static const float kMean[3] = {0.485f, 0.456f, 0.406f};
    static const float kStd[3] = {0.229f, 0.224f, 0.225f};
    std::vector<float> out(size_t(3) * frames * height * width);
    for (int c = 0; c < 3; ++c) {
        for (int f = 0; f < frames; ++f) {
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    const size_t src =
                        ((size_t(f) * height + y) * size_t(width) + x) * 3 + size_t(c);
                    const float v = (float(rgb[src]) / 255.0f - kMean[c]) / kStd[c];
                    out[(size_t(c) * frames + f) * size_t(height) * width + size_t(y) * width +
                        x] = v;
                }
            }
        }
    }
    return out;
}

static bool encode_vae_latent(const Config &cfg, Ze &z, const std::vector<float> &pixels,
                              int frames, int height, int width, vae::EncoderOutput &out,
                              TensorReport &rep, std::string &err) {
    const double t0 = now_ms();
    if (pixels.size() != size_t(3) * frames * height * width) {
        err = "vae input: pixel buffer size does not match [3,F,H,W]";
        return false;
    }
    vae::EncoderOptions opt;
    opt.cards = cfg.P;
    opt.kernels = cfg.kernels + "/vae_enc_dg2.bin";
    vae::EncoderStats st;
    if (!vae::encode_video(z, cfg.vae_model, pixels.data(), frames, height, width, opt, out, st,
                           err))
        return false;
    rep.ran = true;
    rep.batch = 1;
    rep.channels = 24;
    rep.frames = out.latent_frames;
    rep.height = out.height;
    rep.width = out.width;
    rep.seconds = (now_ms() - t0) / 1000.0;
    return true;
}

static bool run_vae_pixels(const Config &cfg, Ze &z, const std::vector<float> &pixels,
                           int frames, int height, int width, const std::string &name,
                           const std::string &out_dir, TensorReport &rep, std::string &err) {
    vae::EncoderOutput out;
    if (!encode_vae_latent(cfg, z, pixels, frames, height, width, out, rep, err)) return false;
    if (!write_f32(out_dir + "/" + name + ".npy", out.latents,
                   {24, out.latent_frames, out.height, out.width}, err))
        return false;
    logf("phase %-10s: %dx%dx%d -> [24,%d,%d,%d], %.2f s", name.c_str(), frames, height,
         width, out.latent_frames, out.height, out.width, rep.seconds);
    return true;
}

static bool run_vae_input(const Config &cfg, Ze &z, const std::string &path,
                          const std::string &name, const std::string &out_dir,
                          TensorReport &rep, std::string &err) {
    std::vector<int64_t> ps;
    auto pixels = load_f32(path, &ps);
    if (ps.size() != 4 || ps[0] != 3) {
        err = "vae input " + path + " must be f32 [3,F,H,W]";
        return false;
    }
    return run_vae_pixels(cfg, z, pixels, int(ps[1]), int(ps[2]), int(ps[3]), name, out_dir,
                          rep, err);
}

static bool encode_audio_latent(const Config &cfg, Ze &z,
                                const std::vector<float> &wave, int batch, int samples,
                                audio::EncoderOutput &out, TensorReport &rep,
                                std::string &err) {
    const double t0 = now_ms();
    if (batch < 1 || samples < 1 || wave.size() != size_t(batch) * size_t(samples)) {
        err = "audio input geometry does not match its waveform";
        return false;
    }
    audio::EncoderOptions opt;
    opt.card = 0;
    opt.normalize_rows = true;
    opt.kernels = cfg.kernels + "/audio_dg2.bin";
    audio::EncoderStats st;
    if (!audio::encode_audio(z, cfg.audio_vae_model, wave.data(), batch, samples, opt, out, st,
                             err))
        return false;
    rep.ran = true;
    rep.batch = batch;
    rep.channels = 32;
    rep.frames = out.latent_frames;
    rep.seconds = (now_ms() - t0) / 1000.0;
    return true;
}

static bool run_audio_wave(const Config &cfg, Ze &z, const std::vector<float> &wave,
                           int batch, int samples, const std::string &out_dir,
                           TensorReport &rep, std::string &err) {
    audio::EncoderOutput out;
    if (!encode_audio_latent(cfg, z, wave, batch, samples, out, rep, err)) return false;
    if (!write_f32(out_dir + "/audio_mean.npy", out.mean, {batch, 32, out.latent_frames},
                   err) ||
        !write_f32(out_dir + "/audio_rows.npy", out.rows,
                   {int64_t(batch) * out.latent_frames, 32}, err))
        return false;
    logf("phase audio     : %d x %d samples -> [%d,32,%d], %.2f s", batch, samples, batch,
         out.latent_frames, rep.seconds);
    return true;
}

static bool run_audio_phase(const Config &cfg, Ze &z, const std::string &out_dir,
                            TensorReport &rep, std::string &err) {
    std::vector<int64_t> ws;
    auto wav = load_f32(cfg.encode_audio_wave, &ws);
    if (ws.size() != 2) {
        err = "audio input must be f32 [batch,samples]";
        return false;
    }
    return run_audio_wave(cfg, z, wav, int(ws[0]), int(ws[1]), out_dir, rep, err);
}

static void write_json_string(std::ofstream &f, const std::string &s) {
    f << '"';
    for (char c : s) {
        if (c == '"' || c == '\\') f << '\\';
        f << c;
    }
    f << '"';
}

static void write_phase_json(const std::string &path, const Config &cfg, const PhaseReport &r) {
    std::ofstream f(path);
    if (!f) return;
    f << std::fixed << std::setprecision(3);
    f << "{\n  \"schema\": \"minimax_h3.encode_phase/v1\",\n  \"cards\": " << cfg.P << ",\n";
    f << "  \"inputs\": {\n    \"qwen_ref\": ";
    write_json_string(f, cfg.qwen_ref);
    f << ",\n    \"video_pixels\": ";
    write_json_string(f, cfg.encode_video_pixels);
    f << ",\n    \"image_pixels\": ";
    write_json_string(f, cfg.encode_image_pixels);
    f << ",\n    \"audio_wave\": ";
    write_json_string(f, cfg.encode_audio_wave);
    f << ",\n    \"media_pack\": ";
    write_json_string(f, cfg.media_pack);
    f << "\n  },\n";
    if (r.has_media) {
        f << "  \"media\": {\"task\": ";
        write_json_string(f, r.media_task);
        f << ", \"target_frames\": " << r.media_target_frames
          << ", \"target_height\": " << r.media_target_height
          << ", \"target_width\": " << r.media_target_width
          << ", \"conditions\": " << r.media_conditions << "},\n";
    }
    f << "  \"qwen\": {\"ran\": " << (r.qwen.ran ? "true" : "false")
      << ", \"tokens\": " << r.qwen.tokens << ", \"vision_tokens\": " << r.qwen.vision_tokens
      << ", \"layers\": " << r.qwen.layers << ", \"seconds\": " << r.qwen.seconds;
    if (r.qwen.has_ref)
        f << ", \"ref_cos\": " << r.qwen.ref_cos << ", \"ref_rel\": " << r.qwen.ref_rel;
    f << "},\n";
    auto tensor = [&](const char *name, const TensorReport &t, bool with_dims) {
        f << "  \"" << name << "\": {\"ran\": " << (t.ran ? "true" : "false")
          << ", \"seconds\": " << t.seconds;
        if (with_dims)
            f << ", \"batch\": " << t.batch << ", \"channels\": " << t.channels
              << ", \"frames\": " << t.frames;
        if (with_dims && t.height) f << ", \"height\": " << t.height << ", \"width\": " << t.width;
        f << "},\n";
    };
    tensor("image", r.image, true);
    tensor("video", r.video, true);
    tensor("audio", r.audio, true);
    f << "  \"total_seconds\": " << r.total_seconds << ",\n";
    f << "  \"peak_device_gib\": " << double(r.peak_dev_bytes) / 1073741824.0 << ",\n";
    f << "  \"peak_pinned_host_gib\": " << double(r.peak_pinned_bytes) / 1073741824.0 << ",\n";
    f << "  \"vm_hwm_gib\": " << double(r.vm_hwm_kb) / 1048576.0 << "\n}\n";
}

}  // namespace

int run_encode_phase(Config &cfg) {
    const double t0 = now_ms();
    {
        std::error_code ec;
        std::filesystem::create_directories(cfg.encode_out, ec);
    }
    std::string err;
    std::string attn_bins = cfg.attn_bins.empty() ? "build/den" : cfg.attn_bins;
    h3::H3MediaPack media_pack;
    MediaSelection media_sel;
    if (cfg.media_pack.empty()) {
        logf("encode phase: qwen_ref=%s qwen_pkg=%s qwen_layers=%d cards=%d",
             cfg.qwen_ref.c_str(), cfg.qwen_pkg.c_str(), cfg.qwen_layers, cfg.P);
    } else {
        if (!h3::load_h3_media_pack(cfg.media_pack, media_pack, err)) {
            logf("encode phase: media pack %s: %s", cfg.media_pack.c_str(), err.c_str());
            return 1;
        }
        if (!build_media_inputs(cfg, media_pack, media_sel, err)) {
            logf("encode phase: media pack %s: %s", cfg.media_pack.c_str(), err.c_str());
            return 1;
        }
        logf("encode phase: media_pack=%s task=%s target=%dx%d x%d conditions=%zu cards=%d",
             cfg.media_pack.c_str(), media_pack.task.c_str(), media_pack.target_width,
             media_pack.target_height, media_pack.target_frames, media_pack.conditions.size(),
             cfg.P);
    }
    log_phase_memory("start");

    Ze z;
    z.init(std::max(1, cfg.P));
    if (int(z.cards.size()) < cfg.P) {
        logf("encode phase: fewer Level Zero cards (%zu) than --cards %d", z.cards.size(), cfg.P);
        return 1;
    }
    struct ZeGuard {
        Ze &z;
        ~ZeGuard() { z.shutdown(); }
    } ze_guard{z};

    PhaseReport rep;
    if (!cfg.media_pack.empty()) {
        rep.has_media = true;
        rep.media_task = media_pack.task;
        rep.media_target_frames = media_pack.target_frames;
        rep.media_target_height = media_pack.target_height;
        rep.media_target_width = media_pack.target_width;
        rep.media_conditions = int(media_pack.conditions.size());
    }
    struct EncodedMediaRef {
        std::vector<float> latent;
        int latent_t = 0, latent_h = 0, latent_w = 0;
        std::vector<float> audio_rows;
        std::vector<float> audio_mean;
        int audio_t = 0;
    };
    std::vector<EncodedMediaRef> encoded(cfg.media_pack.empty() ? 0 : media_pack.conditions.size());
    int n_image_refs = 0, n_video_refs = 0, n_audio_refs = 0;
    if (!cfg.media_pack.empty()) {
        for (const auto &c : media_pack.conditions) {
            if (c.kind == h3::H3MediaKind::Image) ++n_image_refs;
            else if (c.kind == h3::H3MediaKind::Video) ++n_video_refs;
            if (c.kind == h3::H3MediaKind::Audio ||
                (c.kind == h3::H3MediaKind::Video && c.audio.present))
                ++n_audio_refs;
        }
    }

    h3::InputPack input_pack;
    if (!cfg.media_pack.empty()) {
        input_pack.task = media_pack.task;
        input_pack.text_tokens = int(media_sel.qwen.ids.size());
        input_pack.text_token_tags = media_sel.text_token_tags;
        input_pack.target_frames = media_pack.target_frames;
        input_pack.target_fps = media_pack.target_fps;
        input_pack.target_height = media_pack.target_height;
        input_pack.target_width = media_pack.target_width;
        input_pack.target_duration = double(media_pack.target_frames) /
                                     double(media_pack.target_fps);
        if (media_pack.target_frames <= 0 || media_pack.target_fps <= 0 ||
            media_pack.target_height % 16 || media_pack.target_width % 16) {
            logf("encode phase: media pack target geometry is invalid");
            return 1;
        }
        input_pack.target_latent_t =
            media_pack.target_frames <= 5
                ? 2
                : ((media_pack.target_frames - 5) / 17) * 5 + 2;
        input_pack.target_latent_h = media_pack.target_height / 16;
        input_pack.target_latent_w = media_pack.target_width / 16;
        input_pack.target_audio_t =
            int(std::llround(input_pack.target_duration * 40.0));
        input_pack.seed = media_pack.seed;
        input_pack.num_inference_steps = media_pack.num_inference_steps;
        input_pack.flow_shift = media_pack.flow_shift;
        input_pack.audio_flow_shift = media_pack.audio_flow_shift;
        input_pack.imgvid_cond_noise_aug = media_pack.imgvid_cond_noise_aug;
        input_pack.audio_cond_noise_aug = media_pack.audio_cond_noise_aug;
    }

    bool ok = true;
    if (!cfg.encode_skip_qwen) {
        const bool qok =
            cfg.media_pack.empty()
                ? run_qwen_phase(cfg, z, attn_bins, cfg.encode_out, rep.qwen, err)
                : run_qwen_inputs(cfg, z, attn_bins, cfg.encode_out, media_sel.qwen, rep.qwen,
                                  err, &input_pack.prompt_embeds);
        if (!qok) {
            logf("encode phase qwen failed: %s", err.c_str());
            ok = false;
        } else {
            log_phase_memory("qwen");
        }
        drop_qwen_page_cache(cfg);
    }
    if (ok && !cfg.encode_skip_video) {
        if (cfg.media_pack.empty()) {
            if (!run_vae_input(cfg, z, cfg.encode_image_pixels, "image_latent", cfg.encode_out,
                               rep.image, err)) {
                logf("encode phase image failed: %s", err.c_str());
                ok = false;
            } else if (!run_vae_input(cfg, z, cfg.encode_video_pixels, "video_latent",
                                      cfg.encode_out, rep.video, err)) {
                logf("encode phase video failed: %s", err.c_str());
                ok = false;
            }
        } else {
            for (int ci : media_sel.visual_conditions) {
                const auto &c = media_pack.conditions[size_t(ci)];
                const int frames = c.kind == h3::H3MediaKind::Image ? 1 : c.frames;
                auto pixels = normalize_vae_rgb(c.rgb, frames, c.height, c.width);
                vae::EncoderOutput out;
                TensorReport trep;
                if (!encode_vae_latent(cfg, z, pixels, frames, c.height, c.width, out, trep,
                                       err)) {
                    logf("encode phase reference %d (%s) failed: %s", ci,
                         c.kind == h3::H3MediaKind::Image ? "image" : "video", err.c_str());
                    ok = false;
                    break;
                }
                encoded[size_t(ci)].latent = out.latents;
                encoded[size_t(ci)].latent_t = out.latent_frames;
                encoded[size_t(ci)].latent_h = out.height;
                encoded[size_t(ci)].latent_w = out.width;
                if (c.kind == h3::H3MediaKind::Image) {
                    if (n_image_refs == 1) rep.image = trep;
                } else {
                    if (n_video_refs == 1) rep.video = trep;
                }
                logf("phase reference : condition %d %s %dx%dx%d -> [24,%d,%d,%d], %.2f s",
                     ci, c.kind == h3::H3MediaKind::Image ? "image" : "video", frames,
                     c.height, c.width, out.latent_frames, out.height, out.width,
                     trep.seconds);
            }
            // Keep the old single-reference output names when unambiguous.
            if (ok && n_image_refs == 1) {
                for (int ci : media_sel.visual_conditions) {
                    const auto &c = media_pack.conditions[size_t(ci)];
                    if (c.kind != h3::H3MediaKind::Image) continue;
                    const auto &e = encoded[size_t(ci)];
                    if (!write_f32(cfg.encode_out + "/image_latent.npy", e.latent,
                                   {24, e.latent_t, e.latent_h, e.latent_w}, err)) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok && n_video_refs == 1) {
                for (int ci : media_sel.visual_conditions) {
                    const auto &c = media_pack.conditions[size_t(ci)];
                    if (c.kind != h3::H3MediaKind::Video) continue;
                    const auto &e = encoded[size_t(ci)];
                    if (!write_f32(cfg.encode_out + "/video_latent.npy", e.latent,
                                   {24, e.latent_t, e.latent_h, e.latent_w}, err)) {
                        ok = false;
                        break;
                    }
                }
            }
        }
        log_phase_memory("video");
    }
    if (ok && !cfg.encode_skip_audio) {
        if (cfg.media_pack.empty()) {
            if (!run_audio_phase(cfg, z, cfg.encode_out, rep.audio, err)) {
                logf("encode phase audio failed: %s", err.c_str());
                ok = false;
            } else {
                log_phase_memory("audio");
            }
        } else {
            for (int ci : media_sel.audio_conditions) {
                const auto &c = media_pack.conditions[size_t(ci)];
                if (!c.audio.present || c.audio.channels != 2) {
                    logf("encode phase: audio reference %d is not stereo", ci);
                    ok = false;
                    break;
                }
                audio::EncoderOutput out;
                TensorReport trep;
                if (!encode_audio_latent(cfg, z, c.audio.data, c.audio.channels,
                                         c.audio.samples, out, trep, err)) {
                    logf("encode phase reference %d (audio) failed: %s", ci, err.c_str());
                    ok = false;
                    break;
                }
                encoded[size_t(ci)].audio_rows = out.rows;
                encoded[size_t(ci)].audio_mean = out.mean;
                encoded[size_t(ci)].audio_t = out.latent_frames;
                if (n_audio_refs == 1) rep.audio = trep;
                logf("phase reference : condition %d audio %d x %d -> [2,32,%d], %.2f s", ci,
                     c.audio.channels, c.audio.samples, out.latent_frames, trep.seconds);
            }
            if (ok && n_audio_refs == 1) {
                for (int ci : media_sel.audio_conditions) {
                    const auto &e = encoded[size_t(ci)];
                    if (!write_f32(cfg.encode_out + "/audio_mean.npy", e.audio_mean,
                                   {2, 32, e.audio_t}, err) ||
                        !write_f32(cfg.encode_out + "/audio_rows.npy", e.audio_rows,
                                   {int64_t(2) * e.audio_t, 32}, err)) {
                        ok = false;
                        break;
                    }
                }
            }
            log_phase_memory("audio");
        }
    }

    if (ok && !cfg.media_pack.empty()) {
        const bool need_visual = !media_sel.visual_conditions.empty();
        const bool need_audio = !media_sel.audio_conditions.empty();
        const bool complete = !cfg.encode_skip_qwen &&
                              !(need_visual && cfg.encode_skip_video) &&
                              !(need_audio && cfg.encode_skip_audio);
        if (!complete) {
            logf("encode phase: skipping input-pack write (debug encoder skip with references)");
        } else {
            input_pack.refs.clear();
            input_pack.keyframes.clear();
            input_pack.refs.reserve(media_pack.conditions.size());
            for (size_t ci = 0; ci < media_pack.conditions.size(); ++ci) {
                const auto &c = media_pack.conditions[ci];
                const auto &e = encoded[ci];
                h3::InputPackRef r;
                if (c.kind == h3::H3MediaKind::Image) {
                    r.kind = h3::InputPackRef::Kind::Image;
                    r.latent = e.latent;
                    r.latent_t = e.latent_t;
                    r.latent_h = e.latent_h;
                    r.latent_w = e.latent_w;
                } else if (c.kind == h3::H3MediaKind::Video) {
                    r.kind = h3::InputPackRef::Kind::Video;
                    r.latent = e.latent;
                    r.latent_t = e.latent_t;
                    r.latent_h = e.latent_h;
                    r.latent_w = e.latent_w;
                    r.audio_t = e.audio_t;
                    r.audio_rows = e.audio_rows;
                } else {
                    r.kind = h3::InputPackRef::Kind::Audio;
                    r.audio_t = e.audio_t;
                    r.audio_rows = e.audio_rows;
                }
                if (c.role == "keyframe") {
                    r.frame_index = c.frame_index;
                    input_pack.keyframes.push_back(std::move(r));
                } else {
                    input_pack.refs.push_back(std::move(r));
                }
            }
            if (!h3::write_input_pack(cfg.encode_out, input_pack, err)) {
                logf("encode phase: input pack write failed: %s", err.c_str());
                ok = false;
            } else {
                logf("encode phase: input pack written (%zu keyframes, %zu references, %d text tokens)",
                     input_pack.keyframes.size(), input_pack.refs.size(),
                     input_pack.text_tokens);
                if (cfg.real_explicit) {
                    cfg.real_case = cfg.encode_out;
                    cfg.real_steps_dir.clear();
                    if (!cfg.nsteps_explicit) cfg.nsteps = media_pack.num_inference_steps;
                    if (!cfg.step0_explicit) cfg.step0 = 0;
                    cfg.real_rollout = 1;
                    logf("encode phase: handing the input pack to the DiT phase (%d steps from %d)",
                         cfg.nsteps, cfg.step0);
                }
            }
        }
    }
    rep.total_seconds = (now_ms() - t0) / 1000.0;
    rep.peak_dev_bytes = g_dev_peak_bytes;
    rep.peak_pinned_bytes = g_host_pinned_peak_bytes;
    rep.vm_hwm_kb = proc_status_kb("VmHWM:");
    write_phase_json(cfg.encode_out + "/phase.json", cfg, rep);
    logf("encode phase: %s in %.2f s; outputs under %s", ok ? "done" : "FAILED",
         rep.total_seconds, cfg.encode_out.c_str());
    return ok ? 0 : 1;
}
