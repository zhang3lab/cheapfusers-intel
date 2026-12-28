// h3_layout.cpp -- ref2va layout, schedule and patchify (see h3_layout.h).
#include "h3_layout.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace h3 {
namespace {

constexpr double kFrameRescale = 5.0 / 3.0;
constexpr int kFramePerLatent[5] = {1, 4, 4, 4, 4};
constexpr double kSpatialScale = 32.0;

std::vector<double> spatial_grid(int dim, int patch, double sqrt_area) {
    const int num = dim / patch;
    const double ratio = double(dim) / sqrt_area;
    const double left = (1.0 - ratio) / 2.0;
    // NumPy's endpoint=False linspace precomputes step = (stop-start)/num and
    // then forms start + arange*step; the reference positions depend on that
    // rounding order.
    const double stop = left + ratio;
    const double step = (stop - left) / double(num);
    std::vector<double> grid(size_t(num), 0.0);
    for (int i = 0; i < num; ++i) {
        volatile double prod = double(i) * step;
        const double v = left + double(prod);
        grid[size_t(i)] = v * kSpatialScale;
    }
    return grid;
}

double video_span(int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += kFrameRescale * double(kFramePerLatent[i % 5]);
    return s;
}

// NumPy's pairwise summation for float64 (block size 128, eight unrolled
// accumulators).  The fl2va last-keyframe anchor is `spans.sum()` in the
// reference, which differs from the sequential sum above in the last ulp from
// 16 latent frames onward; keep the two orders separate by call site.
double pairwise_sum(const double *a, int n) {
    if (n < 8) {
        double res = 0.0;
        for (int i = 0; i < n; ++i) res += a[i];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; ++j) r[j] = a[j];
        int i = 8;
        const int stop = n - (n % 8);
        for (; i < stop; i += 8)
            for (int j = 0; j < 8; ++j) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) +
                     ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    int n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}

double video_span_pairwise(int n) {
    std::vector<double> spans(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
        spans[size_t(i)] = kFrameRescale * double(kFramePerLatent[i % 5]);
    return pairwise_sum(spans.data(), n);
}

std::vector<double> temporal_grid(int n, double origin) {
    // torch: origin + cat([0, spans[:-1].cumsum(0)]); accumulate the spans from
    // zero before adding the origin, not origin-first.
    std::vector<double> out(size_t(n), 0.0);
    double cum = 0.0;
    for (int i = 0; i < n; ++i) {
        out[size_t(i)] = origin + cum;
        cum += kFrameRescale * double(kFramePerLatent[i % 5]);
    }
    return out;
}

struct FrameGrid {
    int rows = 0;
    std::vector<double> h, w;
};

FrameGrid frame_grid(int h, int w, int patch_h, int patch_w) {
    if (h % patch_h || w % patch_w) {
        // caller validates and reports the more useful message
    }
    FrameGrid g;
    const double area = std::sqrt(double(h) * double(w));
    g.h = spatial_grid(h, patch_h, area);
    g.w = spatial_grid(w, patch_w, area);
    g.rows = int(g.h.size() * g.w.size());
    return g;
}

void add_run(std::vector<LayoutRun> &runs, int lo, int hi, int row) {
    if (hi <= lo) return;
    if (!runs.empty()) {
        LayoutRun &last = runs.back();
        if (last.hi == lo && last.row + (last.hi - last.lo) == row) {
            last.hi = hi;
            return;
        }
    }
    runs.push_back({lo, hi, row});
}

bool validate_positive(int v, const char *what, std::string &err) {
    if (v <= 0) {
        err = std::string(what) + " must be positive";
        return false;
    }
    return true;
}

}  // namespace

bool build_layout(const LayoutInput &in, Layout &out, std::string &err) {
    out = Layout{};
    if (in.text_len < 0) {
        err = "layout: negative text length";
        return false;
    }
    if (in.text_len > 0 && !in.text_token_tags) {
        err = "layout: text_token_tags is null";
        return false;
    }
    if (!validate_positive(in.target_latent_t, "target_latent_t", err) ||
        !validate_positive(in.target_latent_h, "target_latent_h", err) ||
        !validate_positive(in.target_latent_w, "target_latent_w", err) ||
        !validate_positive(in.target_audio_t, "target_audio_t", err))
        return false;
    if (in.target_latent_h % in.patch_h || in.target_latent_w % in.patch_w) {
        err = "layout: target latent h/w must be divisible by the patch h/w";
        return false;
    }
    if (in.audio_channels <= 0) {
        err = "layout: audio_channels must be positive";
        return false;
    }

    const int tfr = (in.target_latent_h / in.patch_h) * (in.target_latent_w / in.patch_w);
    const int target_video_rows = in.target_latent_t * tfr;
    const int target_audio_rows = in.target_audio_t * in.audio_channels;

    int cursor = in.text_len;
    double rotary_time = double(in.text_len);   // shared fp64 audio/video clock
    int next_video_row = 0, next_audio_row = 0;
    int cond_video = 0, cond_audio = 0;
    std::vector<int32_t> video_indices, audio_indices;

    const FrameGrid target_frame = frame_grid(in.target_latent_h, in.target_latent_w,
                                              in.patch_h, in.patch_w);

    // text rows
    out.tags.assign(size_t(in.text_len), 1);
    for (int i = 0; i < in.text_len; ++i) out.tags[size_t(i)] = in.text_token_tags[i];
    out.positions.assign(size_t(in.text_len) * 3, 0.0);
    for (int i = 0; i < in.text_len; ++i) out.positions[size_t(i) * 3] = double(i);

    auto add_video_rows = [&](int rows, const FrameGrid &frame, bool image,
                              const std::vector<double> *tgrid) {
        const int lo = cursor;
        add_run(out.video_runs, lo, lo + rows, next_video_row);
        const int frame_rows = frame.rows;
        const int latent_frames = rows / frame_rows;
        for (int r = 0; r < rows; ++r) {
            const int f = r / frame_rows;
            const int q = r % frame_rows;
            const int hb = q / int(frame.w.size());
            const int wb = q % int(frame.w.size());
            const size_t at = size_t(lo + r) * 3;
            out.positions[at] = image ? rotary_time : (*tgrid)[size_t(f)];
            out.positions[at + 1] = frame.h[size_t(hb)];
            out.positions[at + 2] = frame.w[size_t(wb)];
        }
        for (int r = 0; r < rows; ++r) out.tags[size_t(lo + r)] = 0;
        for (int r = 0; r < rows; ++r) video_indices.push_back(int32_t(lo + r));
        cursor += rows;
        (void)latent_frames;
    };
    auto add_audio_rows = [&](int audio_t, const FrameGrid &frame, bool is_target) {
        const int rows = audio_t * in.audio_channels;
        const int lo = cursor;
        add_run(out.audio_runs, lo, lo + rows, next_audio_row);
        if (out.positions.size() < size_t(lo + rows) * 3)
            out.positions.resize(size_t(lo + rows) * 3, 0.0);
        for (int ch = 0; ch < in.audio_channels; ++ch) {
            for (int t = 0; t < audio_t; ++t) {
                const size_t at = size_t(lo + ch * audio_t + t) * 3;
                out.positions[at] = rotary_time + double(t);
                out.positions[at + 1] = 0.0;
                out.positions[at + 2] = (ch == 0 ? frame.w.front() : frame.w.back());
            }
        }
        for (int r = 0; r < rows; ++r) {
            out.tags[size_t(lo + r)] = 2;
            audio_indices.push_back(int32_t(lo + r));
        }
        cursor += rows;
        (void)is_target;
    };
    // Reserve the tags array for all ref blocks + target rows as we append.
    out.tags.resize(size_t(in.text_len), 1);
    out.positions.resize(size_t(in.text_len) * 3, 0.0);

    // Keyframe rows are packed immediately after text (before reference blocks)
    // but are anchored on the target timeline, so their time coordinates are
    // filled in after the reference clock has advanced to the target origin.
    struct KeyframeRecord {
        int lo = 0, rows = 0, frame_index = 0;
    };
    std::vector<KeyframeRecord> keyframe_records;
    for (const LayoutBlock &b : in.keyframes) {
        if (b.kind != LayoutBlock::Kind::Keyframe) {
            err = "layout: keyframe blocks must use Kind::Keyframe";
            return false;
        }
        if (!validate_positive(b.latent_t, "keyframe latent_t", err) ||
            !validate_positive(b.latent_h, "keyframe latent_h", err) ||
            !validate_positive(b.latent_w, "keyframe latent_w", err))
            return false;
        if (b.latent_t != 1) {
            err = "layout: keyframes must encode to one latent frame";
            return false;
        }
        if (b.latent_h != in.target_latent_h || b.latent_w != in.target_latent_w) {
            err = "layout: keyframes must be encoded on the target canvas";
            return false;
        }
        if (b.audio_t != 0) {
            err = "layout: keyframe cannot carry audio rows";
            return false;
        }
        if (b.frame_index != 0 && b.frame_index != -1) {
            err = "layout: keyframe frame_index must be 0 (first) or -1 (last)";
            return false;
        }
        const int rows = target_frame.rows;
        const int lo = cursor;
        out.tags.resize(size_t(cursor + rows), 0);
        out.positions.resize(size_t(cursor + rows) * 3, 0.0);
        add_run(out.video_runs, lo, lo + rows, next_video_row);
        for (int r = 0; r < rows; ++r) video_indices.push_back(int32_t(lo + r));
        cursor += rows;
        cond_video += rows;
        next_video_row += rows;
        keyframe_records.push_back({lo, rows, b.frame_index});
    }

    for (const LayoutBlock &b : in.blocks) {
        if (b.kind == LayoutBlock::Kind::Image) {
            if (!validate_positive(b.latent_t, "image latent_t", err) ||
                !validate_positive(b.latent_h, "image latent_h", err) ||
                !validate_positive(b.latent_w, "image latent_w", err))
                return false;
            if (b.latent_h % in.patch_h || b.latent_w % in.patch_w) {
                err = "layout: image latent h/w not divisible by patch";
                return false;
            }
            if (b.latent_t != 1) {
                err = "layout: image references must encode to one latent frame";
                return false;
            }
            if (b.audio_t != 0) {
                err = "layout: image reference cannot carry audio rows";
                return false;
            }
            FrameGrid fg = frame_grid(b.latent_h, b.latent_w, in.patch_h, in.patch_w);
            const int rows = b.latent_t * fg.rows;
            out.tags.resize(size_t(cursor + rows), 0);
            out.positions.resize(size_t(cursor + rows) * 3, 0.0);
            add_video_rows(rows, fg, true, nullptr);
            cond_video += rows;
            next_video_row += rows;
            rotary_time += 1.0;
        } else if (b.kind == LayoutBlock::Kind::Audio) {
            if (!validate_positive(b.audio_t, "audio latent_t", err)) return false;
            if (b.latent_t || b.latent_h || b.latent_w) {
                err = "layout: audio reference cannot carry visual geometry";
                return false;
            }
            const int rows = b.audio_t * in.audio_channels;
            out.tags.resize(size_t(cursor + rows), 2);
            out.positions.resize(size_t(cursor + rows) * 3, 0.0);
            add_audio_rows(b.audio_t, target_frame, false);
            cond_audio += rows;
            next_audio_row += rows;
            rotary_time += double(b.audio_t);
        } else {
            if (!validate_positive(b.latent_t, "video latent_t", err) ||
                !validate_positive(b.latent_h, "video latent_h", err) ||
                !validate_positive(b.latent_w, "video latent_w", err))
                return false;
            if (b.latent_h % in.patch_h || b.latent_w % in.patch_w) {
                err = "layout: video latent h/w not divisible by patch";
                return false;
            }
            if (b.audio_t < 0) {
                err = "layout: negative video soundtrack length";
                return false;
            }
            FrameGrid fg = frame_grid(b.latent_h, b.latent_w, in.patch_h, in.patch_w);
            const int vrows = b.latent_t * fg.rows;
            const int arows = b.audio_t * in.audio_channels;
            out.tags.resize(size_t(cursor + arows + vrows), 0);
            out.positions.resize(size_t(cursor + arows + vrows) * 3, 0.0);
            if (arows) {
                add_audio_rows(b.audio_t, fg, false);
                cond_audio += arows;
                next_audio_row += arows;
            }
            const std::vector<double> tgrid = temporal_grid(b.latent_t, rotary_time);
            add_video_rows(vrows, fg, false, &tgrid);
            cond_video += vrows;
            next_video_row += vrows;
            rotary_time += std::max(double(b.audio_t), video_span(b.latent_t));
        }
    }

    // target audio and target video share the reference clock; the target audio
    // does not advance it (matching the reference builder).
    const double target_origin = rotary_time;
    const int lo_a = cursor;
    out.tags.resize(size_t(lo_a + target_audio_rows), 2);
    out.positions.resize(size_t(lo_a + target_audio_rows) * 3, 0.0);
    add_audio_rows(in.target_audio_t, target_frame, true);
    const int lo_v = cursor;
    out.tags.resize(size_t(lo_v + target_video_rows), 0);
    out.positions.resize(size_t(lo_v + target_video_rows) * 3, 0.0);
    const std::vector<double> target_tgrid = temporal_grid(in.target_latent_t, rotary_time);
    add_video_rows(target_video_rows, target_frame, false, &target_tgrid);

    for (const KeyframeRecord &k : keyframe_records) {
        const double t =
                k.frame_index == 0
                        ? target_origin
                        : target_origin + video_span_pairwise(in.target_latent_t) -
                                  kFrameRescale;
        const int wsize = int(target_frame.w.size());
        for (int r = 0; r < k.rows; ++r) {
            const int q = r % target_frame.rows;
            const size_t at = size_t(k.lo + r) * 3;
            out.positions[at] = t;
            out.positions[at + 1] = target_frame.h[size_t(q / wsize)];
            out.positions[at + 2] = target_frame.w[size_t(q % wsize)];
        }
    }

    out.S_real = cursor;
    out.n_cond_video = cond_video;
    out.n_cond_audio = cond_audio;
    out.target_audio_start = lo_a;
    out.target_video_start = lo_v;
    out.target_audio_rows = target_audio_rows;
    out.target_video_rows = target_video_rows;
    out.n_video = cond_video + target_video_rows;
    out.n_audio = cond_audio + target_audio_rows;
    out.video_indices = std::move(video_indices);
    out.audio_indices = std::move(audio_indices);

    out.video_of.assign(size_t(out.S_real), -1);
    out.audio_of.assign(size_t(out.S_real), -1);
    for (const auto &r : out.video_runs)
        for (int i = 0; i < r.hi - r.lo; ++i)
            out.video_of[size_t(r.lo + i)] = r.row + i;
    for (const auto &r : out.audio_runs)
        for (int i = 0; i < r.hi - r.lo; ++i)
            out.audio_of[size_t(r.lo + i)] = r.row + i;
    return true;
}

namespace {

std::vector<float> torch_linspace_f32(float start, float end, int n) {
    std::vector<float> out(size_t(n), 0.0f);
    if (n <= 0) return out;
    if (n == 1) {
        out[0] = start;
        return out;
    }
    const float step = (end - start) / float(n - 1);
    const int halfway = n / 2;
    for (int i = 0; i < n; ++i) {
        // PyTorch's CPU linspace evaluates start + step*i for the first half and
        // end - step*(n-1-i) for the second half; FMA is part of the contract.
        if (i < halfway) out[size_t(i)] = std::fma(step, float(i), start);
        else out[size_t(i)] = std::fma(-step, float(n - 1 - i), end);
    }
    return out;
}

}  // namespace

void generate_schedule(int num_steps, double shift, std::vector<float> &sigmas,
                       std::vector<float> &timesteps) {
    sigmas.clear();
    timesteps.clear();
    if (num_steps <= 0 || !(shift > 0.0)) return;
    const int grid = num_steps + 1;
    std::vector<float> base = torch_linspace_f32(1.0f, 0.0f, grid);
    const float s = float(shift);
    const float sm1 = float(shift - 1.0);
    std::vector<float> shifted;
    shifted.reserve(size_t(grid));
    for (float b : base) {
        const float num = s * b;
        volatile float prod = sm1 * b;
        const float den = 1.0f + float(prod);
        shifted.push_back(num / den);
    }
    // torch.unique_consecutive collapses equal consecutive fp32 values.
    for (float v : shifted) {
        if (sigmas.empty() || sigmas.back() != v) sigmas.push_back(v);
    }
    if (!sigmas.empty() && sigmas.back() > 0.0f) sigmas.push_back(0.0f);
    if (sigmas.size() >= 1) {
        timesteps.reserve(sigmas.size() - 1);
        for (size_t i = 0; i + 1 < sigmas.size(); ++i) timesteps.push_back(1.0f - sigmas[i]);
    }
}

bool patchify_video_latent(const float *latent, int channels, int t, int h, int w,
                           int patch_t, int patch_h, int patch_w,
                           std::vector<float> &rows, std::string &err) {
    rows.clear();
    if (!latent) {
        err = "patchify: null latent";
        return false;
    }
    if (channels <= 0 || t <= 0 || h <= 0 || w <= 0 || patch_t <= 0 || patch_h <= 0 ||
        patch_w <= 0) {
        err = "patchify: geometry must be positive";
        return false;
    }
    if (t % patch_t || h % patch_h || w % patch_w) {
        err = "patchify: latent shape is not divisible by the patch";
        return false;
    }
    const int ot = t / patch_t;
    const int oh = h / patch_h;
    const int ow = w / patch_w;
    const int row_width = channels * patch_t * patch_h * patch_w;
    rows.resize(size_t(ot) * oh * ow * row_width);
    size_t dst = 0;
    for (int tt = 0; tt < ot; ++tt)
        for (int hh = 0; hh < oh; ++hh)
            for (int ww = 0; ww < ow; ++ww)
                for (int c = 0; c < channels; ++c)
                    for (int dt = 0; dt < patch_t; ++dt)
                        for (int dh = 0; dh < patch_h; ++dh)
                            for (int dw = 0; dw < patch_w; ++dw) {
                                const size_t src =
                                    (((size_t(c) * t + (tt * patch_t + dt)) * h +
                                      (hh * patch_h + dh)) *
                                     size_t(w)) +
                                    size_t(ww * patch_w + dw);
                                rows[dst++] = latent[src];
                            }
    return true;
}

}  // namespace h3
