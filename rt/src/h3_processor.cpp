// h3_processor.cpp -- Qwen3-VL image/video preprocessing for H3.
#include "h3_processor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace h3 {
namespace {

// Round-to-nearest-even F32 -> BF16 (same rule as torch.to(bfloat16) and
// qwen3vl::bf16_rne; kept local so the processor has no tower dependency).
uint16_t to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return uint16_t(u >> 16);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

// MiniMax-H3 Qwen3VLProcessor settings (processor/*_preprocessor_config.json).
constexpr int kImageMinPixels = 65536;
constexpr int kImageMaxPixels = 16777216;
constexpr int kVideoMinPixels = 4096;
constexpr int kVideoMaxPixels = 25165824;

bool image_target_dims(int height, int width, int factor, int &out_h, int &out_w,
                       std::string &err) {
    if (height <= 0 || width <= 0) {
        err = "image dimensions must be positive";
        return false;
    }
    if (double(std::max(height, width)) / double(std::min(height, width)) > 200.0) {
        err = "image aspect ratio exceeds 200";
        return false;
    }
    int h = int(std::rint(double(height) / factor)) * factor;
    int w = int(std::rint(double(width) / factor)) * factor;
    if (double(h) * double(w) > kImageMaxPixels) {
        const double beta = std::sqrt(double(height) * double(width) / kImageMaxPixels);
        h = std::max(factor, int(std::floor(double(height) / beta / factor)) * factor);
        w = std::max(factor, int(std::floor(double(width) / beta / factor)) * factor);
    } else if (double(h) * double(w) < kImageMinPixels) {
        const double beta = std::sqrt(kImageMinPixels / (double(height) * double(width)));
        h = int(std::ceil(double(height) * beta / factor)) * factor;
        w = int(std::ceil(double(width) * beta / factor)) * factor;
    }
    out_h = h;
    out_w = w;
    return true;
}

bool video_target_dims(int num_frames, int height, int width, int factor, int temporal_factor,
                       int &out_h, int &out_w, std::string &err) {
    if (height <= 0 || width <= 0) {
        err = "video dimensions must be positive";
        return false;
    }
    if (num_frames < temporal_factor) {
        err = "video needs at least " + std::to_string(temporal_factor) +
              " sampled frames for one temporal patch, got " + std::to_string(num_frames);
        return false;
    }
    if (height < factor || width < factor) {
        const double scale = std::max(double(factor) / height, double(factor) / width);
        height = int(height * scale);
        width = int(width * scale);
    }
    if (double(std::max(height, width)) / double(std::min(height, width)) > 200.0) {
        err = "video aspect ratio exceeds 200";
        return false;
    }
    int h = int(std::rint(double(height) / factor)) * factor;
    int w = int(std::rint(double(width) / factor)) * factor;
    const int t = int(std::ceil(double(num_frames) / temporal_factor)) * temporal_factor;
    if (double(t) * h * w > kVideoMaxPixels) {
        const double beta =
            std::sqrt(double(t) * double(height) * double(width) / kVideoMaxPixels);
        h = std::max(factor, int(std::floor(double(height) / beta / factor)) * factor);
        w = std::max(factor, int(std::floor(double(width) / beta / factor)) * factor);
    } else if (double(t) * h * w < kVideoMinPixels) {
        const double beta =
            std::sqrt(kVideoMinPixels / (double(t) * double(height) * double(width)));
        h = int(std::ceil(double(height) * beta / factor)) * factor;
        w = int(std::ceil(double(width) * beta / factor)) * factor;
    }
    out_h = h;
    out_w = w;
    return true;
}

// frames.size() must be grid_t*temporal_patch.  Output is the Qwen processor's
// flattened layout [grid_t, grid_h/merge, grid_w/merge, merge, merge, C, tp, p, p].
void patchify(const std::vector<const uint8_t *> &frames, int height, int width, int patch,
              int temporal_patch, int merge, std::vector<uint16_t> &out, H3Grid &grid) {
    const int grid_t = int(frames.size()) / temporal_patch;
    const int grid_h = height / patch;
    const int grid_w = width / patch;
    const int merge_h = grid_h / merge;
    const int merge_w = grid_w / merge;
    const size_t patch_values =
        size_t(3) * size_t(temporal_patch) * size_t(patch) * size_t(patch);
    out.clear();
    out.reserve(size_t(grid_t) * size_t(grid_h) * size_t(grid_w) * patch_values);
    for (int gt = 0; gt < grid_t; ++gt) {
        for (int mh = 0; mh < merge_h; ++mh) {
            for (int mw = 0; mw < merge_w; ++mw) {
                for (int ih = 0; ih < merge; ++ih) {
                    for (int iw = 0; iw < merge; ++iw) {
                        const int y0 = (mh * merge + ih) * patch;
                        const int x0 = (mw * merge + iw) * patch;
                        for (int c = 0; c < 3; ++c) {
                            for (int t = 0; t < temporal_patch; ++t) {
                                const uint8_t *src = frames[size_t(gt) * temporal_patch + t];
                                for (int ph = 0; ph < patch; ++ph) {
                                    const uint8_t *row = src + (size_t(y0 + ph) * width + x0) * 3;
                                    for (int pw = 0; pw < patch; ++pw) {
                                        const float v = (float(row[pw * 3 + c]) - 127.5f) / 127.5f;
                                        out.push_back(to_bf16(v));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    grid = {grid_t, grid_h, grid_w};
}

bool sample_indices(int num_frames, double fps, double sample_fps, std::vector<int> &indices,
                    std::string &err) {
    indices.clear();
    if (num_frames <= 0) {
        err = "video must have at least one frame";
        return false;
    }
    if (!(fps > 0) || !(sample_fps > 0) || !std::isfinite(fps) || !std::isfinite(sample_fps)) {
        err = "fps and sample_fps must be positive finite numbers";
        return false;
    }
    const double stride = fps / sample_fps;
    double cursor = 0.0;
    for (int guard = 0; guard < num_frames * 8 + 64; ++guard) {
        const long r = long(std::rint(cursor));
        if (r >= num_frames) break;
        if (indices.empty() || r > indices.back()) indices.push_back(int(r));
        cursor += stride;
    }
    if (indices.empty()) {
        err = "video sampling produced no frames";
        return false;
    }
    return true;
}

}  // namespace

bool h3_process_image_rgb(const uint8_t *rgb, int height, int width, H3Pixels &out,
                          std::string &err) {
    out = H3Pixels{};
    const int factor = out.patch * out.merge;
    int target_h = 0, target_w = 0;
    if (!image_target_dims(height, width, factor, target_h, target_w, err)) return false;
    if (target_h != height || target_w != width) {
        err = "Qwen3VLProcessor would resize the image from " + std::to_string(height) + "x" +
              std::to_string(width) + " to " + std::to_string(target_h) + "x" +
              std::to_string(target_w) +
              "; the media front-end must provide the resized canvas (bicubic resize is P1)";
        return false;
    }
    std::vector<const uint8_t *> frames(size_t(out.temporal_patch), rgb);
    patchify(frames, height, width, out.patch, out.temporal_patch, out.merge, out.data,
             out.grid);
    return true;
}

bool h3_process_video_rgb(const uint8_t *rgb, int num_frames, int height, int width, double fps,
                          double sample_fps, H3Pixels &out, std::string &err) {
    out = H3Pixels{};
    std::vector<int> indices;
    if (!sample_indices(num_frames, fps, sample_fps, indices, err)) return false;
    if (int(indices.size()) < out.temporal_patch) {
        err = "reference video is sampled at " + std::to_string(sample_fps) +
              " fps and merged in groups of " + std::to_string(out.temporal_patch) +
              "; it needs at least " +
              std::to_string(int(std::rint(double(out.temporal_patch - 1) * fps / sample_fps)) +
                             1) +
              " frames";
        return false;
    }
    const int factor = out.patch * out.merge;
    int target_h = 0, target_w = 0;
    if (!video_target_dims(int(indices.size()), height, width, factor, out.temporal_patch,
                           target_h, target_w, err))
        return false;
    if (target_h != height || target_w != width) {
        err = "Qwen3VLProcessor would resize the video frames from " + std::to_string(height) +
              "x" + std::to_string(width) + " to " + std::to_string(target_h) + "x" +
              std::to_string(target_w) + " for " + std::to_string(indices.size()) +
              " sampled frames; the media front-end must provide the resized canvas (bicubic "
              "resize is P1)";
        return false;
    }

    std::vector<const uint8_t *> sampled;
    sampled.reserve(indices.size());
    for (int idx : indices) {
        sampled.push_back(rgb + size_t(idx) * size_t(height) * size_t(width) * 3);
    }
    const int padded = int((sampled.size() + out.temporal_patch - 1) / out.temporal_patch) *
                       out.temporal_patch;
    while (int(sampled.size()) < padded) sampled.push_back(sampled.back());
    out.sampled_indices = indices;
    patchify(sampled, height, width, out.patch, out.temporal_patch, out.merge, out.data,
             out.grid);
    return true;
}

}  // namespace h3
