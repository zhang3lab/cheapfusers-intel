// h3_presentation.cpp -- H3 presentation + Qwen3-VL mRoPE positions.
#include "h3_presentation.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace h3 {
namespace {

std::string one_decimal(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.1f", v);
    return std::string(buf);
}

bool validate_grid(const H3Grid &g, std::string &err) {
    if (g.t <= 0 || g.h <= 0 || g.w <= 0) {
        err = "grid dimensions must be positive";
        return false;
    }
    if ((g.h % 2) != 0 || (g.w % 2) != 0) {
        err = "grid h/w must be multiples of the spatial merge size 2";
        return false;
    }
    return true;
}

}  // namespace

int64_t h3_grid_tokens(const H3Grid &g) {
    return int64_t(g.t) * int64_t(g.h / 2) * int64_t(g.w / 2);
}

bool h3_sample_video_blocks(int num_frames, double fps, double sample_fps,
                            int temporal_patch, const H3Grid &grid,
                            std::vector<int> &token_counts,
                            std::vector<double> &block_timestamps, std::string &err) {
    token_counts.clear();
    block_timestamps.clear();
    if (num_frames <= 0) {
        err = "video must have at least one frame";
        return false;
    }
    if (!(fps > 0) || !(sample_fps > 0) || !std::isfinite(fps) || !std::isfinite(sample_fps)) {
        err = "fps and sample_fps must be positive finite numbers";
        return false;
    }
    if (temporal_patch <= 0) {
        err = "temporal_patch must be positive";
        return false;
    }
    if (!validate_grid(grid, err)) return false;
    const double stride = fps / sample_fps;
    std::vector<int> indices;
    double cursor = 0.0;
    // Python round() is round-half-to-even; std::rint under the default
    // FE_TONEAREST mode matches it.
    for (int guard = 0; guard < num_frames * 8 + 64; ++guard) {
        const long r = long(std::rint(cursor));
        if (r >= num_frames) break;
        if (indices.empty() || r > indices.back()) indices.push_back(int(r));
        cursor += stride;
    }
    if (int(indices.size()) < temporal_patch) {
        const long minimum = long(std::rint(double(temporal_patch - 1) * stride)) + 1;
        err = "reference video is sampled at " + std::to_string(sample_fps) +
              " fps and merged in groups of " + std::to_string(temporal_patch) +
              "; it needs at least " + std::to_string(minimum) + " frames, got " +
              std::to_string(num_frames);
        return false;
    }
    std::vector<double> timestamps;
    timestamps.reserve(indices.size() + size_t(temporal_patch));
    for (size_t i = 0; i < indices.size(); ++i) timestamps.push_back(double(i) / sample_fps);
    const int pad = (-int(timestamps.size())) % temporal_patch;
    for (int i = 0; i < pad; ++i) timestamps.push_back(timestamps.back());
    const int blocks = int(timestamps.size()) / temporal_patch;
    if (grid.t != blocks) {
        err = "processor merged the reference video into " + std::to_string(grid.t) +
              " temporal blocks, but the presentation labels " + std::to_string(blocks);
        return false;
    }
    for (int b = 0; b < blocks; ++b) {
        const double a = timestamps[size_t(b) * temporal_patch];
        const double z = timestamps[size_t(b) * temporal_patch + temporal_patch - 1];
        block_timestamps.push_back((a + z) / 2.0);
        token_counts.push_back((grid.h / 2) * (grid.w / 2));
    }
    return true;
}

bool h3_build_presentation(const Qwen2Tokenizer &tok, const std::string &prompt,
                           const std::vector<H3Condition> &conditions,
                           H3Presentation &out, std::string &err) {
    out = H3Presentation{};
    if (prompt.empty()) {
        err = "prompt must be non-empty";
        return false;
    }
    const int32_t vision_start = tok.token_id("<|vision_start|>");
    const int32_t vision_end = tok.token_id("<|vision_end|>");
    const int32_t image_pad = tok.token_id("<|image_pad|>");
    const int32_t video_pad = tok.token_id("<|video_pad|>");
    if (vision_start < 0 || vision_end < 0 || image_pad < 0 || video_pad < 0) {
        err = "tokenizer is missing the Qwen3-VL vision tokens";
        return false;
    }

    int seen_image = 0, seen_video = 0, seen_audio = 0;
    std::vector<int32_t> ids, tags;

    auto emit_text = [&](const std::string &text) -> bool {
        std::vector<int32_t> t;
        if (!tok.encode(text, t, err)) return false;
        ids.insert(ids.end(), t.begin(), t.end());
        tags.insert(tags.end(), t.size(), 1);
        return true;
    };
    auto emit_vision = [&](int32_t pad, int64_t count) -> bool {
        if (count <= 0) {
            err = "vision block needs a positive token count";
            return false;
        }
        ids.push_back(vision_start);
        tags.push_back(0);
        for (int64_t i = 0; i < count; ++i) {
            ids.push_back(pad);
            tags.push_back(0);
        }
        ids.push_back(vision_end);
        tags.push_back(0);
        return true;
    };

    for (const H3Condition &c : conditions) {
        if (c.type == H3ConditionType::Image) {
            ++seen_image;
            if (c.ordinal != seen_image) {
                err = "image ordinals must be consecutive starting at 1";
                return false;
            }
            if (!validate_grid(c.grid, err)) return false;
            if (!emit_text("<Picture " + std::to_string(c.ordinal) + ">: ")) return false;
            if (!emit_vision(image_pad, h3_grid_tokens(c.grid))) return false;
            out.image_grids.push_back(c.grid);
        } else if (c.type == H3ConditionType::Video) {
            ++seen_video;
            if (c.ordinal != seen_video) {
                err = "video ordinals must be consecutive starting at 1";
                return false;
            }
            if (!validate_grid(c.grid, err)) return false;
            if (int(c.video_block_timestamps.size()) != c.grid.t) {
                err = "video needs one timestamp per temporal block";
                return false;
            }
            if (!emit_text("<Video " + std::to_string(c.ordinal) + ">: ")) return false;
            const int64_t count = int64_t(c.grid.h / 2) * int64_t(c.grid.w / 2);
            for (double ts : c.video_block_timestamps) {
                if (!std::isfinite(ts)) {
                    err = "video block timestamp is not finite";
                    return false;
                }
                if (!emit_text("<" + one_decimal(ts) + " seconds>")) return false;
                if (!emit_vision(video_pad, count)) return false;
            }
            out.video_grids.push_back(c.grid);
        } else {
            ++seen_audio;
            if (c.ordinal != seen_audio) {
                err = "audio ordinals must be consecutive starting at 1";
                return false;
            }
            if (!emit_text("<Audio " + std::to_string(c.ordinal) + ">: ")) return false;
        }
    }
    if (!emit_text(prompt)) return false;

    out.ids = std::move(ids);
    out.token_tags = std::move(tags);
    out.mm_token_type_ids.assign(out.ids.size(), 0);
    out.visual_pos.assign(out.ids.size(), -1);
    out.video_mask.assign(out.ids.size(), 0);
    int32_t next_visual = 0;
    for (size_t i = 0; i < out.ids.size(); ++i) {
        if (out.ids[i] == image_pad) {
            out.mm_token_type_ids[i] = 1;
        } else if (out.ids[i] == video_pad) {
            out.mm_token_type_ids[i] = 2;
            out.video_mask[i] = 1;
        } else {
            continue;
        }
        out.visual_pos[i] = next_visual++;
    }
    for (int32_t t : out.token_tags) {
        if (t == 1) ++out.text_tokens;
        else if (t == 0) ++out.vision_tokens;
    }
    if (!h3_rope_index(out.ids, out.mm_token_type_ids, out.image_grids, out.video_grids,
                       out.positions, err))
        return false;
    return true;
}

bool h3_rope_index(const std::vector<int32_t> &ids,
                   const std::vector<int32_t> &mm_token_type_ids,
                   const std::vector<H3Grid> &image_grids,
                   const std::vector<H3Grid> &video_grids,
                   std::vector<int64_t> &positions, std::string &err) {
    const size_t S = ids.size();
    if (mm_token_type_ids.size() != S) {
        err = "mm_token_type_ids length does not match ids";
        return false;
    }
    positions.assign(3 * S, 0);

    // Qwen3-VL splits each video grid into one grid row per temporal block and
    // consumes them in sequence (repeat_interleave by T, then T=1).
    std::vector<H3Grid> expanded_video;
    for (const H3Grid &g : video_grids) {
        if (g.t <= 0) {
            err = "video grid t must be positive";
            return false;
        }
        for (int t = 0; t < g.t; ++t) expanded_video.push_back({1, g.h, g.w});
    }

    size_t image_i = 0, video_i = 0;
    int64_t current_pos = 0;
    size_t i = 0;
    while (i < S) {
        const int type = mm_token_type_ids[i];
        if (type < 0 || type > 2) {
            err = "mm_token_type_ids must be 0 (text), 1 (image) or 2 (video)";
            return false;
        }
        size_t j = i + 1;
        while (j < S && mm_token_type_ids[j] == type) ++j;
        const size_t len = j - i;
        if (type == 0) {
            for (size_t k = 0; k < len; ++k) {
                const int64_t p = current_pos + int64_t(k);
                positions[0 * S + i + k] = p;
                positions[1 * S + i + k] = p;
                positions[2 * S + i + k] = p;
            }
            current_pos += int64_t(len);
        } else {
            H3Grid g;
            if (type == 1) {
                if (image_i >= image_grids.size()) {
                    err = "image token run without a matching image grid";
                    return false;
                }
                g = image_grids[image_i++];
            } else {
                if (video_i >= expanded_video.size()) {
                    err = "video token run without a matching video grid";
                    return false;
                }
                g = expanded_video[video_i++];
            }
            if ((g.h % 2) != 0 || (g.w % 2) != 0) {
                err = "vision grid h/w must be multiples of the spatial merge size 2";
                return false;
            }
            const int64_t llm_t = g.t, llm_h = g.h / 2, llm_w = g.w / 2;
            const int64_t expected = llm_t * llm_h * llm_w;
            if (expected != int64_t(len)) {
                err = "vision token run length does not match its grid";
                return false;
            }
            size_t idx = i;
            for (int64_t t = 0; t < llm_t; ++t)
                for (int64_t h = 0; h < llm_h; ++h)
                    for (int64_t w = 0; w < llm_w; ++w) {
                        positions[0 * S + idx] = current_pos + t;
                        positions[1 * S + idx] = current_pos + h;
                        positions[2 * S + idx] = current_pos + w;
                        ++idx;
                    }
            current_pos += std::max({llm_t, llm_h, llm_w});
        }
        i = j;
    }
    if (image_i != image_grids.size() || video_i != expanded_video.size()) {
        err = "unused image/video grid rows in rope index";
        return false;
    }
    return true;
}

}  // namespace h3
