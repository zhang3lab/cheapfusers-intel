// h3_presentation.h -- MiniMax-H3 presentation, attention targets and mRoPE.
//
// Native counterparts of:
//   * diffusers MiniMaxH3Ref2VATextEncoderStep._build_presentation
//   * SGLang minimax_h3 presentation helpers
//   * Qwen3-VL's get_rope_index (3D mRoPE positions)
//
// The presentation is the Qwen3-VL token stream of one request:
// per reference in request order an optional `<Audio j>: ` label, `<Picture i>: `
// + image vision block, or `<Video k>: ` + one timestamped vision block per
// temporal block; then the verbatim prompt.  Audio contributes no vision
// tokens.  See presentation.py / encoders.py for the reference semantics.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "h3_tokenizer.h"

namespace h3 {

struct H3Grid {
    int t = 0, h = 0, w = 0;
};

enum class H3ConditionType { Image, Video, Audio };

// One entry in request order.  `ordinal` is the 1-based label index within its
// modality (image i, video k, audio j).
struct H3Condition {
    H3ConditionType type = H3ConditionType::Image;
    int ordinal = 0;
    H3Grid grid;                              // image / video
    std::vector<double> video_block_timestamps;   // video: one per temporal block
};

struct H3Presentation {
    std::vector<int32_t> ids;                  // Qwen3-VL token ids
    std::vector<int32_t> token_tags;           // H3 AdaLN tags: 1 text, 0 vision
    std::vector<int32_t> mm_token_type_ids;    // Qwen: 0 text, 1 image, 2 video
    std::vector<int32_t> visual_pos;           // -1 or pooler/feature row
    std::vector<uint8_t> video_mask;           // only <|video_pad|> content tokens
    std::vector<H3Grid> image_grids;           // one per image reference
    std::vector<H3Grid> video_grids;           // one per video reference
    std::vector<int64_t> positions;            // [3][S], channel-major
    int text_tokens = 0;
    int vision_tokens = 0;
};

// Number of vision tokens a grid contributes (spatial merge 2x2).
int64_t h3_grid_tokens(const H3Grid &g);

// Sample a num_frames @ fps reference video the way the H3 conditioner does
// (2 fps default, temporal merge 2, timestamps are the mean of each merged
// pair, Python `round` semantics).  Returns one token count per temporal block
// and returns the block timestamps in the same order.
bool h3_sample_video_blocks(int num_frames, double fps, double sample_fps,
                            int temporal_patch, const H3Grid &grid,
                            std::vector<int> &token_counts,
                            std::vector<double> &block_timestamps,
                            std::string &err);

// Build ids/tags/mm types/grids from a request presentation.
bool h3_build_presentation(const Qwen2Tokenizer &tok, const std::string &prompt,
                           const std::vector<H3Condition> &conditions,
                           H3Presentation &out, std::string &err);

// Qwen3-VL get_rope_index equivalent.  image_grids has one row per image;
// video_grids has one row per video reference and is split into one row per
// temporal block (T=1) like the reference implementation.  positions is
// [3][S], channel-major.
bool h3_rope_index(const std::vector<int32_t> &ids,
                   const std::vector<int32_t> &mm_token_type_ids,
                   const std::vector<H3Grid> &image_grids,
                   const std::vector<H3Grid> &video_grids,
                   std::vector<int64_t> &positions, std::string &err);

}  // namespace h3
