// h3_processor.h -- native Qwen3-VL image/video preprocessing for H3.
//
// The media front-end (FFmpeg, not linked) decodes and resizes the reference to
// the H3 canvas; this module performs the Qwen3-VL processor's rescale/normalize
// (uint8 RGB -> BF16 [-1,1]), temporal sampling (2 fps), temporal patch padding,
// spatial merge-block patch order and grid calculation.
//
// Sizes are checked against the Qwen3VLProcessor smart_resize rules.  Frames
// that the reference processor would resize are rejected with an explicit error;
// the bicubic resize stage belongs to the media front-end (P1).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "h3_presentation.h"

namespace h3 {

struct H3Pixels {
    int patch = 16;
    int temporal_patch = 2;
    int merge = 2;
    H3Grid grid;
    std::vector<int> sampled_indices;   // video only
    // [grid.t*grid.h*grid.w][3*temporal_patch*patch*patch], BF16 bit patterns
    std::vector<uint16_t> data;
};

// uint8 RGB, HWC row-major.
bool h3_process_image_rgb(const uint8_t *rgb, int height, int width, H3Pixels &out,
                          std::string &err);
bool h3_process_video_rgb(const uint8_t *rgb, int num_frames, int height, int width,
                          double fps, double sample_fps, H3Pixels &out, std::string &err);

}  // namespace h3
