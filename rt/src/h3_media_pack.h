// h3_media_pack.h -- reader for the FFmpeg media pack written by
// tools/h3_preprocess.py.
//
// The pack is produced by an external Python/FFmpeg step and holds raw RGB
// frames and 32 kHz stereo float waveforms plus the metadata `rt` needs to
// build the native H3 presentation and run the encoders.  Nothing here calls
// FFmpeg or decodes media.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "h3_presentation.h"

namespace h3 {

enum class H3MediaKind { Image = 0, Video = 1, Audio = 2 };

struct H3MediaAudio {
    bool present = false;
    int channels = 0;
    int samples = 0;
    int sample_rate = 0;
    // Channel-major [channels][samples], as the native audio encoder expects.
    std::vector<float> data;
};

struct H3MediaCondition {
    int index = -1;
    H3MediaKind kind = H3MediaKind::Image;
    int ordinal = 0;
    std::string role = "reference";   // "reference" or "keyframe"
    int frame_index = 0;              // keyframe semantic anchor: 0 first, -1 last
    std::string uri;
    int width = 0, height = 0;
    // image: [height][width][3]; video: 24 fps canvas [frames][height][width][3].
    std::vector<uint8_t> rgb;
    int frames = 0;
    double fps = 24.0;
    // video conditioner frames: already 2 fps sampled and processor-resized.
    int qwen_frames = 0;
    double qwen_fps = 2.0;
    int qwen_width = 0, qwen_height = 0;
    std::vector<uint8_t> qwen_rgb;
    H3Grid qwen_grid;
    std::vector<double> block_timestamps;
    // A video may carry its own soundtrack; an audio reference has only this.
    H3MediaAudio audio;
};

struct H3MediaPresentationEntry {
    H3MediaKind kind = H3MediaKind::Image;
    int ordinal = 0;
    int condition = -1;
};

struct H3MediaPack {
    std::string dir;
    std::string task;
    std::string prompt;
    int target_fps = 24;
    int target_frames = 0;
    int target_width = 0, target_height = 0;
    double target_duration = 0;
    // Sampling contract copied from the request for the native schedule/noise.
    int seed = 42;
    int num_inference_steps = 50;
    double flow_shift = 12.0;
    double audio_flow_shift = 3.0;
    double imgvid_cond_noise_aug = 0.999;
    double audio_cond_noise_aug = 1.0;
    std::vector<H3MediaCondition> conditions;
    std::vector<H3MediaPresentationEntry> presentation;
};

bool load_h3_media_pack(const std::string &dir, H3MediaPack &pack, std::string &err);

}  // namespace h3
