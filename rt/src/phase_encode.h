// phase_encode.h -- TODO_20 P0-4 native input-encode phase.
//
// Runs the native Qwen3-VL vision tDP + text A towers and the native video/
// image/audio VAE encoders inside the `rt` executable, releases their weights,
// and writes the resulting conditioning tensors for the (optional) DiT phase.
// Inputs are fixed preprocessing tensors for P0; media/tokenizer front-ends are
// P1.  `Config::encode_phase` selects this phase from main().
#pragma once

struct Config;

// Returns 0 on success, non-zero on an unsupported input / phase failure.
int run_encode_phase(Config &cfg);
