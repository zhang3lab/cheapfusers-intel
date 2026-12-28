// vae_decode.h -- the M4 full-video decode: spatial tile plan, temporal blend on
// the card, spatial blend on the host, uint8 frames out.
//
// The spatial tile plan is the reference's own `_split_tiles(length, 256, 64)`
// for the target latent's pixel size: the smallest number of 256 px tiles that
// cover each axis, with the slack distributed in latent steps.  Tiles are dealt
// to the cards dynamically; a completed tile is D2H'd as f32 pixel frames and
// stitched on the host exactly like `_stitch_tiles` (blend the top overlap with
// the raw tile above, then the left overlap with the raw tile to the left, then
// trim the bottom/right overlaps).
#pragma once

#include <cstdint>
#include <string>

#include "audio_weights.h"
#include "l0.h"
#include "vae_run.h"

namespace vae {

struct DecodeStats {
    double unpat_s = 0, build_s = 0, init_s = 0, decode_s = 0, stitch_s = 0, write_s = 0;
    int tiles = 0;
};

// `rows96` = the packed latent file, [skip_first + lat_frames][(H/2)(W/2) patches][96]
// for the target latent geometry (`latent_h` x `latent_w`).  A legacy
// I2VA/fl2va fixture stores the conditioning keyframe first (skip_first=1); the
// input-pack path has no leading keyframe row and passes skip_first=0.
// `lat_frames` must be 5n+2.  Writes `out_u8` (uint8 [nFrames][H][W][3]) and,
// when `out_sample_f32` is non-empty, 4 sample frames in [0,1] f32.  Each target
// axis must be at least the 256 px decoder tile (latent >= 16).
// `vae_image`: optional precomputed VAE weight image (see vae_weights.h).
bool decode_video(Ze &ze, const std::string &vae_dir, const float *rows96, int ncards,
                  const std::string &out_u8, const std::string &out_sample_f32, DecodeStats &st,
                  std::string &err, int lat_frames = 57, int skip_first = 1,
                  const std::string &vae_image = "", int latent_h = kLatH,
                  int latent_w = kLatW);

// The audio VAE (BigVGAN, all f32) on card 0: `audio_rows` is the packed
// [2*latents][32] row layout (stereo channel-major).  Writes `out_audio` as a
// [2][1][latents*800] f32 npy and reports the seconds taken.
bool decode_audio(Ze &ze, const std::string &audio_dir, const float *audio_rows,
                  const std::string &out_audio, double *secs, std::string &err,
                  int lat_frames = audio::kLatFrames);

}  // namespace vae
