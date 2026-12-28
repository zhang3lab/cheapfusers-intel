# FFmpeg media pack (TODO_20 P1 media front-end)

`rt` does not link FFmpeg.  An external caller runs the Python/FFmpeg media
preprocessor first, then hands the resulting media pack to the native encode
phase:

```sh
python3 rt/tools/h3_preprocess.py --request request.json --out media_pack
rt/build/rt --encode-phase --cards 4 --media-pack media_pack \
    --encode-out out/encode_pack \
    --qwen-pkg out/qwen3vl_w.cinfba \
    --text-encoder /mnt/dache/models/MiniMax-H3/text_encoder \
    --vae /mnt/dache/models/MiniMax-H3/vae \
    --audio-vae /mnt/dache/models/MiniMax-H3/audio_vae
```

The tokenizer directory defaults to the `tokenizer` sibling of
`--text-encoder`; `--tokenizer DIR` overrides it.

## Request subset

`h3_preprocess.py` reads the canonical `minimax_h3.request/v1` fields used by
this slice:

```json
{
  "schema": "minimax_h3.request/v1",
  "task": "ref2va",
  "prompt": "<Video 1>: ...",
  "conditions": [
    {"type": "video", "uri": "assets/video_input.mp4", "role": "reference"}
  ],
  "target": {
    "short_edge": 768,
    "aspect_ratio": "16:9",
    "duration_seconds": 3.75
  }
}
```

- `task`: `ref2va`, `t2va` or `fl2va`.  `i2va` is accepted as a legacy alias
  for `fl2va` (a single first-frame keyframe) and is normalized to `fl2va` in
  the manifest.
- `conditions`: images, videos, audio references and `video_audio`, in request
  order.  `ref2va` conditions use `role: "reference"` and may additionally carry
  one or two image keyframes (`role: "keyframe"`, `frame_index` `0`, `-1` or
  `[0, -1]`) as long as at least one reference is present; `fl2va` carries only
  one or two image keyframes.  Relative URIs resolve against the request file's
  directory.  URLs are rejected (download first).
- A video (including `video_audio`) contributes an `<Audio j>: ` label before
  its `<Video k>: ` label when the source has a soundtrack; `video_audio`
  requires one.  Audio references contribute the audio label only.
- `target.duration_seconds` is required.  It is rounded to 24 fps and snapped
  up to the VAE's `17n+5` frame count (362 frames for 15 s).  A value outside
  the H3 4–15 s range warns but is kept for the 3.75 s LineartAnime regression.
  `target.aspect_ratio` may be explicit (e.g. `16:9`) or `"auto"`: for `fl2va`
  `auto` derives the target canvas from the first keyframe's display aspect
  ratio (short edge 768, area capped at 768×1344, 32-aligned); for `t2va` and
  `ref2va` references never bind geometry, so `auto` is the policy-default
  `16:9`.

## What the script does

All media decode/resize/resample goes through the `ffmpeg`/`ffprobe` binaries;
the script itself uses only the Python standard library (plus optional numpy
only in the test driver).

- **Image reference**: decode, then H3's reference-image rule — short edge 2048,
  both axes 32-aligned, upscaling included, no area cap — with
  `scale=...:flags=lanczos`.  The same image feeds the Qwen processor and the
  video VAE.
- **Keyframe image (`fl2va` and hybrid `ref2va`)**: prepare on the resolved
  target canvas, not the 2048-short-edge reference size.  The first semantic keyframe is the geometry
  anchor and is stretched onto the canvas (identity when already exact); the
  follower of a first+last pair is cover-cropped with the released arithmetic
  (max scale, round, centre `(size - target) // 2`).  The same prepared canvas
  image feeds the Qwen processor and the video VAE.
- **Video reference**: decode at 24 fps, truncate to the target frame count
  (a shorter reference keeps its real frame count; it is not padded), resize to
  H3's canvas of its own aspect ratio (short edge 768, area capped at
  `768*1344`, 32-aligned, `flags=lanczos`).  The 24 fps canvas frames feed the
  video VAE.
  - For Qwen, sample at 2 fps with the diffusers/H3 `round(cursor)` rule, then
    apply the Qwen3VL video processor's `smart_resize` (notably 768×1344 →
    672×1184 for a 15 s reference at 2 fps).  The pack stores these sampled,
    processor-sized frames and their block timestamps.
- **Audio** (a video soundtrack or a standalone audio reference): decode and
  truncate at the source rate to the target duration, upmix mono to stereo by
  repeating the channel, then resample once to 32 kHz.  Output is interleaved
  float32; the native audio encoder receives it channel-major as batch=2.
- **Target**: resolve the target canvas from `short_edge`/`aspect_ratio`
  (same nearest-32 rule as the H3/SGLang shape policy), record the original
  and resolved aspect ratio and the geometry source (`explicit_target`,
  `first_keyframe` or `policy_default`).

Output layout:

```text
media_pack/
  media.json
  assets/image_000.rgb             # uint8 HWC, H3 reference-image size
  assets/video_000_frames.rgb      # uint8 [frames,H,W,3] at 24 fps, H3 canvas
  assets/video_000_qwen.rgb        # uint8 [2 fps frames,Hq,Wq,3], processor size
  assets/audio_000.f32             # interleaved float32 stereo at 32 kHz
```

`media.json` records target geometry, per-condition dimensions/frames/fps,
Qwen grids and block timestamps, sampled frame indices, presentation order
(`kind`, per-modality `ordinal`, condition index), sha256 of every asset and
the FFmpeg version.  `rt` verifies the asset hashes while loading.

## Native consumption

`--media-pack DIR` switches the encode phase from the fixed P0 tensors to the
pack:

1. `src/h3_media_pack.cpp` reads `media.json` and the raw assets;
2. the native tokenizer/presentation builds the Qwen token stream, tags, mm
   types and mRoPE positions;
3. `src/h3_processor.cpp` reprocesses the pack's Qwen frames into BF16
   `pixel_values` and checks the grid against the manifest;
4. the Qwen vision tDP + text A phases run as before;
5. every image/video reference is normalized (ImageNet mean/std) and encoded by
   the native video VAE; every audio-bearing reference (standalone audio or a
   video with a soundtrack) is encoded by the native audio VAE.  The request's
   interleaved presentation order is preserved for both visual and audio rows;
6. the encode phase writes the clean input pack (`pack.json`, text tags,
   prompt embeddings, reference latents/audio rows) and, when there is exactly
   one reference of a modality, the legacy `image_latent.npy` /
   `video_latent.npy` / `audio_mean.npy` / `audio_rows.npy` outputs.
   `phase.json` records the media pack and target.

The DiT phase consumes the pack directly.  The packed layout (including
multiple visual blocks and interleaved reference audio rows), the per-row
condition timesteps, the two schedules and the initial condition/target noise
are all native; see [INPUT_PACK.md](INPUT_PACK.md).

## Validation performed (2026-12-27)

- **Ref2VA LineartAnime**: 90 frames, target 768×1344, Qwen grid `[4,48,84]`,
  block timestamps `[0.25, 1.25, 2.25, 3.25]`, sampled indices
  `[0,12,24,36,48,60,72,84]`.  The 24 fps raw frames are **bit-identical** to
  `.tmp/ref2va/ref_frames.rgb` (sha256 `47b9feb8…`).  The encode phase from the
  pack produced `prompt_embeds.npy` **bit-identical** to the fixed P0 output
  (`out/phase_encode_v4_p4/prompt_embeds.npy`), 4113 tokens / 4032 vision,
  66.27 s, device peak 4.92 GiB, host VmHWM 36.45 GiB.
- **Video VAE from the same pack**: 90×768×1344 → `[24,27,48,84]` in 56.30 s;
  latent vs `out/case-Ref2VA-lineart/reference_latents.npy` relative
  `5.22e-3`, the same tolerance P0-3 recorded.
- **Audio-bearing example_1**: the preprocessor truncates to 120000 samples
  (3.75 s) and they are bit-identical to the first 120000 samples of
  `rt/test/ref/audio_encoder/example1_audio.npy`; the native audio VAE gives
  mean/rows relative `2.00e-6` / `2.42e-6` against a diffusers CPU reference for
  those 120000 samples.
- **T2VA media pack**: 26-token prompt, no vision, 44.93 s; the image-reference
  pack (I2VA keyframe, short edge 2048 → 3648×2048, Qwen grid `[1,128,228]`,
  7296 vision tokens) also completed the Qwen phase in 78.51 s.  The image VAE
  encoder from that pack produced `[24,1,128,228]` in 7.88 s.
- **15 s reference path** (synthetic 360-frame loop, target 362 frames): the
  pack has 30 sampled frames at the processor's 672×1184 resize, grid
  `[15,42,74]`; the Qwen phase completed with 11655 vision tokens in 80.08 s,
  device peak 8.24 GiB, host VmHWM 37.95 GiB.
- **Media-pack T2VA 5 s/124 full real**: encode phase wrote 26 text tokens
  (seed 1101, 49 steps); the canonical 49-step rollout completed (prelude
  19.4 s, steps ~20.0 s, video decode 22.2 s, audio decode 2.5 s, total
  1024.1 s) with `anchors moved by 0`.  Under the canonical task policy (SGLang for t2va/fl2va)
  the pack's target video and target audio noise both match the SGLang 5 s
  fixture; native prompt embeddings still differ slightly from the XPU fixture.
- **Media-pack I2VA 8 s full real**: 1935 text / 1008 keyframe vision tokens;
  the canonical 49-step rollout completed (prelude 7.7 s, steps ~37.6 s, video
  decode 30.3 s, audio decode 2.4 s, total 1905.4 s) with `anchors moved by 0`.  The
  pack's layout matches the fixed I2VA fixture, but media-pack `fl2va` now uses
  the canonical SGLang independent-generator policy, so its target and condition
  noise no longer match the diffusers `case-I2VA` fixture; the condition latent
  also differs because the keyframe canvas uses FFmpeg LANCZOS.
- **Media-pack FL2VA first+last 5 s/124 full real**: two target-canvas
  keyframes (first = official I2VA image, last = final frame of the official
  `i2va.mp4`), 2045 text / 2016 vision tokens, 41,771 rows.  Encode 63.34 s
  (Qwen 56.51 s); canonical 49-step rollout + decode completed (prelude 7.8 s,
  steps ~22.6 s, video decode 22.1 s, audio decode 2.3 s, total 1161.8 s) with
  `anchors moved by 0`.  The pack layout matches diffusers' fl2va builder; since
  the canonical media-pack policy is SGLang for `fl2va`, its initial-noise
  hashes match the task-aware SGLang native/Python reference (and differ from
  the diffusers shared-generator `case-I2VA` noise).
- **15 s T2VA target full real**: 362 frames/1344×768 (15.0833 s), 537 text
  tokens, 107,856 target-video rows, 1,206 target-audio rows, 109,599 total
  rows (padded to 109,696), target latent T=107 / audio T=603.  The 49-step
  rollout + video/audio decode completed in 4592.2 s (prelude 7.3 s, steps
  92.4 s, video decode 51.6 s, audio decode 3.3 s) with `anchors moved by 0`
  every step and cache budget 0; decode shapes are `(362,768,1344,3)` and
  `(2,1,482400)`.  This is the deterministic rerun after the idrope/ref_idx
  staging-lifetime fix; the earlier 4595.6 s output is retained only as a
  historical pre-fix comparison.  This closes the target-duration validation beyond the earlier
  1-step capacity probe.
- **Single-reference Ref2VA full20**: a media-pack-derived single-video pack
  (58,845 rows, LineartAnime LoRA) completed 20 steps + decode in 857.8 s; its
  prompt embeddings match the fixed P0 output and its native VAE reference
  latent differs from the legacy latent by relL2 5.22e-3, so it differs from
  the old `out/ref2va_lineart` baseline.  A control pack with the exact legacy
  prompt/reference inputs reproduces all 20 step arrays and `decode_19`
  bit-identically (848.6 s).
- **Hybrid ref2va pack**: a keyframe plus an image reference (keyframe on the
  1344×768 target canvas, reference at the 2048-short-edge rule) encoded in
  87.10 s (Qwen 75.54 s, keyframe VAE 3.47 s, reference image VAE 5.87 s) and
  wrote 1 keyframe + 1 reference.  The 49,242-row pack's layout matches SGLang's
  `minimax_h3_packed_sequence_ref2va_blocks` (keyframes after text, then
  references, target origin after the reference clock), and its initial-noise
  hashes match `h3_input_pack_noise_ref.py` with keyframes drawn before
  references.
- **fl2va keyframe (official I2VA request)**: 1920×1080 keyframe, 8 s,
  `target.aspect_ratio="auto"`; the preprocessor resolved the 1344×768 target
  canvas from the keyframe ratio, 192 frames, keyframe grid `[1,48,84]`.  The
  encode phase then ran the native Qwen and VAE phases (vision 1008 / text 1935
  tokens, 50 layers, 51.61 s; image VAE 3.38 s; whole phase 56.38 s) and wrote a
  pack with one keyframe, 0 references, 61,039 rows.  The pack's tags and fp64
  positions match diffusers' `MiniMaxH3PrepareLayoutStep.build_packed_sequence`
  and the released `fixtures/h3/case-I2VA` fixture exactly.  The keyframe canvas
  image resize is FFmpeg LANCZOS while HF/diffusers uses PIL LANCZOS, so prompt
  embeddings are not claimed bit-identical (same fidelity caveat as references).
- **Multi-reference pack** (image keyframe + standalone audio + audio-bearing
  video + silent video): Qwen phase 15,461 text / 15,360 vision tokens in 98.26 s,
  device peak 11.89 GiB; image VAE `[24,1,128,228]` 8.30 s; the two video
  references `[24,27,48,84]` 56.49 / 54.10 s; the two audio references
  `[2,32,150]` 2.92 / 1.87 s; total encode 231.40 s.  The clean input pack has
  4 references and 105,305 packed rows (61,728 condition video, 600 condition
  audio, 27,216 target video, 300 target audio) and its tags/positions/modality
  indices match diffusers `build_ref2va_packed_sequence` for those actual
  geometries.  A 2-step DiT + decode run from this pack passed with reference
  audio pinned (step 1 had 4 distinct condition/target timesteps; anchors moved
  by 0; video/audio decode wrote outputs).  After a card0 fault was fixed by
  reboot, the full 20-step run completed in 1783.5 s (prelude 30.7 s, 20 steps
  of 86.4–86.7 s, video decode 18.1 s, audio decode 2.8 s); 20/20 steps reported
  `anchors moved by 0`, with output in `out/multi_ref_full20/`.
- `rt/test/media_pack_compare.py` checks the manifest/grid/timestamps/frames and
  the audio and image cases, including the multi-reference presentation order;
  `build/h3_frontend_test` still passes.

## Limits / open fidelity points

- `fl2va` keyframes (and the `i2va` alias), hybrid `ref2va` keyframes (with at
  least one reference condition) and `target.aspect_ratio="auto"` are
  implemented.  Use `task: "fl2va"` for keyframe-only generation.
- The encode phase accepts arbitrary visual/audio reference lists.  The
  packed layout, per-row condition timesteps and update/pin behavior are native
  (`--media-pack` -> input pack -> DiT).  The VAE decoder now builds the
  reference `_split_tiles(axis, 256, 64)` plan from the target latent geometry
  (see below).
- Fidelity of the Python preprocessor against the HF/diffusers media path:
  - our image-reference resize uses FFmpeg LANCZOS; the H3 reference uses PIL
    LANCZOS,
  - the Qwen processor's second resize (15 s videos) uses FFmpeg bicubic; the
    reference uses torchvision bicubic,
  - audio resampling uses FFmpeg while the reference uses torchaudio.
  The 32 kHz source and the 3.75 s video have bit-identical/validated results;
  other rates and the rare second resize have not been golden-tested.
- Multi-reference presentation/order is implemented for the media pack and the
  packed layout.
- The VAE decoder supports any target latent geometry whose two pixel axes are
  at least the 256 px tile (latent ≥16 per axis); a shorter axis is rejected
  explicitly because the reference would decode it as one smaller tile.  The
  media-pack test checks the `fl2va`/`i2va` auto canvas and the `t2va` auto
  policy default.
