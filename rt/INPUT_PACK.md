# Native input pack (`minimax_h3.input_pack/v1`)

The encode phase turns a media pack into a small, self-contained conditioning
pack for the DiT phase:

```sh
# 1. FFmpeg media front-end (external to rt)
python3 rt/tools/h3_preprocess.py --request request.json --out media_pack
# 2. Native tokenizer + Qwen3-VL + VAE encoders, then pack the result
rt/build/rt --encode-phase --cards 4 --media-pack media_pack \
    --encode-out input_pack --qwen-pkg out/qwen3vl_w.cinfba \
    --text-encoder /mnt/dache/models/MiniMax-H3/text_encoder
# 3. DiT phase (optionally in the same invocation with --real)
rt/build/rt --real --case input_pack ...
```

`--encode-phase --real ...` hands the freshly written pack to the DiT phase in
the same process.  A separate `--real --case DIR` invocation auto-detects
`DIR/pack.json` and turns on rollout; when `--nsteps` is not supplied it uses
the pack's generated schedule length.

## Files

```text
input_pack/
  pack.json
  prompt_embeds.npy        f32 [text_tokens, 5120]
  text_token_tags.npy      i32 [text_tokens]  (0 video / 1 text / 2 audio)
  refs/keyframe_<i>.npy    f32 [24, 1, H, W] per fl2va keyframe (target canvas)
  refs/ref_<i>.npy         f32 [24, T, H, W] per image/video reference
  refs/audio_<i>.npy       f32 [2*T, 32] per audio-bearing reference
  phase.json               encoder timings + legacy outputs, when present
```

`pack.json` records `task`, the text stream, target geometry
(`frames/fps/height/width/latent_t/latent_h/latent_w/audio_latent_t`), sampling
(`seed`, `num_inference_steps`, `flow_shift`, `audio_flow_shift`,
`imgvid_cond_noise_aug_for_inference`, `audio_cond_noise_aug_for_inference`) and
the references in request order.  A video reference may carry `audio_t` and an
`audio_file`; a standalone audio reference has only those audio fields.  The
optional top-level `keyframes` array carries `fl2va` image keyframes (latent
geometry, `latent_file` and the semantic `frame_index` 0 or -1) in packed
order; older packs omit it.  `ref2va` references remain in `references`.
Keyframes are encoded on the target canvas, so their latent geometry is the
target's one-frame geometry; the preprocessor resolves `target.aspect_ratio`
(including `"auto"`) before the encode phase.

The encoder also keeps the old single-reference files
(`image_latent.npy`, `video_latent.npy`, `audio_mean.npy`, `audio_rows.npy`)
when there is exactly one reference of that modality.  Multi-reference packs
are unambiguous only through `pack.json`.

## Packed layout

For `ref2va`, the packed row order is

```text
[text | optional keyframes | references in request order | target audio | target video]
```

Optional first/last keyframes are packed immediately after text, before the
reference blocks, and are conditioning visual rows on the target canvas; at
least one `role: "reference"` condition must accompany them.  Each reference
contributes its own block: an image its visual rows, a video its audio rows
(when present) immediately followed by its visual rows, and a standalone audio
reference its audio rows.  The target audio and target video
are shared by all references.  Rows are tagged `0` (video), `1` (text), or `2`
(audio).

For `fl2va` (including the single-keyframe `i2va` case), the packed row order is

```text
[text | keyframe conditions | target audio | target video]
```

Each keyframe contributes one target-frame block of visual rows (the same
`(latent_h/2)*(latent_w/2)` row count as a generated target frame); first/last
anchors are ordered `0`, `-1`, or `[0, -1]`.  Keyframe rows are conditioning
rows (`n_cond_video`), so the runtime decodes the generated video from the
target rows after them.

The transformer sees two modality orders: reference visual rows in request
order followed by target video, and reference audio rows in request order
followed by target audio.  `src/h3_layout.cpp` emits explicit
`video_runs`/`audio_runs` maps; the runtime no longer assumes the old
`text | one keyframe | one audio | target video` shape.

### mRoPE positions

Let `rotary_time` start at the text length and use fp64 throughout.

- text row `i`: `(i, 0, 0)`;
- image reference: `(rotary_time, h, w)` on the image latent's spatial grid,
  then `rotary_time += 1`;
- keyframe: `(t_anchor, h, w)` on the target frame grid.  The first anchor uses
  the target origin (`rotary_time` after any reference blocks; `text_len` for
  `fl2va`, and after the reference clock for hybrid `ref2va`); the last anchor
  uses the target origin plus NumPy's pairwise sum of the target temporal spans
  minus one `5/3` frame rescale.  Keyframes do not advance the shared
  audio/video clock;
- audio reference: `t = rotary_time + arange(T)`, `h = 0`, `w` pinned to the
  first/last width-grid value for its block, then `rotary_time += T`;
- video reference: optional audio rows at `rotary_time`, then visual rows on
  the video's temporal grid starting at `rotary_time`; advance
  `max(audio_t, video_span)`;
- target audio: `t = rotary_time + arange(T_audio)`, `w` from the target width
  grid; it does **not** advance `rotary_time`;
- target video: temporal grid starting at the same `rotary_time`.

The spatial axis is the diffusers NumPy sequence
`np.linspace(left, left + ratio, dim / patch, endpoint=False) * 32` with
`left = (1 - ratio)/2`, `ratio = dim / sqrt(latent_h * latent_w)`.  The exact
operation order is `step = (stop - start) / num`, then `start + i * step`, then
`* 32`; changing the multiply/divide order changes the last bit of the tables.
The temporal frame rescale is `(5/3) * (1, 4, 4, 4, 4)[k % 5]`; the temporal
grid is `origin + cumsum(spans)`, accumulated in fp64.

## Condition timesteps

The per-row timestep is:

| rows | timestep |
| --- | --- |
| text, target video | `t_video` |
| target audio | `t_audio` |
| reference visual (including keyframe) | `max(t_video, imgvid_cond_noise_aug)` |
| reference audio | `max(t_audio, audio_cond_noise_aug)` |

Reference visual latents (and keyframes) are noised at load time with
`t * clean + (1 - t) * noise`, where `t` and `1 - t` are both float32 (the H3
pipeline passes the level as a float32 tensor).  Reference audio rows are clean
and are never mixed.  The update pins reference visual and audio rows exactly
in `real_schedule_step`.  Since reference audio adds a fourth distinct
timestep (`t_video`, `t_audio`, visual condition, audio condition), the AdaLN
table capacity was raised to 12 slots per pass (4 timesteps × 3 modality tags).

### AdaLN package slots

The DiT phase can compute the AdaLN tables from the checkpoint or load a
precomputed `--adaln-pkg`.  The package's slot list must cover every distinct
timestep the request's steps use.  The shipped Ref2VA package
(`out/pkg_ref2va_a20.cinfba`) has **39** slots (no reference audio); a pack with
reference audio adds the 1.0 audio-condition timestep and needs **40** slots.
Dump a matching package from the input pack with the same layer count and
schedule length, for example:

```sh
RT_ADALN_DUMP_ONLY=1 RT_PKG_DIGEST=1 rt/build/rt --real --cards 4 \
    --model /mnt/dache/models/MiniMax-H3/transformer_ref --model-variant ref2va \
    --case input_pack --resident 50 --blocks 50 --nsteps 20 --step 0 \
    --dump-adaln-pkg input_pack/pkg_adaln.cinfba
```

The runtime checks each required timestep and reports a missing slot explicitly
instead of using wrong tables.  Without `--adaln-pkg` the tables are computed
from the checkpoint (slower prelude, no schedule slot limit).

## Schedule and RNG

`h3::generate_schedule(num_inference_steps, shift, sigmas, timesteps)` is the
native `MiniMaxH3Scheduler.set_timesteps`:

1. float32 `linspace(1, 0, N+1)` using PyTorch's half-split FMA form;
2. `shift * base / (1 + (shift - 1) * base)` in float32;
3. `unique_consecutive`, then append `0` if needed;
4. `timesteps = 1 - sigmas[:-1]`.

The video shift and audio shift are separate.  The canonical noise policy is
task-dependent and uses the PyTorch CPU MT19937 stream plus its AVX2 Box-Muller
path (`src/torch_rng.*`):

- `t2va` and `fl2va` (including the `i2va` alias) follow the SGLang request
  generator contract:
  1. every visual condition uses its own fresh CPU generator seeded with the
     request seed, draws a dependent-noise window of
     `target_latent_t + n_visual_conditions` latent frames, and keeps the
     first `latent_t` frames of each channel (no draw when
     `imgvid_cond_noise_aug == 1.0`);
  2. target video noise `[1, 24, target_latent_t, target_latent_h,
     target_latent_w]` uses a fresh generator seeded with the request seed;
  3. target audio noise `[2 * target_audio_t, 32]` uses an **independent**
     fresh generator seeded with the request seed.
  Condition draws do not advance the target video/audio streams.
- `ref2va` keeps the diffusers release order: one generator draws one
  condition-noise draw per visual keyframe in packed order, then per visual
  reference in request order, then target video noise, then target audio noise.

Reference audio draws no noise.  The media-pack T2VA 5 s pack now matches the
SGLang fixture's target video **and** target audio noise hashes; media-pack
`fl2va`/I2VA packs follow SGLang and therefore no longer match the diffusers
`case-I2VA` fixture's shared-generator target noise.  The legacy `--case`
fixture path still consumes its recorded `x_in_0`/`a_x_in_0` and is unaffected.

The runtime flag `--noise-policy <value>` overrides the task default:

- `auto` (default): the task rule above (`t2va`/`fl2va`/`i2va` -> SGLang,
  `ref2va` -> diffusers);
- `diffusers`: force the diffusers shared condition -> target video -> target
  audio order;
- `sglang`: force the SGLang canonical independent-generator policy.
  `diffusers-style`/`diffusers_style` and `sglang-canonical`/`sglang_canonical`
  are accepted aliases.
- The flag applies to input-pack noise construction only; a legacy fixture
  ladder already supplies `x_in_0`/`a_x_in_0`, so the runtime logs that it is
  ignored there.  `h3_input_pack_test --noise-policy` and
  `h3_input_pack_noise_ref.py --noise-policy` accept the same values.

## Target geometry

The preprocessor resolves the target at 24 fps with the H3 frame snap
`17n + 5`, 32-aligned canvas axes, and writes `frames/fps/height/width`.
`target.aspect_ratio="auto"` is resolved there: the first `fl2va` keyframe's
display aspect ratio for keyframe requests, and the policy-default `16:9` for
`t2va`/`ref2va` (references never bind geometry).
The encode phase derives `latent_t = ((frames - 5) / 17) * 5 + 2`,
`latent_h = height / 16`, `latent_w = width / 16`, and
`audio_latent_t = round(duration_seconds * 40)` and validates them on load.
The DiT decode starts at the target modality rows (`n_cond` visual rows and
`n_audio_cond` audio rows) instead of dividing by a hardcoded frame size.

## Validation

- `build/h3_layout_test` checks the native layout against the released Ref2VA
  fixture (`token_tags`, fp64 `position_ids`, schedule, condition/target noise),
  against a second 51-sigma/50-evaluation schedule (video shift 12, audio shift
  3), against two synthetic multi-reference cases generated with
  `MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence`
  (image + audio + video-with-audio + silent video, in different orders), and
  against two `fl2va` first/last-keyframe cases generated with
  `MiniMaxH3PrepareLayoutStep.build_packed_sequence` (including a 57-latent-
  frame target that exercises the pairwise last-anchor sum).
- `build/h3_input_pack_test` loads the pack written by the full Ref2VA encode
  run, rebuilds layout/schedule/target noise, and compares them bit-exactly to
  `out/case-Ref2VA-lineart`.
- The full Ref2VA media pack encode produced a pack whose target video/audio
  noise and layout match that fixture; a one-block DiT step from the pack
  completed with `anchors moved by 0`.
- The multi-reference pack (image + standalone audio + audio-bearing video +
  silent video) has 15,461 text tokens, 4 references and 105,305 rows.  Its
  actual tags/positions/modality indices match diffusers
  `build_ref2va_packed_sequence`; `rt/tools/h3_input_pack_layout_ref.py` can
  generate that reference for any pack.
- For the same pack, `build/h3_input_pack_test --hash-targets` and
  `rt/tools/h3_input_pack_noise_ref.py` produce identical SHA-256 hashes for all
  video rows, all audio rows, target video rows and target audio rows.  This
  covers the multi-reference RNG order, the float32 condition-noise mix, the
  patchify order and the no-noise reference-audio rows.  The same tools with
  `--noise-policy diffusers|sglang` reproduce both policies: on the T2VA pack
  `diffusers` gives target audio hash `c73fc535...` while `sglang` gives the
  SGLang fixture hash `39e46819...`; on the I2VA pack `diffusers` gives the
  diffusers fixture hashes (`f726da82...`, `62857106...`) and `sglang` gives
  the canonical hashes (`412156ed...`, `4b65cbcb...`).
- The multi-reference pack's AdaLN package has **40** slots (the extra slot is
  the reference-audio condition timestep 1.0); the original 39-slot Ref2VA
  package is only valid for packs without reference audio.  Loading the 39-slot
  package with reference audio fails with an explicit
  `schedule mismatch: timestep 1 not in ...` before any denoise step.
- A 2-step DiT + decode run on the multi-reference pack completed.  Step 0 had
  3 distinct timesteps and step 1 had 4 (target video, target audio, visual
  condition, audio condition); both steps reported `anchors moved by 0`.
  Video decode used the target rows after 61,728 conditioning modality rows and
  took 27.7 s; audio decode used the target rows after 600 conditioning audio
  rows and took 4.8 s.  This exercises the 12-slot AdaLN table, the 40-slot
  package, reference-audio pinning and the multi-reference decode offsets.
- `rt/test/media_pack_compare.py` covers the multi-reference preprocessor
  presentation order (image, standalone audio, audio-bearing video, silent
  video), the fl2va/i2va `target.aspect_ratio="auto"` canvas from the first
  keyframe, and the t2va auto policy default.
- Hybrid `ref2va` layout is covered by two SGLang
  `minimax_h3_packed_sequence_ref2va_blocks` goldens in `h3_layout_test`
  (keyframe + image reference, and keyframe + video/audio reference), including
  a target whose keyframe-time origin advances past the reference clock.  A
  keyframe + image-reference media pack encoded with the native phase
  (49,242 rows) matches the SGLang layout and the native/Python noise hashes.
- Canonical media-pack full real runs completed on 2026-12-28: T2VA 5 s/124
  (49 steps, 26 text tokens, seed 1101, 1024.1 s), I2VA 8 s (49 steps, 1935 text
  tokens, seed 0, 1905.4 s) and FL2VA first+last 5 s/124 (49 steps, seed 0,
  1161.8 s) all finished with `anchors moved by 0` and decoded video/audio.
  T2VA target video and audio noise both match the SGLang 5 s fixture; T2VA
  10 s (405 audio latents) and a 603-latent audio test verified the dynamic
  audio decoder buffers.  A full 15 s/362-frame T2VA target (S_real=109,599→
  109,696, target video 107,856 rows, target audio 1,206 rows) completed a
  49-step rollout + video/audio decode in 4592.2 s with 49/49 anchors pinned
  (deterministic after the staging-lifetime fix).  A single-reference Ref2VA input pack with the exact
  legacy prompt/reference inputs reproduced all 20 steps and decode
  bit-identically (848.6 s).
- The official I2VA keyframe request (1920×1080, 8 s) through the media pack and
  native encode phase produced a 61,039-row `fl2va` pack (1 keyframe, 0
  references, 1344×768 target, 57 latent target frames).  Its text tags and
  fp64 positions match both the diffusers fl2va layout step and
  `fixtures/h3/case-I2VA`; `build/h3_input_pack_test --pack ... --no-fixture
  --layout-ref ...` passes (cond video 1008 rows, target video 57,456, target
  audio 640), and its all/target video and audio noise hashes match
  `h3_input_pack_noise_ref.py`.  The keyframe image resize uses FFmpeg LANCZOS
  rather than PIL, so prompt embeddings are not claimed bit-identical.

## Open

- The VAE decoder builds the reference `_split_tiles(axis, 256, 64)` plan from
  the target latent geometry.  Each axis must be at least the 256 px tile
  (latent ≥16); a shorter axis is rejected explicitly because the reference
  would decode it as one smaller tile.  Target frame counts and modality
  offsets are pack-driven.
- Full 20-step multi-reference E2E was initially paused after step 3 because of
  what looked like a GEMM/FFN performance regression.  The real cause was a
  faulty card0: after rebooting card0, the same 105k pack's step 0 dropped from
  217.6 s to 86.7 s (FFN 1624.8 → 172.5 ms/layer, attention 1327.3 → 1176.7
  ms/layer).  The old repro package in `out/gemm_repro_ffn_105k/` is retained
  only as a record of the bad-card measurements.  After the reboot, the full
  20-step multi-reference run completed: 1783.5 s total (prelude 30.7 s, 20 steps
  of 86.4–86.7 s, video decode 18.1 s, audio decode 2.8 s), 20/20 steps with
  `anchors moved by 0`; output is in `out/multi_ref_full20/`.
- A precomputed `--adaln-pkg` must contain every condition timestep.  The
  existing `out/pkg_ref2va_a20.cinfba` has 39 slots and was built for a case
  without reference audio, so a pack with reference audio needs a package
  dumped from that pack (or no `--adaln-pkg`).  The runtime reports the missing
  slot explicitly instead of using wrong tables.
- `fl2va` keyframes (and the `i2va` alias), hybrid `ref2va` keyframes and
  `target.aspect_ratio="auto"` are in this pack format.  A `ref2va` request with
  keyframes but no reference is rejected; use `fl2va` for keyframe-only
  generation.
