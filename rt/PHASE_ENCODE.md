# Native encode phase (TODO_20 P0-4)

`rt` now runs the native Qwen3-VL vision tower (tDP), the Qwen3-VL language
tower (text A), and the native video/image/audio VAE encoders in one
executable phase flow.  Diagram:

```
open Qwen package + BF16 checkpoint
  -> vision_run (tDP, P cards)
  -> build_text_embeds (vision feature gather) + text_run (text A, A2A)
  -> write prompt_embeds.npy; close package/checkpoint; fadvise DONTNEED
  -> video/image VAE encoder (video phase)
  -> audio VAE encoder (audio phase)
  -> Ze::shutdown(); release every phase-local weight object
  -> optional existing DiT/Ulysses phase (--real)
```

The P0 fixed-tensor path remains the regression entry.  The P1 media path
consumes a media pack, runs the native tokenizer/BPE, H3 presentation and
Qwen3VL processor, encodes every visual/audio reference, and writes a
self-contained input pack for the DiT phase.  The DiT phase can consume that
pack in the same process (`--encode-phase --real`) or in a separate invocation.

## Running

```sh
cd rt
./run_encode_phase.sh                 # all fixed P0 encoders, 4 cards
./run_encode_phase.sh --cards 1 --encode-skip-video --encode-skip-audio
```

Or directly:

```sh
./build/rt --encode-phase --cards 4 --encode-out ../out/phase_encode \
    --qwen-ref ../rt/test/ref/qwen3vl_ref2va \
    --qwen-pkg ../out/qwen3vl_w.cinfba
```

`--encode-phase --real ...` runs the encode phase and then hands off to the
existing DiT/Ulysses phase in the same process.  The DiT phase still reads its
existing case pack; feeding the new encode outputs into that pack is P1.

Options: `--qwen-ref`, `--qwen-pkg`, `--text-encoder`, `--qwen-layers`,
`--qwen-gqa-bins`, `--encode-out`, `--encode-video-pixels`,
`--encode-image-pixels`, `--encode-audio-wave`, and the three
`--encode-skip-{qwen,video,audio}` debug switches.  Existing `--cards`, `--vae`,
`--audio-vae`, `--bins` and `--attn-bins` are reused.  Set
`RT_KEEP_PHASE_CACHE=1` to keep the Qwen package/checkpoint page cache after the
Qwen phase (the default drops it to make room for the DiT phase).

## Outputs

| file | shape | source |
| --- | --- | --- |
| `prompt_embeds.npy` | `[S,5120]` f32 | Qwen3-VL text A hidden state (before final norm) at `--qwen-layers` |
| `image_latent.npy` | `[24,1,H/16,W/16]` f32 | video VAE encoder, one keyframe |
| `video_latent.npy` | `[24,5n+2,H/16,W/16]` f32 | video VAE encoder, 17-frame chunks + token drop |
| `audio_mean.npy` | `[B,32,T]` f32 | DAC-lineage audio encoder posterior mean |
| `audio_rows.npy` | `[B*T,32]` f32 | normalized audio rows |
| `pack.json` | | `minimax_h3.input_pack/v1` manifest (P1 media path) |
| `text_token_tags.npy` | `[S]` i32 | H3 modality tags for the text stream |
| `refs/ref_<i>.npy` | `[24,T,H,W]` f32 | clean latent per image/video reference |
| `refs/audio_<i>.npy` | `[2*T,32]` f32 | clean normalized rows per audio-bearing reference |
| `phase.json` | | inputs, shapes, per-phase seconds, device/pinned/host peaks |

The single-reference `image_latent.npy`, `video_latent.npy`,
`audio_mean.npy` and `audio_rows.npy` files are written only when there is
exactly one reference of that modality.  Multi-reference packs are described
by `pack.json`.

## Validation performed

All runs below are on the 4×A750 node, with the fixed tensors in
`test/ref/qwen3vl_ref2va` and `test/ref/{vae_encoder,audio_encoder}`.

### Phase integration and P=1 vs P=4

- Qwen Ref2VA presentation (`4113` tokens, `4032` vision tokens, 50 layers):
  P=4 phase took 52.3–76.7 s depending on page-cache warmth; P=1 took 78.4 s.
  Device peak was 4.92 GiB at P=4 and 1.95 GiB at P=1; pinned peak 0.30 GiB;
  host VmHWM 36.0–36.2 GiB.
- `prompt_embeds.npy` from P=4 and P=1 are **bitwise identical**
  (`test/phase_encode_compare.py`).  The fixed-input text hidden against the
  stored BF16 reference has the known `cos 0.8869691 / rel 0.4763` result; this
  is the same value the existing `qwen3vl_encoder_test` reports, not a new
  phase-integration error.
- After the Qwen phase the process dropped to RSS 0.24 GiB and explicitly
  `posix_fadvise(DONTNEED)`'d the 15 Qwen package/checkpoint files.  The VAE
  phases then ran in the same process.
- Full P=4 phase: image `1x768x1344 -> [24,1,48,84]` 3.09 s, video
  `90x64x64 -> [24,27,4,4]` 4.59 s, audio `2x120832` 2.87 s; total 79.1 s,
  peak device 4.92 GiB, host VmHWM 36.02 GiB.
- Phase outputs match the native references: image latent rel `1.85e-5`, video
  latent rel `4.52e-4`, audio mean rel `2.00e-6`, audio rows rel `2.42e-6`.
- `Ze` is created once in `run_encode_phase` and shut down before an optional
  DiT phase; every weight object is phase-local.

### v4 compressed token embedding

The package is now format v4 (36.64 GiB) and includes the cinfba token-embedding
stream (1.19 GB, H=56, 24.2 MB escape sidecar).  `build_text_embeds` decodes
token rows directly from the package; the checkpoint's 1.449 GiB BF16 embedding
is no longer read.  The 4113-token Ref2VA Qwen phase produced a `prompt_embeds`
**bitwise identical** to the v3/BF16 path (`out/phase_encode_v4_p4` vs
`out/phase_encode_p4`), and its host VmHWM dropped from 36.09 to 35.73 GiB
(device peak unchanged at 4.92 GiB).  `qwen3vl_text_test` also reports layer-0
embedding bit-exact (cos 1, rel 0); 417 of its 419 unique text token ids contain
at least one escaped embedding record, so the sidecar path is exercised.

### W2 24 t-plane validation

W2 fixed fixture (`.tmp/qwen3vl_w2_phase`, `.tmp/qwen3vl_w2_vision`,
`.tmp/qwen3vl_w2_ref`): 9 image references + one 15 s video, 24 temporal planes,
96,768 vision patches, 24,192 vision tokens, 24,438 presentation tokens.  The
HF reference is the concatenation of 9 image-reference streams and the 15 s
video-reference streams in that order.

- Vision P=4 vs the concatenated HF reference passed:
  stream rel `0.0536 / 0.0144 / 0.0281 / 0.0409`; peak device 4.53 GiB,
  host RSS 5.30 GB, 20.53 s.
- Vision P=1 / P=2 / P=4 outputs (pooler + 3 deepstack) are **bitwise
  identical**.  Peak device: P=1 1.13 GiB, P=2 2.27 GiB, P=4 4.53 GiB;
  wall times 29.41 / 17.43 / 20.53 s (P=1/P=2 run with compare disabled).
- Full W2 Qwen phase on P=4: 24,192 vision tokens + 24,438 text tokens, 50
  layers, **115.62 s**, device peak **13.66 GiB**, pinned peak 1.69 GiB,
  host VmHWM **37.96 GiB**.  It did not OOM.  Log:
  `.tmp/phase_encode_w2_p4.log`, output `out/phase_encode_w2_p4/phase.json`.
- P=5–8 are not run on this 4-card host; the code paths remain unverified.

### Encode -> DiT handoff

`--encode-phase --real --blocks 1 --nsteps 1` on the Ref2VA case completed in
one process: encode phase 87.6 s, phase switch logged, DiT prelude 105.9 s,
1 block / 1 step 2.7 s, total process time 197.2 s.  Process peaks:
device 28.11 GiB, pinned host 5.62 GiB, VmHWM 36.22 GiB.  The DiT phase loaded
its own checkpoint/weight package only after the Qwen mappings were gone.

### P1 input pack (native layout/schedule/noise)

- The full Ref2VA media-pack encode (90 frames, 768×1344) wrote a pack with
  58,845 rows: 4,113 text, 27,216 condition video, 0 condition audio, 300 target
  audio and 27,216 target video.  `build/h3_input_pack_test` reloaded that pack
  and matched the Ref2VA fixture's layout, schedule and target noise bit-exactly.
  A one-block DiT step from the pack completed with `anchors moved by 0`.
- The multi-reference pack (image + standalone audio + audio-bearing video +
  silent video) wrote 4 references and 105,305 rows: 61,728 condition video,
  600 condition audio, 27,216 target video, 300 target audio.  Its tags, fp64
  positions and video/audio modality indices matched
  `MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence` for the actual
  tags and geometries.  Qwen phase: 15,461 text / 15,360 vision tokens, 98.26 s,
  device peak 11.89 GiB; encode total 231.40 s.  A pack with reference audio
  needs an AdaLN package containing the 1.0 condition timestep; the existing
  39-slot `pkg_ref2va_a20` fails with an explicit schedule mismatch, while a
  40-slot package dumped from the pack works.  A 2-step DiT + decode run on the
  multi-reference pack passed (step 1 had 4 distinct timesteps; both steps
  reported `anchors moved by 0`; video/audio decode wrote their outputs).
- After a card0 fault was fixed by reboot, the full 20-step multi-reference run
  completed: 1783.5 s total (prelude 30.7 s, 20 steps of 86.4–86.7 s, video
  decode 18.1 s, audio decode 2.8 s), 20/20 steps with `anchors moved by 0`.
  Output is in `out/multi_ref_full20/` (20 step-array sets, decode_19, MP4 and
  contact sheet).
- `build/h3_layout_test` also checks the released Ref2VA fixture
  (`token_tags`, `position_ids`, 20-step schedules, condition/target noise) and
  two synthetic multi-reference diffusers layout cases.
- `rt/tools/h3_input_pack_layout_ref.py` generates the diffusers reference for
  an arbitrary pack; `rt/test/media_pack_compare.py` covers the interleaved
  multi-reference preprocessor presentation order.

### 15 s reference checks

- Qwen vision tDP, 15 s synthetic video (`15120` vision tokens, P=4):
  `qwen3vl_vision_test --ref .tmp/qwen3vl_ref_15s --cards 4 --which video`
  passed in 14.98 s, RSS 3.74 GiB.  Stream rel errors: 0.0538 / 0.0144 /
  0.0292 / 0.0423.
- Video VAE encoder, synthetic 15 s canvas `362x768x1344` (4×90-frame repeat), P=4: latent
  `[24,107,48,84]`, encode 195.96 s, total 208.45 s, RSS 8.78 GiB.  Its peak
  device allocation was not separately sampled in this run; the 90-frame
  full-resolution P0-3 run measured ~7.38 GiB/card, and the phase uses the same
  fixed 17-frame / 256-tile chunk geometry.
- Audio VAE encoder, 15 s (`2x480000 -> T=600`) was measured in P0-3:
  CPU mean/rows rel 3.85e-6 / 4.67e-6, CUDA ref spread 2.24e-3 / 2.68e-3,
  about 6 s.
- Qwen 15 s reference presentation (P=4; 15 timestamped video blocks, `15294`
  tokens of which `15120` are vision tokens, 50 layers): **fits**, 92.56 s,
  device peak 9.69 GiB, pinned peak 1.06 GiB, host VmHWM 36.79 GiB.  The
  presentation's token IDs/positions were generated with Qwen2TokenizerFast,
  Qwen3VLProcessor and `Qwen3VLModel.get_rope_index` from the synthetic 15 s
  vision tensor; the runtime phase itself uses only fixed tensors.  Log:
  `.tmp/phase_qwen15_p4.log`, output `out/phase_encode_qwen15_p4/phase.json`.
- Existing 15 s T2VA target measurement: 26.69 GiB, 90.5 s/step; 15 s target +
  15 s reference remains unsupported in v1.  4 s target is still inferred from
  the 5 s fixture in the budget report, as noted there.
- **2026-12-28 full 15 s T2VA target** through the native media pack/input pack
  path: 362 frames/1344×768, target video 107,856 rows, target audio 1,206 rows,
  S_real=109,599→109,696, cache budget 0.00 GiB.  49-step rollout + decode
  completed deterministically after the idrope/ref_idx staging-lifetime fix
  (prelude 7.3 s, steps 92.4 s, video decode 51.6 s, audio decode 3.3 s, total
  4592.2 s) with 49/49 anchors pinned; outputs `(362,768,1344,3)` video and
  `(2,1,482400)` audio.  See `out/t2va15s_full_real_fixed_20261228/` and
  `out/t2va15s_pack_20261228/`.  The earlier `out/t2va15s_full_real_20261228/`
  is the pre-fix historical comparison.

## Media-pack path (P1)

`--media-pack DIR` replaces the fixed P0 inputs with the media pack written by
`tools/h3_preprocess.py` (FFmpeg runs outside `rt`).  The encode phase then uses
the native Qwen2 BPE tokenizer, H3 presentation, Qwen3VL processor, and the
video/audio VAE encoders on every visual and audio-bearing reference in request
order.  The presentation order (audio label before its video, standalone audio
labels, image/video blocks) is preserved in the token tags and vision grids.
See [MEDIA_PACK.md](MEDIA_PACK.md) for the workflow/manifest and
[INPUT_PACK.md](INPUT_PACK.md) for the pack schema, packed layout, condition
timesteps, target geometry, schedule and RNG rules.

After encoding, `write_input_pack` writes the clean latents/audio rows, text
stream, target geometry and sampling parameters.  The layout (positions/tags,
`video_runs`/`audio_runs`), the two sigma schedules and the initial
condition/target noise are built natively by `RealCase` from that pack, not
stored as precomputed fixtures.  The runtime's old two-run assumption and
row-range audio handling have been replaced by the explicit maps.

## Limits

- The P1 `--media-pack` path supports multi-reference visual/audio packs and
  feeds the input pack to the DiT phase.  `fl2va` keyframes (with `i2va` as the
  single-first-frame alias), hybrid `ref2va` keyframes (plus at least one
  reference) and `target.aspect_ratio="auto"` are supported.
- The VAE decoder builds the reference `_split_tiles(axis, 256, 64)` plan from
  the target latent geometry; each target axis must be at least 256 px
  (latent ≥16), otherwise it is rejected with an explicit error.  Target frame
  counts and modality offsets are pack-driven.  The audio decoder sizes its
  seven stage buffers and alias-free scratch from the target audio latents
  (405 / 10 s and 603 / 15 s verified, in addition to the 320 / 8 s fixture).
- The full 15 s target + 15 s reference combination is explicitly not supported.
