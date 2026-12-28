# Native H3 front-end: tokenizer, presentation, mRoPE and Qwen3VL processor

This is the first P1 slice of [TODO_20](TODO_20_self_contained_inputs.md) §11:
the raw-text side of a MiniMax-H3 request now runs natively in `rt`, without
Qwen2TokenizerFast, Qwen3VLProcessor or Qwen3-VL `get_rope_index` at runtime.

Implemented (2026-12-27):

- **Qwen2 BPE tokenizer** (`src/h3_tokenizer.{h,cpp}`)
  - reads `vocab.json`, `merges.txt` and the `added_tokens_decoder` table from
    the H3 tokenizer directory;
  - BPE on token ids with the byte-level GPT-2 mapping, all 151643
    base vocab ids and all 151387 merges;
  - Qwen2 pre-tokenizer regex alternatives (apostrophe contractions, letter
    runs, single numbers, punctuation runs with optional leading space,
    newline rules and the two whitespace branches);
  - NFC normalization and Unicode Letter/Number/space classification via ICU
    (`libicuuc`/`libicudata`); the BPE itself is native code, not an ICU or
    Python tokenizer;
  - added tokens matched eagerly against the raw text, so
    `<|vision_start|>`, `<|image_pad|>`, `<|video_pad|>`, … round-trip.
- **H3 presentation** (`src/h3_presentation.{h,cpp}`)
  - request-order labels: `<Audio j>: ` (label only), `<Picture i>: ` +
    image block, `<Video k>: ` + per-block `<{t:.1f} seconds>` + video block,
    then the verbatim prompt;
  - `<|vision_start|>` / `<|image_pad|>` or `<|video_pad|>` /
    `<|vision_end|>` blocks, with vision tokens `vision_tokens = grid.t*h*w/4`;
  - H3 AdaLN token tags (text=1, vision=0), Qwen `mm_token_type_ids`
    (text=0, image=1, video=2), `visual_pos`, and a video content mask;
  - `get_rope_index` equivalent: video grids are split into one grid row per
    temporal block, text runs advance all three channels, vision runs use
    Qwen3-VL's `(start + t, start + h, start + w)` layout and advance by
    `max(t, h/2, w/2)`;
  - the diffusers 2 fps sampling/timestamp rule (`_sample_video_condition_frames`):
    `round(cursor)` is round-half-to-even, sampled frames are merged in pairs,
    a short final block repeats the last timestamp, and block timestamps are the
    mean of the merged pair.
- **Qwen3VL processor** (`src/h3_processor.{h,cpp}`)
  - uint8 RGB → BF16 `(x - 127.5) / 127.5` (the fused rescale+normalize used by
    Transformers 5.x, then round-to-nearest-even BF16);
  - 2 fps temporal sampling for video, padding an odd sampled frame count by
    repeating the last frame;
  - patchify in the Qwen processor layout
    `[grid_t, grid_h/2, grid_w/2, 2, 2, C, temporal_patch, 16, 16]`; images
    repeat the single frame over the temporal patch;
  - grid calculation and the processor's `smart_resize` rules.  Frames that
    the reference processor would resize are rejected with the required target
    dimensions instead of silently using a different grid.  The bicubic resize
    itself is deliberately left to the FFmpeg media front-end (next P1 slice).

## Files

| file | role |
|---|---|
| `src/h3_tokenizer.{h,cpp}` | native Qwen2 BPE tokenizer (ICU only for Unicode NFC/classification) |
| `src/h3_presentation.{h,cpp}` | H3 labels/vision blocks/tags/mm types/visual rows, mRoPE positions, video block sampling |
| `src/h3_processor.{h,cpp}` | normalize/sample/pad/patchify RGB frames into BF16 `pixel_values` + grid |
| `src/json_value.h` | JSON value/parser shared by metadata and tokenizer files; `real_io.cpp` now includes it instead of a private copy |
| `test/h3_frontend_test.cpp` | exact comparisons against frozen HF references and the existing conditioner fixtures |
| `tools/h3_frontend_ref.py` | regenerates the frozen HF references (`.venv-cuda` + transformers) |
| `test/ref/h3_frontend/` | tokenizer/presentation/processor cases and the three prompt texts |

Build and run:

```sh
cd rt
make build/h3_frontend_test
./build/h3_frontend_test
```

The test takes the tokenizer from
`/mnt/dache/models/MiniMax-H3/tokenizer` and the references from
`test/ref/h3_frontend`; `--tokenizer`, `--ref`, `--qwen-ref` and
`--ref2va-ref` override them.

## Validation performed

- **Tokenizer**: 30 frozen `Qwen2TokenizerFast(add_special_tokens=False)` cases
  (labels, timestamps, English prompts, CJK/Cyrillic/Korean, emoji, composed and
  decomposed accents, added tokens, tabs/newlines, multiple/trailing spaces).
  All ids match exactly.
- **Presentation + mRoPE**: 3 frozen cases (image, video with half-even
  timestamp rounding, audio + two videos + image ordering) match ids, H3 tags,
  Qwen mm types and positions exactly.
- **Existing conditioner fixtures (bit-exact ids/positions/mm/visual rows):**
  - T2VA prompt: 26 tokens;
  - I2VA image presentation: 1935 tokens;
  - Ref2VA video presentation: 4113 tokens = 73 text + 4040 vision, 4 blocks of
    1008 vision tokens, positions and mm types identical to
    `test/ref/qwen3vl_ref2va/*`.
- **Qwen3VL processor**: small synthetic image (`256x384`) and video
  (`25x64x96`, 2 fps → 3 sampled frames → 4 padded → 2 temporal blocks) produce
  **bit-identical** BF16 `pixel_values` and grids to the HF processor.  The
  actual Ref2VA frames (`.tmp/ref2va/ref_frames.rgb`, 90x768x1344) produce
  `[4,48,84]` and are **bit-identical** to
  `test/ref/qwen3vl_ref2va/vision_image_pixels.npy` (16128x1536 BF16).
- `build/rt` still builds with the new sources and ICU; the P0 fixed-tensor
  encode phase is unchanged.

## Limits / next P1 items

- The native processor itself does not resize.  The FFmpeg preprocessor in
  [MEDIA_PACK.md](MEDIA_PACK.md) performs the H3 canvas normalization and the
  processor's `smart_resize` (notably 768x1344 -> 672x1184 for a 15 s reference
  at 2 fps) before handing frames to `rt`.  A resize-needed input to the native
  processor itself still returns an explicit error with the target dimensions.
- Media decode (images/video/audio), A/V demux/resample to 32 kHz stereo,
  24 fps alignment and the H3 canvas normalization now live in
  `tools/h3_preprocess.py`; `rt --media-pack` consumes its output for the
  encode phase.  See [MEDIA_PACK.md](MEDIA_PACK.md).
- The freezes are library-level; the encode phase now has a `--media-pack`
  path for the native tokenizer/presentation/processor, while the fixed
  P0-tensor path remains for regression.
- No multi-reference runtime layout, reference audio rows, condition
  timesteps or target 4–15 s geometry yet; those are the remaining P1 items.
