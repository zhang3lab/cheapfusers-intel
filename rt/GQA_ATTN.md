# GQA attention runtime operator (SPEC_gqa_attention.md v1)

The Qwen3-VL text GQA attention core now has a Level Zero wrapper in this tree.
The device kernel is the nGEN zebin from the Xe-HPG release tree:

```
/mnt/dache/cheapattention-intel-xe_hpg/release/xe_hpg/out_gqa/gqa_whole_def.bin
```

and the head-major packing kernels are AOT-compiled into
`build/kernels/gqa_pack_dg2.bin` from `kernels/gqa_pack.cl`.

## Files

- `src/gqa_attn.{h,cpp}` -- `GqaCardMap`/`GqaGroupDesc`, the P=2..8 map builder,
  fail-fast validation, and the synchronous `GqaAttn` operator.
- `kernels/gqa_pack.cl` -- `gqa_pack_q`, `gqa_pack_k`, `gqa_pack_v`,
  `gqa_unpack_o`.
- `test/gqa_attn_test.cpp` -- map checks, descriptor fail-fast, full 8-head group,
  partial 2/3-head groups, CPU online-softmax reference, padded-row zero check.

Build and run:

```sh
make kernels build/gqa_attn_test
./build/gqa_attn_test
```

## API

```cpp
GqaCardMap map;
gqa_build_card_map(P, card, map);          // P=2..8, balanced Q heads + KV coverage
GqaAttn op;
op.load(z, card, gqa_bins, pack_bin);      // once per card
GqaGroupDesc d;
d.n_q       = map.group_nq[lg];
d.S_pad     = S_pad;
d.valid_len = valid_len;
d.scale     = 1/sqrt(128);
d.q_local   = map.group_q_local[lg];
d.q = q_dev; d.k = k_dev; d.v = v_dev; d.o = o_dev;  // USM device pointers
op.run(card, d, map.Qc, &map);             // one local KV group, synchronous
```

`q`/`o` are `[Qc][S_pad][128]` BF16, `k`/`v` are the local group's `[S_pad][128]`
BF16. `run` drains the card batch list, packs Q/K/V on the device, dispatches the
GQA kernel once, unpacks O to the head-major contract (zeroing padded rows), and
waits. The host loops over `map.Gc` groups.

The GQA kernel keeps the H3 9-argument ABI; `iters` is ignored and `phasecode`
carries `valid_len`. The runtime `GqaAttn` passes a dummy for the unused
`state/ml/den` arguments.

## Verification

`./build/gqa_attn_test` on the current A750:

```
maps P=2..8: PASS
descriptor fail-fast: PASS
P=4 card=0 group=0 n_q=8 S_pad=256 valid=26: max_abs=0.00781 pad_zero=1 PASS
P=3 card=1 group=0 n_q=2 S_pad=192 valid=26: max_abs=0.00781 pad_zero=1 PASS
P=5 card=1 group=0 n_q=3 S_pad=320 valid=26: max_abs=0.00780 pad_zero=1 PASS
```

The larger kernel/pack validation (P=2..8 maps, 26-token T2VA padding, Ref2VA
4113, 24k sampled rows, causality, all four A750s bit-identical) lives in the
release tree: `cheapattention-intel-xe_hpg/release/GQA.md` and
`release/tools/verify_gqa.py`.

## Wiring status (2026-12-25)

The operator is the attention core of the native Qwen3-VL text tower
(`src/qwen3vl_text.cpp`; see [QWEN3VL.md](QWEN3VL.md)).  Implemented on top of
this core:

- the text A Ulysses path: token split, QKV/O host-staged A2A, full-sequence
  attention for the card's local Q heads/KV groups, no text all-reduce;
- q/k RMSNorm, interleaved mRoPE `[24,20,20]`, out_proj, SwiGLU, residual, and
  deepstack 0/1/2 injection;
- the P=1 map extension and P=2..8 maps; the per-card loop over `Gc` groups and
  `GqaCardMap` routing;
- vision tDP (full 27-layer tower per card, t-plane split, final pooler + 3
  deepstack gather) feeding text A.

Still open:

- the DiT `CardRun`/phase manager does not load `GqaAttn`; the native text tower
  is a standalone `text_run` call for now;
- `GqaAttn::run` is synchronous and uploads `q_local` per group; it is the
  correctness path, not the final throughput path;
- `S_pad % (P*64)` is retained; the text tower pads to exactly that (P=1 pads
  to a 64 multiple), so relaxing the device-independent check is optional.

## 2026-12-25 check (A+tDP current; historical text B/TP)

I rebuilt/re-ran this tree's test and the release verification:

- `make kernels build/gqa_attn_test && ./build/gqa_attn_test`: PASS for the
  P=1..8 maps (P=1 map added for the native text tower), descriptor fail-fast,
  full 8-Q-head group, partial 2/3-Q-head groups; 26-token padding is zeroed.
- `cheapattention-intel-xe_hpg/release/tools/verify_gqa.py --large`: PASS for
  P=2..8 maps, operator groups (partial/full), T2VA padding, no-padding,
  strict causality, fail-fast, and 4x A750 bit-identical. With `--large`,
  the Ref2VA 4113-token point passed (max_abs ~0.011 vs FP32 reference) and
  the 24k sampled-rows check passed (max_abs 0.00781, no NaN/Inf, padded rows
  zero). Logs: [`.tmp/gqa_verify.log`](../.tmp/gqa_verify.log) and
  [`.tmp/gqa_verify_large.log`](../.tmp/gqa_verify_large.log).

**Usability for the selected A+tDP design**

- The attention core is usable after text A's QKV A2A: it consumes full-sequence
  local Q heads/KV groups; text A needs QKV/O A2A outside this kernel and has
  no text all-reduce.
- The Q-head-balanced/KV-coverage map and its K/V group routing are now
  implemented in `src/qwen3vl_text.cpp` and exercised by the P=1..4 text tests;
  historical text B's TP/local-KV duplication is not the current design.
- **Padding**: `gqa_validate_group` still requires `S_pad % (P*64) == 0`; the
  text A path pads to exactly that (and P=1 was added to the map builder).  The
  device kernel itself has no P*64 sequence-split dependency, so relaxing the
  check to a 64 multiple remains an optional future cleanup.
- **Model wiring**: `GqaAttn` is now loaded by the native Qwen3-VL text tower
  (`src/qwen3vl_text.cpp`), but still not by the DiT `CardRun`; the phase
  manager and the shared `rt` executable integration remain open.  `GqaAttn::run`
  is synchronous and uploads `q_local` per group, so it is a correctness path,
  not the final throughput path.
- GQA operator validation is on the current 4x A750; P=8 mapping is tested,
  but true 8-card execution is not available here.
