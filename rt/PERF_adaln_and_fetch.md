# Two real-path performance questions: AdaLN precompute, and the pinned ring's 0.34 GB/s

Status (2026-12-10): item 1 is **implemented and measured** (numbers updated below, "as built"
section at the end); item 2 is measured and still proposed. The probes are `test/adaln_gemm`
and `test/pin_ring_rate`, and `real_main.cpp` prints the per-phase split of a step (it had none
before, so the earlier "the ring is 60 % of the step" was an inference from the first, cold step).

## Where a step's time actually goes

P=3, 50 blocks, S_real = 61,039, `--nsteps 3`, card 0's counters, ms **per layer**
(50 layers per step; `fetch` is outside `real_layer`, the rest is inside it):

| phase | step 0 (cold) | steps 1-2 (warm) | share (warm) |
|---|---:|---:|---:|
| attention | 590.9 | 591.2 | **53 %** |
| FFN (gate/up + silu + down) | 142.2 | 139.5 | 13 % |
| A2A h2d (QKV receive) | 66.6 | 66.7 | 6 % |
| QKV GEMM | 65.8 | 65.2 | 6 % |
| A2A d2h (QKV send) | 58.6 | 58.6 | 5 % |
| **weight fetch (548 MB/layer)** | **1091.5** | **57.7** | 5 % |
| out_proj | 22.1 | 22.3 | 2 % |
| A2A h2d (O, hidden under attention) | 23.4 | 23.3 | 2 % |
| pack_a2a | 6.8 | 6.8 | 1 % |
| host per-step work (AdaLN tables 2.2 s + heads + pack_inputs + Euler + .npy) | ~58 | ~58 | 5 % |
| **step wall time** | **128.1 s** | **55.6 s** | |

(Measured before the 2026-12-11 padding change. With the packed sequence padded to 128 rows
instead of a power of two - `S = 61,056` - every row-proportional phase drops 7 %, the layer goes
919.7 -> 890.5 ms and the fixed device buffers 6.39 -> 6.01 GiB/card, with **bitwise identical
outputs**; see [`TODO_07_attn_tile_dispatch.md`](TODO_07_attn_tile_dispatch.md) §7.)

Two things fall out of this table:

1. **the ring already runs at PCIe speed once the box is warm**: fetch 57.7 ms for a 548 MB
   miss window = **9.5 GB/s**, and the main thread waits for the producer only **1.3 ms** per
   layer. The 0.34 GB/s figure is entirely the **first step** (1091 ms/layer, 1019 of it
   waiting on the ring), where the fill takes 1.5-1.7 s instead of 56 ms;
2. after that, **attention is the bottleneck** (53 %), not the fetch. The host AdaLN pass is
   2.2 s of a 55.6 s step (4 %).

## 1. AdaLN on the GPU, precomputed once before denoising

**Verdict: feasible and cheap (~7-11 s once, instead of 2.2 s × 49 steps = 108 s).** It also
removes the per-step 26 GiB re-read of the checkpoint, which is what keeps the box at 100 % RAM
and therefore what makes the *next* item hurt.

What is computed per step today (`real_build_tables`, `real.cpp`): for each of the 50 layers, a
matrix-vector product `out[t][n] = Σ_k W_l[n][k]·silu(temb[t])[k] + bias[n]` with
n < 96768 = 6·d·3 and k < 2688, for the step's T = 2..3 distinct timesteps, in double precision.
The weights are static; only `silu(temb)` changes, and it depends on the *timestep*, of which
the 49-step ladder has **98 distinct values** (49 `t_video` + 49 `t_audio`, overlapping at 0.0,
+ t_cond = 0.999). So the whole ladder's projection can be done in one batched pass:

* batch all 98 timesteps into one GEMM per layer, in the orientation the checkpoint already has
  (`W_l` is stored `[96768][2688]`, and the tiny `silu(temb)^T` is `[2688][98]`):
  `C[96768][98] = W_l · X^T` — **no 520 MB host transpose**;
* `test/adaln_gemm 98 2688 96768 1` measures that shape on one A750:

| quantity | value |
|---|---|
| GEMM per layer | 63.0 ms (0.8 TFLOP/s — it is a skinny, memory-bound GEMM) |
| weight upload per layer | 95 MB/s…: 520 MB at 5.4 GB/s (pageable H2D), 9.7 GB/s through the pinned ring |
| readback per layer | 38 MB at 10.5 GB/s |
| rows written | **98/98** (this is the check that matters: the cinfba kernel's small-M defect
  is what pushed this projection onto the CPU in the first place) |
| accuracy vs a double-precision dot product | worst rel **2.3e-6** over 24 sampled
  (timestep, column) pairs, including the first and last row |

Cost of the one-off pass: **50 × 520 MB = 26 GB read once**, which is what dominates it — the
AdaLN weights are the one part of the checkpoint the encoder never touches (`w_adaln = 0`), so
they are cold. Measured in situ (50 layers, 3 cards): **24.6 s** for 4 timesteps, of which 21-25 s
is the read, 2.7 s the H2D (9.7 GB/s through a pinned staging buffer), 0.4 s the host fold and
0.1 s the GEMM (`slots` is small; at 98 slots the GEMM is 63 ms/layer). A single `pread` stream
only gets ~1.1 GB/s of the shard's 2.2 GB/s: it goes through the page cache while the box is under
memory pressure, and `POSIX_FADV_WILLNEED` lookahead 4 layers ahead did not improve it (the box,
not the disk, is the limit - the same shard reads at 2.2 GB/s with `O_DIRECT` and 6.8 GB/s hot).

Design that falls out of it:

* **storage**: 50 layers × 98 timesteps × 6·3·d f32 = **1.90 GB** on the host — the same
  `[6][9][d]`-shaped tables the runtime uploads today, just indexed by timestep; per step only
  the step's 3 timesteps are assembled (9 rows × 50 layers = 58 MB of memcpy) and the existing
  per-layer `real_adaln()` upload (1.16 MB) is unchanged;
* **for longer schedules** precompute in windows: one pass costs 26 GB of H2D + 3.2 s of GEMM
  ≈ 6 s, so a window of 16 steps amortises it to ~0.37 s/step, still 6× cheaper than the
  CPU pass and with none of the DRAM traffic;
* **cost of the change**: the tables are bf16-rounded today, so the GPU path changes only the
  values that sit on a rounding boundary — the ladder has to be re-baselined, but the step-0
  numbers move in the 5th digit (`v` relL2 3.031e-2 → ~3.0e-2, `x_out` 8.6e-5 unchanged);
* **risk**: none on the numerics side (2.3e-6 is *better* than the reference's own bf16 AdaLN
  GEMM); the only real risk is the 1.9 GB of host RAM, which is what the 26.9 GiB reservoir
  competition is about — see below, they are the same problem.

## 1b. As built

`CardRun::real_precompute_adaln()` runs once after the text prelude, on card 0 (the tables are
shared; each card still uploads its own 1.16 MB per layer). It reuses existing device buffers
(`w_scratch_` for the 520 MB weight, `proj_c` for the C[adaln_n][slots], `ada_tab` for
silu(temb)^T), so it adds no device memory, and reads each layer's weights with `pread` into one
of two pinned staging buffers on a worker thread while the previous layer streams to the card.
`real_main.cpp` then builds each step's 9-row table with `real_adaln_assemble()` (a 58 MB memcpy)
plus the cheap `real_ntab_tables()` instead of `real_build_tables()`.

Measured, P=3, 50 blocks (`--nsteps 4` is the smallest range with 8 timesteps):

| quantity | CPU path | GPU precompute |
|---|---|---|
| AdaLN tables per step | 1.1-2.3 s | **0.2-0.5 s** |
| step 1 (warm) | 56.0 s | **53.7 s** |
| one-off | — | **24.6 s** (10 blocks: 3.1 s) |
| tables in host RAM | — | layers x timesteps x 387 KB (49-step ladder: 1.90 GB) |
| numeric difference | — | 21 of 290,304 layer-0 table values (0.007 %), each 1 bf16 ULP |

Break-even is ~11 steps at this one-off cost, so the 49-step ladder saves ~85 s. The numbers
shift slightly because the projection is now f32-accumulated on the card instead of f64 on the
host: step 0 against the reference ladder goes `v` 3.031e-2 → 3.120e-2, `a_v` 8.9e-3 → 1.36e-2,
`x_out` 8.64e-5 → 8.89e-5, `a_x_out` 6.9e-5 → 1.05e-4 (all still inside their bands, `a_v` is a
640x32 tensor so its relL2 is the noisiest of the four - the CPU baseline itself already reaches
5.0e-2 on `a_v` at step 31 of the ladder, so this shift is inside the existing spread). `RT_ADALN_PRECOMP=0` keeps the CPU path
for A/B, and the layer-0 table can be diffed through `RT_DUMP_REAL` (`ada_l0_c0.bin`), which is
how the 21 values above were counted.

Side effect of the same change: `RealWeights::drop_page_cache()` (`posix_fadvise(DONTNEED)` on
every shard once the checkpoint is no longer needed) releases tens of GB of page cache. Step 0's
weight fetch went from 1091 ms/layer to 877 ms/layer because of it - the first instalment of
item 2.

## 1c. The bf16 pre-fold cache (`TODO_12`, 2026-12-17)

The precomputed AdaLN table is now stored as **bf16 pre-fold** (`real_adaln_fold` stores
`bf16_rn(C+bias)`; the p=1/4 norm fold moved to `real_adaln_assemble`).  This is option A of
`TODO_12`: the per-step f32 tables and the 49-step outputs stay bitwise identical to the old f32
cache.  Cache sizes:

| case | f32 cache | bf16 cache |
|---|---:|---:|
| T2VA 97 slots | 1.75 GiB | **0.87 GiB** (938,649,600 B, 0.874186 GiB) |
| I2VA 98 slots | 1.77 GiB | **0.88 GiB** (948,326,400 B, 0.883198 GiB) |

On the 4xA750 T2VA run the precompute was 31.2 s for 97 slots (read worker 25.13 s, h2d 2.68 s,
d2h 0.49 s, fold 0.76 s); the 98-slot I2VA precompute took 20.4 s on a 1-card/1-resident run
(read 17.37 s, fold 0.50 s).  The metric is dominated by the 26 GB checkpoint read, not the cache
write, so these numbers mostly reflect the box/page-cache state.  Per step, the bf16
`real_adaln_assemble` is 0.02 s (the separate `norm_out` pass is 0.07 s; both are inside the old
0.2-0.5 s table budget).  A full 49-step T2VA run (`out/t2va_rt_sglang_cuda_embed_s49_bf16`)
produced 199/199 bitwise-identical `v/a_v/x_out/a_x_out` and decode arrays against the old
f32-cache run (`out/t2va_sglang_p4_s49_rollout`), and a 3-step, 1-card run also gave a bitwise
`ada_l0_c0.bin` against the f32 formula.  Max RSS of the full bf16 run was 63,244,196 KB
(60.3 GiB); the cache saving is 0.874 GiB, the rest is the 26.9 GiB reservoir and mapped
checkpoint.

The optional cinfba-12 linear-record cache (`RT_ADALN_CINFBA=1`, default off) takes the same bf16
data to **705,734,116 B = 0.657266 GiB** (T2VA 97; I2VA 98 is 713,007,288 B = 0.664040 GiB) and
decodes only the active timesteps per step.  The full 49-step T2VA A/B was 199/199 arrays
bitwise-identical to the bf16 (and old f32) run; the cache-only post-checkpoint-release RSS is
1.85 GiB (bf16) vs 1.63 GiB (cinfba).  The offline probe, full 469M/474M-value bitwise checks
and the runtime A/B are in [`../research/adaln_cinfba/`](../research/adaln_cinfba/) and
`TODO_12`.

## 2. The pinned ring's 0.34 GB/s

**Verdict: the ring is not broken and needs no bandwidth work — at the real sizes it already
delivers ~10 GB/s standalone and 9.5 GB/s in the steady state. The 0.34 GB/s is a cold-start
symptom of RAM over-subscription, and the fix is to stop over-subscribing.**

Standalone measurements (`test/pin_ring_rate`, 26.9 GiB pageable+THP source, 548 MB window,
the real fill/upload pattern):

| scenario | rate |
|---|---|
| ring fill, 1 thread, the real 26.9 GiB source | **10.4 GB/s** (56 ms/fill) |
| H2D from the pinned ring | **9.7 GB/s** |
| 3 cards filling the same layer simultaneously (the real pattern) | 7.2 GB/s per card |
| H2D straight from the pageable+THP reservoir (no ring at all) | 6.7 GB/s (1 card), 4.0 GB/s median (3 cards, unstable) |
| ring fill in the real run, **step 0** | 1.5-1.7 s per fill = **0.33-0.36 GB/s** |
| ring fill in the real run, **steps 1+** | 56 ms per fill = **9.5 GB/s** |

So the same memcpy is 30× slower in step 0 than in step 1. The system sampler run alongside
(`/proc/meminfo` + `/proc/vmstat`, 2 s) shows why: during the first step the box sits at
`MemFree ≈ 0.7 GB` with the 26.9 GiB reservoir in `AnonPages`, and over the 131 s window
**`pswpout` grows by 8.35 GiB and `pswpin` by 4.24 GiB** while `pgsteal_direct` climbs. The
reservoir was written 30 s earlier by the encoder, but by the time step 0 runs, the encoder's
26.9 GiB dirty anonymous pages plus the 66 GB checkpoint page cache have pushed the box into
swap; the first pass over each layer then faults pages back in one 548 MB window at a time,
serialised inside `fetch_weights` (that is what the 1019 ms of `stage-wait` is).

After step 0 the checkpoint pages have been evicted, the reservoir is resident again, and the
fetch is fully hidden (1.3 ms of wait). Fixing the cold start is worth ~70 s per process
(128 s → ~60 s for step 0, i.e. 2.5 % of a 47 min ladder) and removes the risk of a mid-ladder
thrash. Three independent, small changes:

1. **Drop the checkpoint page cache once the checkpoint is no longer needed.**
   `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` on the 14 shards after the text prelude and
   (with item 1) after the one-off AdaLN pass. That is tens of GB of clean page cache released.
   Without item 1 this is impossible: the per-step AdaLN pass re-reads 26 GiB of it every step,
   which is exactly what keeps the pressure on. **This is the coupling between the two items.**
2. **Bring the reservoir back before the first step**, not inside it: an
   `madvise(MADV_WILLNEED)` + `MADV_SEQUENTIAL` touch pass over the reservoir right after
   encoding turns 50 serialised 1.6 s fault-ins into one sequential pass
   (26.9 GiB at 2-10 GB/s = 3-13 s).
3. *(optional)* **Make the reservoir reclaimable instead of swappable**: mmap it from a file
   next to the output (`<real-out>/reservoir.bin`, 28.9 GiB) instead of `posix_memalign` +
   anonymous memory. Clean file pages can be dropped and re-read from NVMe by the kernel,
   instead of forcing 26.9 GiB of anonymous memory through a 7 GiB swap — which is what makes
   the whole box thrash. Costs 28.9 GiB of disk (`/mnt/dache` has 130 GB free) and the encoder
   becomes a file writer.

Note that the fetch is only 5 % of a warm step, so none of this changes the steady-state step
time much — its value is the first step and the removal of a failure mode.

## The attention roofline (measured)

Attention is 53 % of a warm step, so its effective rate decides what is worth doing next.
From the same counters (591 ms/layer) and the shape: one layer is
`4 * S^2 * H * dh` FLOPs with S = 65,536 (the *padded* packed length), H = 56, dh = 128, i.e.
2.199e12 FLOP per head.  Under Ulysses each card owns 19 (or 18) heads and computes **all**
65,536 Q rows for them (the A2A delivers every peer's Q panels), which is why P=1 takes 3.85x
the attention time of P=3 rather than a third of it.

| quantity | value |
|---|---|
| per layer, one card (19 heads) | 4.18e13 FLOP / 0.591 s = **70.7 TF/s** |
| aggregate, 3 cards (56 heads) | 1.23e14 FLOP / 0.591 s = **208 TF/s** |
| same, with the now-default exact-row dispatch (1908/954 tiles) | 1.07e14 (0.868x) / 0.515 s = **207 TF/s** - the rate is unchanged, the work is 13 % smaller |
| after the 2026-12-11 kernel (`mod n` wrap, `phasecode` retired) | 520.8 ms/layer in the pipeline, i.e. unchanged within the ±1 % run-to-run noise |
| the same cards' GEMM rate (QKV / FFN, measured in the same run) | 77.6 / 72.6 TF/s per card |
| project model ceiling for a bf16 GEMM (`RECONCILE_v4_model.md`) | 76.3-76.5 TF/s per card |
| padding waste (S_real = 61,039 of 65,536 rows) | 13 % -> **181 TF/s useful** |
| per step (50 layers) | **29.5 s** of the 55.6 s step |

So the attention kernel is already at **93-97 % of the GEMM rate** on the same cards: it is not
a kernel-tuning problem any more, the only levers left are *fewer FLOPs* (the 13 % padding
waste is ~3.8 s/step) or overlapping it with the A2A/weights - not more TF/s.  For reference,
P=1 measures 54.1 TF/s on one card, i.e. the spilling configuration costs ~23 % of the
attention rate as well.

## Where the 49-step ladder landed (2026-12-11)

Everything in this file has since been measured end to end on the full ladder
(`REAL_INPUT.md`, one process, 49 steps, 50 blocks, P=3): **48.5 s/step median, 42 min 33 s
total**, `v` relL2 median 1.24e-2 (cos ≥ 0.99992), anchors bitwise and Euler exact on 49/49
steps. The one-off costs are 11 s (exponent scan) + 29 s (reservoir encode) + 54 s (text
prelude) + **41 s (AdaLN precompute)**.

Per layer, in the same run (card 0, steady state): attention 521, FFN 129, A2A h2d 62 / d2h 54,
QKV 61, fetch 83, out 20, pack 6, O-h2d 22 → **~890 ms/layer**. Against the pre-2026-12-11 code
(1120 ms/layer, 55.6 s/step) that is **-21 %**, from three changes that are now all default:
the exact-row attention dispatch (590.8 → 514.9), the 128-row padding (every row-proportional
phase -7 %), and the AdaLN precompute (58 ms/layer of host work → 0.2 s/step).

## vs the CUDA reference ladder

The 49-step track this runtime is checked against was produced by the official Python/torch
fl2va implementation on **one RTX 4070 Ti SUPER** (its `SUMMARY.md`: one process per step,
`--ffn-chunk 8192`, peak **4.53 GB** of device memory - so it streams/offloads the ~29 GB of
bf16 block weights per step as well - median **295 s/step**, 238 min for the 49 steps). Same
work per step: 50 blocks over the same 61,039 packed rows.

| | CUDA reference | rt (2026-12-11) |
|---|---|---|
| device | 1 x RTX 4070 Ti SUPER (16 GB) | 3 x Arc A750 (8 GB) |
| weights | ~29 GB bf16, offloaded/streamed per step (peak 4.53 GB device) | 12-bit stream from host DRAM, 540 MB/layer over PCIe every step (28.9 GiB/step, 5 % cache hit) |
| processes | one per step (model reloaded each time) | **one process for all 49 steps** |
| per step | 295 s (260-323) | **48.5 s** (48.4-52.1) |
| 49 steps | 238 min | **42 min 33 s** (40.9 min of steps + 1.7 min of one-offs) |
| speedup | - | **6.1x per step, 5.6x in total** |
| per card-second | 295 s | 145.5 s (48.5 x 3) -> **2.0x** |
| implied rate | ~26 TF/s (7.7e15 FLOP/step) | **~53 TF/s per card** (~158 TF/s aggregate); attention alone 68 TF/s/card, the GEMMs 75 TF/s/card |

The per-step FLOPs are ~7.7e15 (attention 5.3e15 of them, the rest the four block GEMMs), i.e.
~26 TF/s for the reference against ~53 TF/s per card (158 TF/s aggregate) for rt. Both sides
stream the weights, so the difference is implementation efficiency (native bf16 DPAS kernels,
a 12-bit weight stream (1.5 B/value instead of 2 B/value bf16, i.e. 25 % less PCIe traffic),
and the Ulysses A2A instead of a single card doing all 56 heads). The wall-clock summary is the simple one: **the whole 49-step ladder
runs in 42.6 min on 3 mid-range cards, 5.6x faster than the 4-hour reference run**, and the
agreement with it is unchanged (`x_out` 1.1e-4 median).

Accuracy against that same reference is the table in `REAL_INPUT.md` (`v` relL2 median 1.24e-2,
`x_out` median 1.1e-4, anchors bitwise and Euler exact on 49/49). For steps 0-3, where the
*previous* A750 implementation could be compared (`x_out` 6.87e-5 / 1.07e-4 / 1.32e-4 / 1.50e-4),
rt gives 8.47e-5 / 1.04e-4 / 1.05e-4 / 1.04e-4 - i.e. the same cross-device agreement, and
without the step-4 corruption that killed that ladder (`ANCHOR_CORRUPTION.md`).

## What to do, in payoff order (updated)

1. **attention is still the biggest single item: 521 ms/layer, 59 % of a layer.** It now runs
   at ~207 TF/s aggregate (70.7 per card, 93-97 % of the same cards' GEMM rate) on the real
   61,056 rows, so kernel-level tuning is exhausted: the remaining levers are *fewer FLOPs*
   (none left at this schedule: the padding is 17 rows) or **overlapping it** with the A2A and
   the weight fetch (see 2 and 3).
2. **A2A staging: 62 + 54 = 116 ms/layer (13 %)** - 1.55 GB/layer/card through pinned host
   memory (it was 1.7 GB at the old padding). Only P2P or a fused pack/send removes it
   (`research/SIDECAR_HOST_FENCE_DESIGN.md`, `DESIGN_ulysses_timing_v4_async.md`). This is now
   the second-largest item and the only one that is pure transport.
3. **weight fetch: 83 ms/layer (9 %)** - 540 MB/layer at 9.5 GB/s once the first step is past.
   The cold step 0 (113 s vs 48.5) is the remaining instance of the old problem; the fix is the
   memory-pressure side of item 2 in this file (drop the checkpoint cache earlier - done - plus
   not co-running memory hogs).
4. **FFN 129 ms/layer (14 %)** and QKV 61 (7 %): already at the cinfba kernel's rate (72-78
   TF/s per card); only a better GEMM helps.
5. Host per-step work: ~0.5 s/step now (the AdaLN tables are a 58 MB memcpy), i.e. below the
   noise of the 48.5 s step.

## Reproducing## Reproducing

```bash
cd rt && source /opt/intel/oneapi/setvars.sh

# the phase split (new): one step, then read the "card0 ... ms/layer" line
./build/rt --real --cards 3 --resident 50 --blocks 50 --nsteps 3 --step 0 --real-out /tmp/split

# item 1: the batched AdaLN GEMM in the checkpoint's own layout
make build/adaln_gemm && ./build/adaln_gemm 98 2688 96768 1
#   -> gemm 63.0 ms/layer, 98/98 rows written, worst rel 2.3e-6

# item 2: what the ring does in isolation, at the real sizes
make build/pin_ring_rate
./build/pin_ring_rate 26.9 548 50 1 0 1     # fill only          -> 10.4 GB/s
./build/pin_ring_rate 26.9 548 50 1 1 1     # fill + H2D         -> 7.8 + 9.7 GB/s
./build/pin_ring_rate 26.9 548 50 3 0 1     # 3 cards, same layer-> 7.2 GB/s/card
./build/pin_ring_rate 26.9 548 50 1 2 1     # no ring, pageable  -> 6.7 GB/s
```
