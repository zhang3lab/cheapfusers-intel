# `rt/` real input: the fl2va ladder in pure C++

Status (2026-12-14): **the full ladder runs** — all **49 steps** of the `case-I2VA` reference
track, on 3 × A750 with the real MiniMax-H3 checkpoint and the recorded fixtures, no torch
anywhere in the process. Every stage is verified against an independent numpy reference built
from the same checkpoint (`tools/real_ref.py`); every step is compared with the CUDA reference
ladder (`tools/ladder_table.py`, `tools/real_compare.py`).

The attention O write is RNE since 2026-12-14 (`TODO_10`); the ladder table below is the RNE
baseline `rt_ladder49_p3_rne`. The pre-RNE truncation ladder is kept at `rt_ladder49_p3` for A/B.

The intermittent wrong-row defect this file used to carry as an open mystery is **found and
fixed** (a missing barrier between two dependent dispatches in the output head, not a race with
the matmul and not spilling): see "Interlude: the last head chunk" below. `v` and `a_v` are
bitwise identical at P=1 and P=3.

49 steps of the ladder (0-48, `--nsteps 49`, 50 blocks, P=3, one process; 42 min 33 s in the
truncation baseline, 42 min 13 s in the RNE M1 run; the timing comparison against the CUDA reference run - 295 s/step, 238 min - is in
[`PERF_adaln_and_fetch.md`](PERF_adaln_and_fetch.md), "vs the CUDA reference ladder"):

| step | `v` relL2 | `v` cos | `a_v` relL2 | `x_out` relL2 | `a_x_out` relL2 | `x_out` predicted | anchors / Euler |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 3.096e-2 | 0.999521 | 1.202e-2 | 8.822e-5 | 9.266e-5 | 8.893e-5 | ok / ok |
| 4 | 2.951e-2 | 0.999566 | 1.482e-2 | 8.579e-5 | 1.326e-4 | 8.649e-5 | ok / ok |
| 8 | 2.797e-2 | 0.999609 | 1.433e-2 | 9.649e-5 | 1.458e-4 | 9.729e-5 | ok / ok |
| 12 | 2.150e-2 | 0.999769 | 1.695e-2 | 8.981e-5 | 1.966e-4 | 9.057e-5 | ok / ok |
| 16 | 1.843e-2 | 0.999830 | 1.455e-2 | 9.530e-5 | 1.986e-4 | 9.613e-5 | ok / ok |
| 20 | 1.307e-2 | 0.999915 | 1.328e-2 | 8.539e-5 | 2.184e-4 | 8.616e-5 | ok / ok |
| 24 | 1.227e-2 | 0.999925 | 1.119e-2 | 1.060e-4 | 2.286e-4 | 1.070e-4 | ok / ok |
| 28 | 1.141e-2 | 0.999935 | 9.726e-3 | 1.358e-4 | 2.535e-4 | 1.372e-4 | ok / ok |
| 32 | 1.074e-2 | 0.999942 | 1.045e-2 | 1.875e-4 | 3.602e-4 | 1.895e-4 | ok / ok |
| 36 | 9.757e-3 | 0.999952 | 8.727e-3 | 2.716e-4 | 4.166e-4 | 2.748e-4 | ok / ok |
| 40 | 9.282e-3 | 0.999957 | 1.156e-2 | 4.742e-4 | 7.833e-4 | 4.806e-4 | ok / ok |
| 44 | 9.204e-3 | 0.999958 | 1.189e-2 | 1.042e-3 | 1.121e-3 | 1.058e-3 | ok / ok |
| 48 | 1.253e-2 | 0.999922 | 2.459e-2 | 3.227e-3 | 2.575e-3 | 3.251e-3 | ok / ok |

**RNE baseline (2026-12-14, TODO_10).** The table above is from `rt_ladder49_p3_rne`:
196 `v/a_v/x_out/a_x_out` `.npy` files, sha256 manifest
`6fbeb0f9d5877d5d183830c0a66ba977713648a13b11b0adec58eae6b5826f14` (e.g. `v_0` `9aae1b21…`,
`x_out_48` `5c57c392…`). The pre-RNE truncation ladder is `rt_ladder49_p3` (manifest
`5e3074c41e4a72400aeed90055e6c82cb948160d3d195cf3e61923bd40017dcd`; `v_0` `7c25c6cf…`). The
strict `real_compare.py --tol-v 0.04` verdict changes from **49/49** (truncation) to **48/49**
(RNE, v step 2 = 4.192e-2); `x_out` / `a_x_out` / anchors / Euler remain pass. The controlled
attention-level A/B shows RNE is closer to fp64 and unbiased; details in TODO_10 §7.

`v`: median **1.24e-2** over the 49 steps, `cos` ≥ 0.9991, and it **falls** as the schedule
advances (4.2e-2 → 9.2e-3) because the sigma step shrinks, so the same bf16-level difference is a
smaller fraction of `v`. In the RNE baseline, anchors are pinned bitwise and the Euler update is
bit-exact (`relL2 == 0`) on **49/49** steps.

`x_out`: median 1.13e-4, but it **grows to 3.2e-3 by step 48** — and that is arithmetic, not
drift. `x_out = x_in + (1 - sigma_{k+1}/sigma_k)(1 - t_k)·v`, so with the reference's `x_in` its
error is *exactly* `(1 - ratio)(1 - t)·Δv`; the coefficient is 2.0e-3 at step 0 and **0.20** at
step 48 (this schedule only goes to `t = 0.8`, and `sigma_49 = 0`, so a fifth of `Δv` lands in the
last `x_out`). Measured `x_out` relL2 is **98.5-99.3 %** of that prediction at every step, so the
fixed 2e-4 band is only meaningful while the coefficient is small (steps 0-32 here).
`tools/ladder_table.py` now computes the prediction and judges `x_out` against
`max(band, predicted)`: **49/49** (and `tools/real_compare.py` does the same for `x_out` and
`a_x_out`; the velocity verdict at `--tol-v 0.04` is 48/49 in the RNE baseline, v step 2 = 4.192e-2
vs the truncation baseline's 49/49; `--tol-v` stays at its 2e-2 "wrong implementation" default
otherwise).
`a_v` median 1.20e-2, 47/49 inside the tool's 2e-2 (it is a 640x32 tensor, so its relL2 is the
noisiest of the four).

One-off costs for the RNE run: exponent scan 22.0 s, reservoir encode 26.8 s (1.08 GB/s),
prelude through the text stream 72.9 s, **AdaLN precompute 24.8 s** (50 layers x 98 timesteps ->
1.77 GiB of tables), checkpoint unmapped after it; then **48.4 s/step** median (min 48.3, max 103.5;
step 0 is 103.5 s because its fill has to fault in). The final M3 rerun of the same arithmetic was slower (57.1 min) because the
A2A `wait` phase grew; the per-layer compute phases were unchanged (TODO_10 §7).

Single-step view (step 0):

| quantity | value |
|---|---|
| `v_0` relL2 / cos | **3.12e-2** / 0.99951 |
| `a_v_0` relL2 / cos | 1.36e-2 / 0.99992 |
| `x_out_0` relL2 | **8.89e-5** |
| `a_x_out_0` relL2 | 1.05e-4 |
| per-block hidden-state std (blocks 0-4) | 77.98 / 247.94 / 264.42 / 272.68 / 282.77 |
| (reference, same blocks) | 77.36 / 247.46 / 264.09 / 272.41 / 282.57 |
| per-stage numpy check, block 0 | temb 7e-6, adaLN 5e-5, `proj_in` 1e-5, norm+adaLN 2e-4, QKV+QK+RoPE 2e-3, to_out 3e-4, FFN 4.5e-3 |
| per-stage numpy check, text stream | `context_embedder` 1e-5, refiner block 0 0.9e-2, block 1 1.2e-2, `text_emb` **1.1e-2** |

(These four are the default, AdaLN-precomputed path; `RT_ADALN_PRECOMP=0` gives 3.03e-2 /
8.9e-3 / 8.64e-5 / 6.9e-5 - the projection is f64 there and f32-accumulated on the card here,
which flips 21 of the 290,304 layer-0 modulation values by one bf16 ULP. See
[`PERF_adaln_and_fetch.md`](PERF_adaln_and_fetch.md).)

The remaining 3-4e-2 on `v` is accumulation: every block's hidden state now
tracks the reference to **< 1 %** (the table above), and every block stage is
pinned to ≤ 5e-3 by the numpy reference, so what is left is the bf16-level
difference between two independent implementations (bf16 attention vs torch
SDPA, one rounding per fused kernel vs one per op, the 12-bit weight stream)
amplified by 50 blocks. `x_out` is dominated by `x_in` (σ ≈ 1) and is already at
the reference's own reproducibility band.

## P=1 vs P=3

Both run. The packed sequence is padded to the next **128** rows (`S = 61,056` for the 61,039 real
rows) rather than to a power of two - see [`TODO_07_attn_tile_dispatch.md`](TODO_07_attn_tile_dispatch.md),
which also removed the padded attention dispatch (`S/32` K/V tiles and `S/64` Q panels are the real
rows now, and the 17 pad rows inside the last tile are handled by `attn_combine`'s `pad_keys`).
`RT_S_POW2=1` restores the old 65,536-row padding *and* its padded attention dispatch for A/B
(it is the pre-2026-12-11 behaviour; the outputs then differ from the default by `v` relL2
2.3e-3, `a_v` 9.9e-4 - the `pad_keys` 4497-vs-17 subtraction and the different segment
boundaries, not a change in what is computed).

Everything that is data — including the output heads — is **bitwise identical**
between one card and three: the text stream (`context_embedder` + both refiner blocks + `text_emb`),
the packed rows `h`, `norm1+adaLN`, the QKV GEMM + QK-norm + RoPE, the attention output `o`,
`to_out`, `norm2`, the FFN, the whole block output `x1`, and `v` / `a_v` — 0 differing values at
every stage, for 1 block and for 3 blocks, with the audio head on the host and on the GPU. The last
partial head chunk (112 video rows at P=1) used to be the one exception; that was a missing barrier,
not a chunking or spill defect (see "Interlude: the last head chunk" below). The P=3 numbers above
are unchanged by the fix — the head chunks there are 1007/1008 rows, and the race never reached
those (measured: 0 stale reads out of 40 at both sizes, vs 26/40 at 640 rows).

One caveat for P=1: it needs **15.4 GiB** of "fixed" device buffers at S = 61,056 (the planes are
56 heads x 3 x 15.6 MB, plus `qkv_`/`x_` for all 61,056 rows), i.e. twice the 8 GiB card, so the
driver spills to host memory and a 1-block step takes 12-14 s instead of 5.7 s. It is a correctness
cross-check, not a usable configuration.

## Determinism

Reruns are **byte-identical** at every stage (including with the AdaLN precompute, which is a
deterministic GEMM). Getting there needed one fix: the plain oneDNN
bf16 matmul for `context_embedder` was not reproducible run to run (its kernel choice depends on
buffer alignment, so a 1-ulp flip changed bf16 roundings on ~1 % of the values, which then showed
up in the text stream and in `v`). Routing that projection through the same 12-bit cinfba kernel
as the blocks made the whole pipeline deterministic; `rt/build/real_io_test` and the synthetic
P=1/P=3 bitwise check still pass. The 2026-12-14 RNE switch kept this: the final M3 ladder
reproduces the M1 RNE ladder byte-for-byte (196 files), the in-process `attn_combine` repeat
is 0/262,144 differing values, and the synthetic P=1 vs P=3 check is still bitwise identical
(22,020,096 values).

## Run

```bash
cd rt && source /opt/intel/oneapi/setvars.sh
make kernels && make -j                       # build/rt + build/real_io_test

# one denoise step of the ladder (step 0), 3 cards, full 50-block stack
./build/rt --real --cards 3 --resident 50 --blocks 50 --nsteps 1 --step 0 \
           --real-out /tmp/rt_real_s0

# the check
python3 tools/real_compare.py /tmp/rt_real_s0 \
    ../fixtures/h3/case-I2VA/denoise_steps_57_b50_cuda_ladder

# the whole ladder (49 steps, ~42 min in the RNE run: prelude 73 s + AdaLN 25 s + 49 x 48.4 s)
./build/rt --real --cards 3 --resident 50 --blocks 50 --nsteps 49 --step 0 \
           --real-out ../fixtures/h3/case-I2VA/rt_ladder49_p3_rne
python3 tools/ladder_table.py ../fixtures/h3/case-I2VA/rt_ladder49_p3_rne \
    ../fixtures/h3/case-I2VA/denoise_steps_57_b50_cuda_ladder

# the same comparison with the documented velocity band (3-4e-2 is bf16 accumulation;
# the RNE baseline's worst v is 4.192e-2 at step 2);
# x_out / a_x_out are judged against their (1-ratio)(1-t)*dv prediction, not a fixed band
python3 tools/real_compare.py --tol-v 0.04 ../fixtures/h3/case-I2VA/rt_ladder49_p3_rne \
    ../fixtures/h3/case-I2VA/denoise_steps_57_b50_cuda_ladder
# (this RNE baseline exits 1: v step 2 = 4.192e-2 > 0.04; the truncation baseline
#  ../fixtures/h3/case-I2VA/rt_ladder49_p3 still gives 49/49.  See TODO_10 §7.)
```

Flags: `--step K` / `--nsteps N` (a step is independent: its inputs are
`x_in_K.npy`, so a failure cannot corrupt the ladder), `--rollout` (self-feeding:
step 0 reads `x_in_0`, each later step uses the previous step's `x_out`; needed for
a new sample without a recorded ladder), `--blocks N` (first N blocks only, for
debugging), `--resident N` (encode only N layers — a smoke test), `--cache-gib`,
`--real-out`, `--case`, `--model`; M5 adds `--vae-decode` (and `--vae`,
`--audio-vae`, `--vae-ref`, `--audio-ref`).

### M5: decode the last denoise step in the same process

`--vae-decode` runs after the step loop, on the last step that actually ran.  The
denoise state (20.5 GiB of device buffers + the 26.9 GiB reservoir + the AdaLN
tables) is released first; the same three cards are then reused for the M4 video
and audio decode (`decode_video` builds the VAE weights once and shares them
across the cards).  Artifacts go under `<real-out>/decode_<step>/`:

```
pixels_rt.npy       uint8 [nFrames,H,W,3]    video (the fixture below: 192x768x1344)
pixels_rt_fp32.npy  f32   [4,H,W,3]          4 reference sample frames
audio_rt.npy        f32   [2,1,lat_frames*800]  stereo @ 32 kHz
```

The whole ladder plus decode, one process:

```bash
./build/rt --real --cards 3 --resident 50 --blocks 50 --nsteps 49 --step 0 \
           --vae-decode --real-out ../out/m5
# -> ../out/m5/decode_48/{pixels_rt.npy,pixels_rt_fp32.npy,audio_rt.npy}
```

A smoke test that skips the first 48 steps (the step loop and the decode path are
the same; the denoise prelude is still paid; note that the 1-slot AdaLN precompute
has a different GEMM shape than the 49-slot one, so this `x_out_48` is close to but
not bit-identical to the full-ladder latent -- use the full run for final
artifacts):

```bash
./build/rt --real --cards 3 --resident 50 --blocks 50 --nsteps 1 --step 48 \
           --vae-decode --real-out /tmp/m5_s48
```

The log lines to look for:

```
M5: decoding step 48 -> .../decode_48
M5: released denoise device/host state in 2.1 s
M5: video decode 42.1 s total = unpat 0.0 + build 13.2 + runners 2.8 + decode 21.9 (stitch 1.9) + write 0.3
M5: audio decode 2.8 s
M5: step 48 artifacts in .../decode_48 (...)
```

`decode` is the steady-state M4 number (the ≤25 s budget); `build` is the
one-time VAE weight build and `runners` the 3-card parallel H2D/warmup.  The audio
number includes its own runner init.  Optional `--vae-ref ../out/vae_ref` and
`--audio-ref ../out/vae_audio_ref` add the M4 float-PSNR / uint8-LSB / audio-SNR
lines to the log, but note that those reference files were decoded from the
**CUDA reference latent**; the rt ladder's `x_out_48` differs from it by ~0.3 %
(REAL_INPUT's ladder table), so the M5 numbers are informational, not the M4
acceptance.  For a reference decoded from the same latent, use an M4 run on that
latent.  Observed on the existing full ladder: `rt_ladder49_p3/x_out_48.npy`
decoded with the same code gives **56.10 dB** pixels / **44.39 dB** audio vs the
M4 reference; that is the ~0.32 % denoise-latent difference, not a VAE regression
(same latent through `vae_m4_test` and `--vae-decode` is bit-identical).

`rt/tools/mux_mp4.py` turns a decode directory into an mp4 with ffmpeg (ffmpeg is
not part of the runtime: the script uses `ffmpeg` from `PATH`, or the static binary
shipped by `imageio-ffmpeg` in `.venv-xpu` if the system one is missing; `--dry-run`
checks the inputs without encoding):

```bash
../.venv-xpu/bin/python tools/mux_mp4.py ../out/m5/decode_48 ../out/m5/decode_48/video.mp4

# If ffmpeg is missing: on a normal Ubuntu box `sudo apt-get install -y ffmpeg`;
# in this rootless container the static-binary wheel is enough:
#   ../.venv-xpu/bin/python -m pip install imageio-ffmpeg
```

Diagnostics: `RT_ADALN_PRECOMP=0` keeps the AdaLN projection on the CPU (the default
precomputes the whole schedule's tables on the card once, before the step loop; the CPU path
exists for A/B and is bit-identical to the numbers below). `RT_KEEP_CKPT_CACHE=1` keeps the
checkpoint mapped and cached (by default it is unmapped once the AdaLN precompute is done), and
`RT_SLOW_EXIT=1` runs the explicit device teardown instead of the fast exit (see the last open
item), and `RT_S_POW2=1` restores the old power-of-two padding of the packed sequence (65,536
instead of 61,056 rows) for A/B against pre-2026-12-11 artifacts. The attention zebins in
`build/den` are the **2026-12-11** ones (`phasecode` retired, explicit `tile mod n`); the
pre-fix binaries are kept in `build/den_2026-12-08_backup/` and would still work for any
segment length <= 1024 (the runtime keeps passing a covering tile mask for that case). The
`whole`/`chain` schemes are refused in the real path because they cannot subtract padded
keys (TODO_07_attn_tile_dispatch.md §9).
`RT_DUMP_REAL=<dir>` writes the stage dumps `tools/real_ref.py`
reads, `RT_DUMP_ROW=<packed row>` picks the row block (default 3583 = the first
generated video row), `RT_BLOCK_STATS=1` writes the per-block checksums, and
`RT_TRACE=1` logs per-op timings. `RT_AUDIO_HEAD_GPU=1` computes the audio head on
the card instead of the host, and `RT_HEAD_NORM_BARRIER=0` removes the head-norm
barrier: both arms of that flag differ only by the bug in the interlude.

The P=1 vs P=3 bitwise property is the cheapest check of all of this
(`--cards 1` vs `--cards 3`, 1 block is enough, then compare `v_0.npy` and
`a_v_0.npy`); it is what localised the last head chunk.

## SGLang T2VA cookbook case (P=4, 49 updates)

The SGLang MiniMax-H3 cookbook T2VA request is a new input shape for rt: a plain
26-token prompt, no keyframe (`n_cond = 0`), 5 s -> **124 frames**, 37 video
latents and 207 audio latents. The request was run with
`num_inference_steps=49`, i.e. **49 denoising updates over 50 sigma points** under
the current SGLang `minimax_h3_time_shift_sigmas` contract. SGLang also draws the
video and audio initial noise from **independent** CPU generators, both seeded
1101; the fixture records that convention. The case and its files are described
in [`../fixtures/h3/case-T2VA-sglang-5s/README.md`](../fixtures/h3/case-T2VA-sglang-5s/README.md).

Two rt changes were needed:

* `--rollout` — the real path normally reads `x_in_k` / `a_x_in_k` from the
  ladder for every step (each step is independent, which is what makes the I2VA
  ladder checks possible). A new sample has only `x_in_0`; with `--rollout` step
  0 loads it and each later step uses the previous step's `x_out`. The recorded
  reference ladder is not required.
* runtime VAE geometry — the video decoder now takes `lat_frames` (any `5n+2`)
  and skips a leading conditioning frame only when `n_cond > 0`; the audio VAE
  takes `audio_latents` (207 here, `latents * 800` samples). The I2VA defaults
  are unchanged.

```bash
cd rt && source /opt/intel/oneapi/setvars.sh
./build/rt --real --cards 4 \
  --case ../fixtures/h3/case-T2VA-sglang-5s \
  --steps-dir ../fixtures/h3/case-T2VA-sglang-5s/denoise_steps_37_b50 \
  --resident 50 --blocks 50 --nsteps 49 --step 0 --rollout --vae-decode \
  --real-out ../out/t2va_sglang_p4_s49_rollout
# or: rt/run_t2va_sglang.sh
```

Four A750s, S = 37,736 padded to 37,760, 50 resident layers, cache hit 16.5%:

| stage | time |
|---|---:|
| checkpoint load + prelude | 80.6 s |
| AdaLN precompute (97 timesteps x 50 layers) | 23.8 s |
| denoise, step 0 (cold reservoir) | 82.5 s |
| denoise, steps 1-48 (median) | 19.1 s each (sum 1000.0 s) |
| video VAE (build 13.9 + decode 10.9) | 32.0 s |
| audio VAE | 2.8 s |
| **end-to-end** | **1146.3 s** |

Output: `decode_48/pixels_rt.npy` uint8 `[124,768,1344,3]`,
`audio_rt.npy` f32 `[2,1,165600]`; `rt/tools/mux_mp4.py` produces a 124-frame
24 fps 1344x768 H.264 + 32 kHz stereo AAC MP4 (5.167 s video, 5.152 s audio).
The first step is 82.5 s because the reservoir pages are cold; the steady state
is 19.1 s/step.

### Validation and the reference caveat

* rt's text stream for the 26-token prompt matches the independent numpy
  reference: final `text_emb` relL2 **7.27e-3**.
* A one-block diffusers run of this exact case matches rt's one-block `v_0` at
  relL2 **1.26e-2**; a two-block run matches at **5.15e-3**.
* The current binary still matches the trusted official **T2VA-72** one-step
  reference at `v` relL2 **2.02e-2** (a_v 1.39e-2) and the official **I2VA**
  reference at **3.10e-2** (a_v 1.20e-2). P=3 and P=4 are bitwise identical on
  this case (P=4 head split 14/14/14/14).
* The fixture generator's **50-block reference is not a gold standard**:
  `fixtures/h3/tools/run_denoise_steps.py --selfcheck --max-blocks 50` compares
  its custom sharded 50-block path against the diffusers block forward; blocks
  0-42 are bit-exact, block 43 diverges (relL2 **0.796**), and blocks 44-49 stay
  at relL2 ~1.0. The `v_0` shipped in `denoise_steps_37_b50/` is therefore only
  a one-step sharded-reference artifact; the 49-step trajectory here is rt's own
  `--rollout` and is not checked against a 50-block reference ladder.

## What "real input" means here

The input of one step is exactly what the reference recorder stored:

| fixture | row block | how rt consumes it |
|---|---|---|
| `prompt_embeds_vision_bfloat16.npz` (1935×5120) | text `[0, 1935)` | `context_embedder` + 2 `token_refiner` blocks → `text_emb` |
| `x_in_<k>.npy` (58464×96) | anchors `[1935, 2943)` + video `[3583, 61039)` | `proj_in` (+ bias) → packed rows |
| `a_x_in_<k>.npy` (640×32) | audio `[2943, 3583)` | `audio_proj_in` (+ bias) |
| `token_tags.npy` | all | row → AdaLN table row (`timestep_index*3 + tag`) |
| `position_ids.npy` | all | 3-axis RoPE cos/sin (96 dims) |
| `schedule.npz` | — | the two sigma/timestep schedules |

The keyframe anchor rows are *already* noised at t = 0.999 inside `x_in_0`
(they are pinned for every step), so rt never re-noises them: `keyframe_latent.npz`
is not needed, and the anchor rows are copied through the scheduler untouched.
`v_k` / `a_v_k` / `x_out_k` are written as float32 `.npy`, the dtype the
reference records.

## The three things the old harness could not do

### 1. S = 61,039 is not a multiple of 32 — attention runs on 61,056 rows

61,039 rows = 1907.47 32-row tiles, and the kernel's dispatch is one workgroup per
64-row Q panel, so the packed sequence is padded to the next 128 rows: **61,056 = 1908
tiles = 954 panels**, i.e. 17 padded rows. (It used to be padded to the next power of two,
65,536 rows = 4,497 padded rows, because the kernel wrapped its tile counter with a
10-bit `phasecode` mask; the 2026-12-11 kernel retires that field and wraps with an
explicit `tile mod n`, and it is the *host* that passes a covering mask, so 1908 = 4x477
works. `RT_S_POW2=1` restores the old padding - TODO_07_attn_tile_dispatch.md.)

Padding must not enter the softmax. The padded rows get **K = 0 and V = 0**:

* the numerator is exact, because `exp2(score - m) * 0 = 0`;
* every padded key adds `exp2(0 - m_j) = 2^-m_j` to that segment's raw
  denominator `den_j`, and `attn_combine` scales it by `α_j = 2^(m_j - M)`, so the
  total padded contribution is `pad * 2^-M` in *every* row — one subtraction
  (`attn_combine`'s `pad_keys` argument, still exact fp32). With the 17-row padding that
  term is small but not negligible (the padded keys have score exactly 0, so each adds
  `2^-M`, and `M` is often negative), which is why `whole`/`chain` — which have no such
  argument — are refused in the real path (TODO_07 §9).

`den` is the raw denominator the split partials export (TODO_02), which is what
makes the correction a single term. The planes are global rows: card 2 owns the
padded tail.

### 2. Real weights: the checkpoint in host DRAM, 12-bit, per-tensor exponent base

The 50 blocks are streamed from host DRAM as cinfba scheme-B streams (1.5 B/value,
578 MB per block: `to_q|to_k|to_v`, `to_out`, `ff.up|gate`, `ff.down`) —
**28.9 GiB**, so all 50 layers stay resident. Per card, each layer is fetched from
the pinned staging ring while the previous layer computes.

The 12-bit code stores `sign + E>>1-window(3b) + E&1 + mantissa(7b)`, i.e. it is
lossless for bf16 values whose `E>>1` stays inside an 8-wide window. Real weights
span `E>>1 ∈ [45, 65]` (a factor of 2^20), so a single `H` cannot hold them:

* `RealWeights::scan_hrep` scans all five tensors of all 50 blocks once
  (~15 s, cached in `hrep.txt`) and picks `H = max(min_pair, max_pair - 7)` per
  tensor type — i.e. it protects the *large* values;
* `to_q/k/v` → H=58, `to_out` → 57, `ff up` → 58, `ff down` → 58;
* the kernel gets it through the strategy token (`ch<N>`), which is per
  primitive, so no environment variable is involved (`cinfba_token(K,N,h)`);
* `real_encode_block` counts every clamped value: 0 large values, 0.14 % of the
  1.29 G values are *small* weights below `2^(H-127)` (≤ 4.9e-4 absolute) — the
  numpy stage check confirms the GEMM effect is ~1e-3;
* the encoder self-checks itself (`decodeRecord` round trip over sampled records
  plus a synthetic round trip) and refuses to run if a record does not decode
  back to the checkpoint value.

### 3. AdaLN, the heads and the scheduler are host code

The AdaLN projection is a *matrix-vector* product: one output row per
(timestep, modality) pair, ≤ 4 timesteps per step (target video, target audio,
visual condition, audio condition). `real_build_tables` computes
all 50 blocks' six modulation tables on the CPU once per step (~12 s, fp32
accumulate over the checkpoint mmap) and the card uploads one 1.16 MB table
before each block. That is both faster than streaming the 390 MB projection
through PCIe and removes a small-M GEMM, whose first output row the cinfba
kernel does not write.

**Update (2026-12-17, `TODO_12`).** The default path now precomputes the whole
schedule's tables with one GPU GEMM per layer and stores them as **bf16
pre-fold**: T2VA's 97 distinct timesteps take 0.87 GiB (was 1.75 GiB f32; I2VA
98 slots 0.88 GiB, was 1.77 GiB).  `real_adaln_assemble` converts/picks the
step's rows and folds the p=1/4 norm weights into the f32 `[layers][6][12][d]`
table the card uploads; this is bitwise identical to the old f32 cache (49/49
steps, all four output tensors).  The optional `RT_ADALN_CINFBA=1` path encodes
the same bf16 cache as cinfba-12 linear records (about 0.66 GiB) and decodes only
the active rows per step; see `../research/adaln_cinfba/` and `TODO_12`.

`norm_out.linear` is folded into the same pass (`ntab`), and the Euler update
(`real_schedule_step`) is the reference's `blend` form: `x0 = x + (1-t)·v`,
`x_next = r·x + (1-r)·x0` with `r = σ_next/σ`, all float32, anchors copied.

## Files

```
src/real_io.{h,cpp}     .npy / .npz (zip+deflate) / safetensors readers, f32 .npy writer
src/real.{h,cpp}        checkpoint + fixtures + host math (temb, tables, scheduler, encoder)
src/real_card.cpp       the device side: pack the step, the block loop, the heads, the refiner
src/real_main.cpp       orchestration + the step loop + .npy output
test/real_io_test.cpp   the readers against numpy-written files (crc32 of the payloads)
test/head_norm_race.cpp are two dependent dispatches in one command list ordered? (no; see the
                        interlude) - rows 64/112/448/640 lose the dependency, 1024+ do not
test/adaln_gemm.cpp     the batched AdaLN projection as one GPU GEMM (PERF_adaln_and_fetch.md)
test/pin_ring_rate.cpp  what limits the pinned weight ring (it is the box, not the copy)
tools/real_ref.py       stage-by-stage fp64/fp32 numpy reference for one block of real data
tools/real_compare.py   compare an output tree with a reference ladder
tools/ladder_table.py   per-step summary of a ladder run against the reference ladder
```

## Interlude: the last head chunk (was "chasing a one-row flake") — found and fixed

Two runs of the *same* binary differed in exactly one audio row of `a_v` (32 values,
`max|d| = 2.07` on `|a_v| ~ 0.88`) while `v` and every video row stayed bitwise identical, and at
P=1 the last *partial* chunk of the video head was wrong too (112 of 58,464 rows). The follow-up
experiments chased the plain oneDNN matmul and came up empty:

| experiment | sample | result |
|---|---|---|
| `test/plain_gemm_race` mode 0 (host-uploaded A, N=32) | 100 GEMMs | 0 wrong rows |
| mode 1 (bf16 -> f32 kernel writes A before every GEMM, the real sequence) | 450 GEMMs, 3 procs | 0 |
| mode 2 (the video head's M=2048,N=96 GEMM run first) | 360 GEMMs, 3 procs | 0 |
| mode 3 (an 8 GiB dummy device buffer touched first: the spilling regime) | 60 GEMMs | 0 |
| partial-M shapes M=112/113/640/911, N=96 | 240 GEMMs | 0 |
| real path, 1 block, GPU audio head | 8 runs | all bitwise identical |
| real path, 50 blocks, GPU audio head | 4 runs | all bitwise identical |

The GEMM was innocent, and so was spilling. Reproducing the P=1 tail chunk deterministically
(`--cards 1 --blocks 1 --step 0`) gave the signature away: the 112 output rows were an *exact
bitwise copy of the previous chunk's first 112 rows*. Handing that chunk a fresh, never-written
destination buffer did not change it, so the output was not lost — the **input** was stale. A debug
read of the two head staging buffers after `norm_out()` showed `proj_c` bit-identical to the
previous chunk's while `o_tok_` *was* fresh: the cast read `o_tok_` before the norm had written it.

`real_heads()` builds the head input with two dispatches on one command list,

```
rms_ada_rows : x[rows][d] bf16 -> o_tok_[rows][d] bf16
bf16_to_f32  : o_tok_[rows][d]    -> proj_c[rows][d] f32      <- reads the line above
```

and on this driver two dispatches in one list are **not ordered against each other** (README,
"Level Zero details"; this is the same effect that corrupted the 4-segment attention). It only hurts
when the producer grid fits in one wave: `rows = 112` is one work-group per row, so the whole norm
grid is resident at once and the cast work-groups start *together with* it and convert the previous
rows. `test/head_norm_race` measures exactly that, 20 iterations per row count, each with a fresh
input:

| rows | 64 | 112 | 448 | 640 | 1024 | 2048 |
|---|---|---|---|---|---|---|
| stale reads, no barrier | 20/20 | 20/20 | 19/20 | **14/20** | 0/20 | 0/20 |
| stale reads, `dev_barrier` between the two | 0 | 0 | 0 | 0 | 0 | 0 |

That table is the whole story: 112 rows is always wrong (the P=1 tail chunk); 640 rows — the audio
head — is squarely in the danger zone, which is the intermittent one-row `a_v` flake; from 1024 rows
up the cast only overlaps the norm's tail, where it reads rows that were written long before, and
the defect disappears. The full pipeline hides most of it because the timing there differs from the
isolated loop, which is why the flake was ~1 run in 20 and never reproduced on demand.

`plain_gemm_race` could not have found it: its producer kernel re-converts an *unchanged* bf16
buffer, so a stale read converts the same bytes and the race is invisible. The missing dependency
was one stage upstream of the matmul.

**Fix:** `dev_barrier(*card)` between the two launches in `CardRun::real_heads()`
(`RT_HEAD_NORM_BARRIER=0` restores the racy order for A/B measurement only). Nothing else changes:
P=1 and P=3 are now bitwise identical for `v` *and* `a_v`, with the audio head on the host
(`2.07e-4` apart from the GPU arm, as before) and on the GPU (bitwise equal to P=3). The general
rule is now written next to `launch()` in `l0.h`: a dependency between two kernels means either one
list per kernel (`submit_wait`) or an explicit barrier. The barrier is no slower than the dependency
it enforces (the two kernels were only ever meant to run in that order), but with no barrier the
damage depends on the grid size, so one dependency per command list stays the safe default.

## Known open items

* ~~an intermittent **exit-time** crash / hang~~: **root-caused, and it is not the runtime.**
  2026-12-10, 19:17: the box hit `rcu_preempt detected stalls` on every CPU and had to be
  **power-cycled**. The previous boot's kernel log (`journalctl -k -b -1`) shows the chain:
  * **trigger**: an `xpu-smi` process (pid 477253, still `R`) spinning inside the **`xe` driver**,
    ```
    RIP: dma_resv_iter_walk_unlocked+0x4e
      dma_resv_iter_first_unlocked <- dma_resv_test_signaled <- bo_meminfo <- show_meminfo [xe]
      <- xe_drm_client_fdinfo <- drm_show_fdinfo <- seq_show <- seq_read <- vfs_read
    ```
    i.e. `xpu-smi` was reading `/proc/<pid>/fdinfo/*` (how it collects per-process GPU memory) and
    the kernel looped there with `rcu_read_lock()` held, so **no RCU grace period could complete**;
  * **victims**, all later `rcu_barrier`/`synchronize_rcu` callers: our exiting `rt`
    (`do_exit -> __fput(/dev/nvidia-uvm) -> uvm_va_space_destroy -> uvm_pmm_gpu_deinit ->
    kmem_cache_destroy -> rcu_barrier`, blocked in `D` for hours, unkillable) and `systemd`
    itself, which is what made the machine unusable;
  * **aggravating conditions**: the box was already memory-starved - at 18:15 the OOM killer
    killed an earlier `rt` (`anon-rss 24.0 GiB`, **`pgtables:191092kB`**), after which the NVRM
    driver began failing with `NV_ERR_NO_MEMORY`, and `delayed_fput` was hogging the workqueue
    (`workqueue: delayed_fput hogged CPU for >10000us 131 times`).

  So the teardown was never broken: our process was simply the first thing to exit through an
  RCU barrier afterwards (the NVIDIA UVM fd is not ours - `rt` links no CUDA). What the runtime
  does about its contribution anyway:
  * **the explicit teardown is skipped by default**: `run_real()` writes and flushes the outputs
    and calls `std::_Exit(0)`, so the 250+ `zeMemFree` calls and the `zeContextDestroy` never run
    (the kernel releases the process the way it does for any killed process). The old sequence is
    behind `RT_SLOW_EXIT=1`, now logged stage by stage so a future hang names its call;
  * **the checkpoint is unmapped as soon as the AdaLN precompute is done** (`w.release_shards()`,
    61.7 GiB / 14 shards) instead of at exit: that mapping was ~124 MB of page tables, and the
    process now reaches `do_exit` with **VmPTE 6.7 MB** instead of 191 MB (both numbers are now
    printed at exit) - the OOM-kill above is exactly why that matters;
  * **a startup guard** refuses to allocate the reservoir when `MemAvailable` is within 4 GiB of
    it, instead of being OOM-killed mid-run.

  **Operational rule**: do not run `xpu-smi` (or any fdinfo-reading GPU monitor) while `rt` runs,
  and do not co-run a tens-of-GiB memory benchmark with a real run. Both were true on 2026-12-10
  and both are avoidable.
* `--real` fetch bandwidth: the pinned ring producer measures 0.34 GB/s in the **first** step and
  **9.5 GB/s after that** (548 MB per layer in 56 ms, with 1.3 ms of producer wait).  The first
  step pays for RAM over-subscription (the 26.9 GiB reservoir being swapped while the 66 GB
  checkpoint page cache is hot), which is a cold-start fix, not a bandwidth one:
  see [`PERF_adaln_and_fetch.md`](PERF_adaln_and_fetch.md), together with the measured case for
  precomputing the AdaLN tables on the GPU before the denoise loop (2.2 s/step of host work and
  26 GiB/step of checkpoint reads, replaced by one ~8 s pass).

## Bugs found while building this (all fixed)

An asynchronous-DMA lifetime bug: it only appears when a host vector is used as a
`copy_h2d` source and freed before `submit_wait`, and it made the token refiner's
row-index table read recycled heap memory (about 5 % of the text rows then used a
zero AdaLN row and came out zero).

**Recurrence fixed 2026-12-28 (15 s target determinism):** `CardRun::real_init`
still destroyed the host staging vectors `idc`/`ids`/`zeros` at the end of the
`if (c == 0)` block before the enclosing `submit_wait`, so the H2D of
`idrope_c`/`idrope_s`/`ref_idx` could read recycled heap.  The text refiner's
`qk_norm_rope_rn` then produced nondeterministic row-0 text QKV (sometimes
garbage/NaN), which propagated through refiner attention and the main attention
to all target/audio rows.  Keeping the staging vectors alive until
`submit_wait` (function scope) fixed it: two independent 1-step 15 s runs now
have bit-identical `v_0`, `x_out_0`, `a_v_0` and `a_x_out_0` (2026-12-28).
The fixed binary still reproduces the saved T2VA 5 s legacy/canonical-media and
I2VA canonical-media step-0 arrays bit-identically, so those earlier outputs were
not affected by this instance.  The same 1-step with `RT_QKV_HIST=1` (which
used to make the failure deterministic) is now finite and bit-identical to the
plain run.  This is the same class as the earlier ref_idx incident above.

And the one in the interlude above: two dependent kernel dispatches in one command
list, which this driver does not order for a one-wave grid. It cost a 112-row P=1
head chunk (always) and one `a_v` row (1 run in 20), and it was invisible to the
plain-GEMM reproducer because the dependency was upstream of the matmul.

## Bugs this work found in the existing harness

The synthetic runtime only ever compared rt against rt, so a few real bugs had
survived (all fixed here; the synthetic numbers change, the P=1/P=3 bitwise
property does not):

1. **The H3-block layer swapped its output buffer.** `layer()` ended with
   `std::swap(x_, y_)`, which is right for the old `out_proj → ffn` path but wrong
   for the block path: the residual stays in `x_`, so the swap fed the *next*
   layer the previous attention output and made `download_output()` read the wrong
   buffer. The real path has its own loop; the synthetic path now only swaps on
   the classic path.
2. **`silu_mul_b` was launched with the 8-wide kernel's grid**, so the bf16 FFN
   only computed 1/8 of every row (`silu_mul` is 8 values per work item,
   `silu_mul_b` is one).
3. **`real_adaln_tables` indexed the per-layer bias with the timestep offset**, so
   every timestep after the first read the next layer's bias (and ran off the end
   of a single layer's bias vector).
4. The AdaLN/norm_out tables' row stride was `T*3`/`T` while the buffers are
   `[9][d]`, so table rows overwrote each other.
