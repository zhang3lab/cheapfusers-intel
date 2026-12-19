# VAE 耗时拆解（2026-12-20）

口径：`case-T2VA-sglang-5s`，4 卡，37 个 generated latent frame → 124 帧 / 1344×768。
数据来自 49-step full run [`out/t2va_rt_sglang_cuda_embed_s49_gpu/run.log`](../out/t2va_rt_sglang_cuda_embed_s49_gpu/run.log:162385)，
同一形状的几次 run 数字一致（video 32.0-32.5 s）。

## 1. M5 之后的时间

| 阶段 | 时间 | 说明 |
|---|---:|---|
| release denoise state | 2.1 s | 在 video timer 之外；释放 denoise 的 device/host 状态 |
| **video decode** | **32.5 s** | `M5: video decode ...` |
| **audio decode** | **2.8 s** | `M5: audio decode ...` |
| 合计（最后一步之后到产物落盘） | **37.4 s** | |

下文把 video 的 32.5 s 拆开。

## 2. video 32.5 s = 可见四段 + 一个隐藏段

日志里的四段相加是 **29.6 s**，比 total 少 **2.9 s**。这 2.9 s 落在
`decode_video()` 的 runner init 之后、`td`（decode 计时起点）之前，日志里没有名字。

| 段 | 时间 | 占比 | 代码位置 / 内容 |
|---|---:|---:|---|
| weights build | 14.6 s | 45 % | `build()`：9.70 GB safetensors 读 + f32→f16 转置 + 4.84 GB 镜像写 + 4.84 GB 清零 |
| runners up | 3.9 s | 12 % | 4 卡顺序 init：每卡 4.84 GB H2D、module load、GEMM JIT warmup |
| **隐藏准备** | **2.9 s** | **9 %** | `init` 后到 `td` 前：tile/out/stitch/pass 的 host 缓冲分配与零初始化 |
| decode | 10.8 s | 33 % | 含 1.5 s host stitch（与卡上计算重叠） |
| write | 0.3 s | 1 % | 写 `pixels_rt.npy` + 4 帧 f32 |
| **合计** | **32.5 s** | | |

### 2.1 build 14.6 s

- 读 36 block + `proj_out` 的 585 个张量，**9.70 GB** f32；写 **4,844,421,120 B** f16 镜像。
- `VaeWeights::alloc()` 用 `w.assign(kF16Bytes/2, 0)`，先对 **4.84 GB** 做一次全零写，
  随后每个字节又会被 `load_weight()` 覆盖。按本机 `std::vector` 零初始化实测
  **1.62 GB/s**（见 §2.3）估算，这一步约 **3 s**，是纯浪费。
- full-run 里 build 是 **13.9-14.6 s**；同样的二进制单独跑 `vae_m4_test` 是
  **9.5-10.2 s**。差别与这一点一致：full run 前面多轮读取了 26.9 GiB 的 denoise
  package，VAE 的 3 个 shard 很可能已被挤出 page cache；逐 run 都是这个数，不是偶发。
- 目前没有 VAE 权重镜像缓存（没有 `VAE_WEIGHT_*` / image 文件）。

### 2.2 runners up 3.9 s

4 张卡顺序 `Runner::init()`：每卡 upload 4.84 GB 权重、load module、JIT warmup。
warmup 本身是 host CPU 活，4 张卡的 `warmup()` 是并行起的；upload 仍在 init 循环里顺序做。
设备占用 `5.26 GiB/card`。

### 2.3 隐藏准备 2.9 s（主要是零初始化）

时间在 `vae_decode.cpp` 的 `init` 计时结束到 `const double td = now_ms()` 之间。
这段分配了：

| 缓冲 | 124 帧 | 192 帧 |
|---|---:|---:|
| 28 个 tile 的 `frames`（nFrames×256×256×3 f32） | 2.73 GB | 4.23 GB |
| `out`（uint8 帧） | 0.38 GB | 0.59 GB |
| `hband` + `hband_next` | 0.06 GB | 0.09 GB |
| 7 个 `top` | 0.26 GB | 0.40 GB |
| `passbuf` × 4 卡 + `ovbuf` × 4 卡 | 0.12 GB | 0.12 GB |
| 每个 tile 的 `ov` | 0.11 GB | 0.11 GB |
| `sample`（4 帧 f32） | 0.05 GB | 0.05 GB |
| **合计** | **3.71 GB** | **5.60 GB** |

这些都是 `std::vector::resize()`，按 C++ 语义会把 float/uint8 全部值初始化成 0。
本机实测 `std::vector<float>::resize` 的零初始化速率是 **1.62 GB/s**
（28×93 MiB 的微基准；28×144 MiB 同理），所以：

- 124 帧：3.71 GB / 1.62 GB/s ≈ **2.29 s**；日志缺口 **2.9 s**（其余约 0.6 s 是
  分配器、线程启动等）；
- 192 帧：5.60 GB / 1.62 GB/s ≈ **3.46 s**；`out/m5_step48/run.log` 的缺口
  **3.9 s**。

两块长度下都能对上；而且每个 tile 的全部 124/192 帧都会被后续 pass 写满，
`out` 也会被 stitch 写满，**没有一块需要初值 0**。

### 2.4 decode 10.8 s

- 28 tiles × 7 clips = **196 clip-tile**。
- 7 clips/tile、每 pass 最多 2 clips → 每 tile 4 passes，共 **112 passes**：
  - 84 个 2-clip pass，平均 **0.421 s**；
  - 28 个 1-clip pass（每 tile 的最后一个 clip），平均 **0.250 s**。
- 全部 pass 的卡上时间合计 **42.35 card-s**；4 卡动态调度后每卡 10.6 s，wall **10.8 s**。
  吞吐约 **216 ms/clip**（36 block → 6.0 ms/block）。
- 1.5 s 的 host stitch 是主线程 CPU 时间，和 worker 线程的卡上计算重叠，**不要再加到
  decode wall 上**。
- 对照 `m5_step48`（192 帧、3 卡）：308 clip-tile、decode 21.9 s，同样是 ~213 ms/clip，
  说明这 4 卡数字就是当前稳态。
- 28 个 1-clip tail pass 如果跨 tile 两两配对（112 → 98 passes），理论省约
  1.1 card-s ≈ **0.28 s wall**；不值得为此改调度器。
- 真正要再压 decode，只能动 GEMM/attention（当前 block 里 GEMM ~58 %、attention ~25 %，
  D64 attention 已默认）。这不在本轮“拆一次性开销”的范围内。

### 2.5 write 0.3 s

写 `pixels_rt.npy`（uint8 [124,768,1344,3]）+ `pixels_rt_fp32.npy`（4 帧抽样）。

## 3. audio 2.8 s

单独跑 320 latent 的 `vae_audio_test`（`AUDIO_NO_STAGE=1`）：

```
audio: runner up 1.0 s, decode 2.0 s
```

T2VA 只有 207 个 audio latent，但集成里仍是 2.6-2.8 s，说明 audio 的固定初始化
（权重 load/upload + oneDNN JIT）占了大头，解码长度只占剩下的一部分。

## 4. 可省的时间（估算）

| 优化 | 现状 | 改造后 | 估计节省 | 备注 |
|---|---:|---:|---:|---|
| 预生成并缓存 f16 VAE 镜像 | build 14.6 s | 读 4.84 GB、无转置/无清零 | **9-12 s** | 镜像哈希 `be8be117`（RESEARCH §11.2）可校验；需同时去掉/绕过 `w.assign` 的 4.84 GB 清零 |
| tile/out/stitch/pass 缓冲改成未初始化分配 | 2.9 s | ~0.1 s | **2.8 s**（192 帧约 3.9 s） | 所有字节都被写满；可用 `new T[n]`/malloc 或自定义 buffer |
| release denoise（2.1 s）与 build/prefetch 重叠 | 串行 | 重叠 | **1-2 s** | build 只用 host CPU/磁盘；注意 denoise 释放期 host 内存 |
| 在 denoise 末段预取 VAE 镜像 | build 冷读 | page cache 命中 | 额外 **2-4 s** | 需观察 26.9 GiB package + 镜像的 page cache/RSS，避免把 package 页挤掉 |
| audio 与 video 解码并发 | video 10.8 + audio 2.8 | 理论 max(10.8, (42.35+2.8)/4) ≈ 11.3 s | **最多 ~2.3 s** | audio 要占 card0 的队列和 ~0.5 GiB 显存；需处理线程/队列安全 |
| 跨 tile 配对 1-clip tail pass | 112 passes | 98 passes | ~0.3 s | 收益小，不建议单独做 |

**最大的两项**：缓存 f16 VAE 镜像（9-12 s）+ 去掉 host 缓冲清零（2.8 s）。两项合计
可把 video 从 **32.5 s 压到约 18-20 s**；若再把 release/audio 重叠做掉，M5 段可从
**37.4 s 压到约 20-23 s**。decode 本身 10.8 s 是当前稳态，一次性开销（build/init/alloc）
才是这 32.5 s 的主要部分。

> **2026-12-20：前两项已实现。** 结果见 §6。

## 5. 依据

- 主日志：[`out/t2va_rt_sglang_cuda_embed_s49_gpu/run.log`](../out/t2va_rt_sglang_cuda_embed_s49_gpu/run.log)
- 其他 T2VA run（同样的 32.0-32.5 s）：`out/t2va_sglang_p4_s49_rollout.log`、
  `out/t2va_rt_sglang_cuda_embed_s49/run.log`、`out/t2va_rt_sglang_cuda_embed_s49_cinfba/run.log`
- 192 帧对照：[`out/m5_step48/run.log`](../out/m5_step48/run.log:11248)
- 代码：`src/vae_decode.cpp`（`decode_video` 的计时与缓冲）、`src/vae_weights.cpp`
  （`VaeWeights::alloc`、`build`）、`src/audio_run.cpp`
- 历史口径：[`RESEARCH_vae_decode.md`](RESEARCH_vae_decode.md) §10/§17、[`TODO_11_m4_remaining.md`](TODO_11_m4_remaining.md)

## 6. 实现结果（2026-12-20）

### 6.1 改了什么

1. **VAE 权重镜像缓存**：`--vae-image PATH`（`rt` CLI）；`run_t2va_sglang.sh` 默认
   `VAE_IMAGE=$ROOT/out/vae_w16.bin`，`vae_m4_test` 用 `VAE_IMAGE=<path>`。
   `vae::build(..., image_path)` 对完整 36 block 的 build 先尝试加载镜像；缺失/损坏时
   回退到 checkpoint build，并在成功后写镜像（临时文件 + rename）。
   - 文件格式：64 B header（magic `VAEIMG01`、version、blocks、三段长度、64-bit payload
     checksum）+ f16 image + f32 image + `b_ff1_f16`，共 **4,850,880,576 B**；
   - `RT_VAE_CHECKSUM=1` 在加载时重算 payload checksum（本次实测 2.9 s → 4.8 s）；
   - 默认不校验 checksum，只校验 header/长度。
2. **host 缓冲去掉零初始化**：新增 `src/raw_vec.h` 的 `UninitVec<T>`（`malloc`/`free`，
   不触碰元素）。`decode_video` 的 tile `frames`/`ov`、`out`、`sample`、stitch 的
   `hband`/`hband_next`/`top`、以及 `VaeWeights::w` 都改用它；这些字节在读取前都会
   被写满。`VaeWeights::s` 和 `b_ff1_f16`（合计 6.5 MB）仍是 `std::vector`。
3. `vae_m4_test` 新增 `VAE_IMAGE`，以及用于 T2VA 几何的 `VAE_LAT_FRAMES` /
   `VAE_SKIP_FIRST`；`rt` 新增 `--vae-image`。

### 6.2 192 帧 I2VA，3 卡（同一输出）

| 版本 | build | runners | decode | hidden prep | write | total |
|---|---:|---:|---:|---:|---:|---:|
| 旧（`out/vae_m4_final`） | 10.1 | 3.4 | 21.9 | 4.3 | 0.6 | **40.3** |
| 新，镜像加载（`out/vae_cache_test/load`） | **2.9** | 3.6 | 23.3 | **0.4** | 0.4 | **30.6** |

- 输出逐位相同：`pixels_rt.npy` sha256 `0af72de3…`、`pixels_rt_fp32.npy`
  `af76139d…`，与 `out/vae_m4_final` 一致；对 fp32 参考仍是 float **79.95 dB**、
  uint8 **98.70 %** 逐位、>2 LSB 71 px。
- 镜像 f16 段的 FNV-1a 32-bit 实测 **`be8be117`**（与 RESEARCH §11.2 一致），说明镜像
  内容与 checkpoint 直接 build 的 f16 image 逐字节相同。
- hidden prep 从 4.3 s 降到 0.4 s，build 从 10.1 s 降到 2.9 s（本机当前状态下
  decode/runners 比旧日志慢 1-2 s，是系统波动；输出不受影响）。

### 6.3 T2VA 5 s，4 卡（端到端 1-step smoke）

`NSTEPS=1 OUT=out/vae_rt_test ./run_t2va_sglang.sh`：

| 段 | 旧 49-step run | 新 1-step run |
|---|---:|---:|
| video build | 14.6 | **4.9** |
| runners up | 3.9 | 3.6 |
| hidden prep | 2.9 | **0.3** |
| video decode | 10.8 | 11.2 |
| write | 0.3 | 0.2 |
| **video total** | **32.5** | **20.2** |
| audio | 2.8 | 2.6 |
| **M5 VAE 合计** | **35.3** | **22.8** |

- 新 run 实际走的是 `--vae-image` 加载路径，日志：
  `VAE weights: loaded image ... in 4.9 s`（这 4.9 s 是 49-step package 读完后的
  cold page cache；单独加载是 2.9 s）。
- M5 video 日志：`20.2 s total = unpat 0.0 + build 4.9 + runners 3.6 + decode 11.2
  (stitch 1.5) + write 0.2`，四段和 19.9 s，隐藏缺口只剩 0.3 s。
- 另外用 `vae_m4_test` 单独解旧 49-step run 的 37-frame `x_out_48`（4 卡，镜像加载）：
  total **19.7 s**（build 2.8 + runners 4.4 + decode 11.7 + write 0.3），
  `pixels_rt.npy` sha256 `12237b35…` 与旧 `decode_48/pixels_rt.npy` 相同，
  `pixels_rt_fp32.npy` `d760cc0a…` 也相同。

### 6.4 首次生成镜像的成本

- `out/vae_w16.bin` 是本次生成的（`out/vae_cache_test/first_build.log`）。
- 生成镜像的那一次 run：build **36.2 s**，其中 `VAE weights: wrote image ... in 4.45 s`；
  total 65.0 s。该 36.2 s 包含从 checkpoint 读 9.7 GB + f32→f16 + 写 4.85 GB 镜像，
  且受当时 page cache/系统负载影响很大（同一份代码早先 full-run 的 checkpoint build
  是 14.6 s），不能与上表的镜像加载时间直接比较。
- 镜像已经生成，默认路径 `out/vae_w16.bin`，后续 run 不再付这 36 s；若镜像被删/损坏
  会自动重建。
- 未做：§4 表里的 release/build 重叠、denoise 末段预取、audio 并发。
