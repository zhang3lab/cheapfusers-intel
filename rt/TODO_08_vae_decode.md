# TODO 08 — real-input VAE decode (video + audio), in the runtime

**一句话**：`x_out_48` 现在只是 latents（视频 57,456 行 × 96 + 音频 640 行 × 32）。要把它们变成
像素和波形，还得跑视频 VAE 的 decode 和音频 VAE 的 vocoder；这两段目前**只有 Python 参考实现**
（`/mnt/dache/models/MiniMax-H3/FL2VA/{video_vae,audio_vae}`），`rt` 里一点都没有。本文档是把它
搬进 `rt` 的计划，附带从 checkpoint 和参考代码里**实测**出来的尺寸、代价和三个可选方案。

前置：49 步梯子已经跑通（`REAL_INPUT.md`，48.5 s/step，42m33s 全程），所以这是整条 pipeline
里**最后一段还在 Python 的东西**。

> **2026-12-14 更新**：M4 §4 性能收尾（decode 21.9-22.0 s）与 M5（`--vae-decode` 接进 `run_real`）
> 都已完成；见 [`TODO_11_m4_remaining.md`](TODO_11_m4_remaining.md) §4/§6 和
> [`REAL_INPUT.md`](REAL_INPUT.md) 的 M5 节。

---

> ## ⚠ 2026-12-11 核查修订（详见 [`RESEARCH_vae_decode.md`](RESEARCH_vae_decode.md)）
>
> 本文 §1/§2/§3 的若干"实测"与源码/真机复测不符，**以下表为准**，正文保留作对照：
>
> | 本文原说法 | 核查后 |
> |---|---|
> | `causal_decoder` 默认 True → block-causal mask | `source/config.json` 写死 **`causal_decoder: false`** → **非因果全注意力、无 mask**（§6.4 的 block-causal kernel 不需要了） |
> | LayerNorm affine、无 QK-norm、GELU | **RMSNorm(affine) + QK-RMSNorm(无 affine) + 残差 scale1/scale2 + SwiGLU(silu)** |
> | 输出 `(228,1344,768)` = 8 s @ 28.5 fps | **`(192,768,1344)` = 8 s @ 24 fps**（57 latents，H=768/W=1344；594 MB uint8） |
> | 音频 `640×800 = 512000` 样本 = 16 s mono | **stereo 2×256000 = 8 s**（640 行 = 2 声道 × 320 latents，40 latents/s） |
> | 1344×768 上 6×3 = 18 块 | **7×4 = 28 块**（`_split_tiles` 为覆盖 1344 会加列；重叠 80/80/80/80/64/64 × 96/80/80） |
> | decode 是权重流式带宽主导 | **权重 4.51 GiB 可常驻 8 GiB 卡，decode 是 compute-bound**（~2.8e15 FLOP，3 卡约 18-20 s），不需要 `PinnedStage` 流式 |
> | 方案 B（时间不切）比参考更精确 | 参考**永远**按 5+2 latent 切时间；B 是另一种近似。**A ≈ B 的 FLOPs，E 更贵（8.9e15）且不等价** → 选 **A：照抄参考几何** |
> | 先做 bf16，12-bit cinfba 是后手 | 视频：**fp16 整片 78.70 dB / bf16 60.64 dB**（bf16 有 19.6 万像素差 >2 LSB）；**f16 GEMM 已定**：`run_plain` 加 dtype=2，A750 实测 45-79 TF/s（与 bf16 同速），权重 plain f16 常驻 4.83 GB；attention 保持 bf16 即可（78.8 dB）。音频：**必须 fp32**（fp16 46 dB、bf16 30 dB，且 Arc 的 fp16 长卷积实测有实现 bug） |
> | 验收"逐位或 ≤1 ULP" | 不同实现的 op 顺序不同，**≤1 LSB（8-bit）+ PSNR/SNR 带**才是可测门槛（视频 ≥76 dB、音频 ≥60 dB）；"同一二进制两次逐位相同"**已能做到**（2026-12-13：根因是队列缺 `IN_ORDER` + oneDNN 重排面板，修复后整片 5/5 逐位相同，见 RESEARCH §16.10），已写进门槛 |
>
> **输入 fixture 注意**：解码必须用 `denoise_steps_57_b50_cuda_ladder/x_out_48.npy`（或 rt 自己的 `rt_ladder49_p3`，
> 两者 std≈1.03）；`denoise_steps_57_b50/x_out_48.npy` 是被 `ANCHOR_CORRUPTION.md` 记录的坏梯子（std 3.38），
> 用它解出来是接近全黑的画面。
>
> **f16 权重加载器（2026-12-12 定）**：镜像 = 36 block × 128 MiB + `proj_out` 12 MiB = **4620 MiB（4.5117 GiB）**，
> f16 `[K,N]` 行主序（`ab`），配一份 5.04 MiB 的 f32 段（norm/scale/bias/register/proj_in）；
> `post_quant_conv` 折叠进 `proj_in`。加载时转置（`ab` 比原样 `ba` 快，w2 上快 54%）。详见 RESEARCH §10。
>
> **进度**：M0 参考（fp32，整片）已产出；**M1 已完成**（`src/vae_weights.cpp` + `test/vae_m1_test.cpp`，
> h0 rel 2.3e-7 / cos/sin 6e-8 / tokenizer 逐位；整片权重加载 8.67 s，镜像 FNV `be8be117`），见 RESEARCH §11。
> **M2 已完成**（`kernels/vae.cl` 7 个 kernel + `test/vae_block_test.cpp`；block 0/17/35 的 h_out 分别
> 7.6e-5 / 2.3e-4 / 5.9e-5），见 RESEARCH §12。**注意**：A750 单次 device 分配上限 3.5-4.0 GiB，
> 4.84 GB 的权重镜像要按 128 MiB 分块传。
> **M3 已完成**（RESEARCH §14：36 层 + norm_out + proj_out，一个 tile clip 的像素 **92.3 dB**、raw relL2 6.9e-5；
> 抓到一个 layer_norm 少 barrier 的 bug，修完从 59.9 dB 跳到 92.3 dB。单 clip 14.4 s，其中 12.9 s 是朴素 attention）。
> **attention 定了**（RESEARCH §13）：去噪侧的 `prod_whole` 是 D128/bf16 手写 kernel，VAE 的 64 维 head 补零到 128
> 后原样复用——实测 0.87 ms/block / 3.4 s/card（朴素 kernel 是 359 ms/block，只留作 oracle）。
> **M4-A 已完成**（RESEARCH §15：attention 换装后 1.49 s/clip、81.98 dB）。
> **M4-B 已完成**（RESEARCH §17）：整片 28 tile × 11 clip + 卡上时间 blend + host 空间 stitch，
> `src/vae_decode.{h,cpp}` + `test/vae_m4_test.cpp`；**3 卡 decode 33.9 s / 总 47.1 s，对 fp32 参考
> float 79.93 dB、uint8 98.70 % 逐位相同、>2 LSB 68 px**（1 卡 decode 92.2 s）。稳态 8.2 ms/block：
> GEMM 58 % / attention 25 % / kernel 11 %。**M4 还剩**：音频 fp32 DAC（M4-C，本文 §1.2 的 BigVGAN，
> 只有 `dec_in_proj`+decoder，没有 attention）、速度（M4-D，目标 decode ≤25 s，清单在 RESEARCH §17.4）。
> 注意 M4-B 实测修正了 §5 的一条门槛：**"8-bit 最大 LSB ≤ 1"整片做不到**（参考自己 fp16 是 10），
> 可测门槛是 float ≥76 dB + 逐位相同 ≥98 % + >2 LSB < 1e-4 比例。
> **M4-C 已完成**（RESEARCH §18）：音频 decoder（`dec_in_proj` + BigVGAN，全 f32）搬进 rt，
> `src/audio_weights.*` + `src/audio_run.*` + `kernels/audio.cl` + `test/vae_audio_test.cpp`；
> 对 fp32 参考 **SNR 119.72 dB**（52 个 stage 逐一对拍，最差 108.1 dB），**2.3 s**、权重 248 MiB。
> 整片（3 卡视频 + 音频）实测：**decode 24.1 s（= §5 的 ≤25 s 预算内）+ audio 2.7 s**，
> float 79.95 dB / 逐位 98.70 %（decode 33.5 → 24.1 s：§17.7 clip 配对、§17.8 零流量/all-head combine/
> device barrier、§17.11 pass 级调度、§17.12 残差+norm 融合、§17.13 GEMM JIT 移出 decode 段；
> 4 clip 实测无额外收益、QK-norm 的 per-head 网格与 SLM pack 都实测更慢已回退）。
> 口径：24.1 s 不含一次性开销（权重 build 9.1 s、runner init 4.7 s、写盘 0.7 s），整条墙钟 42.9 s；
> 再往下要靠 TODO_09 的 D64 attention（预估 ~21 s）。
> 至此 **M4 的功能全部完成**，只剩：M4-D 速度（target decode ≤25 s，清单在 RESEARCH §17.4）和 M5 接
> `run_real`（2026-12-14：两项都已完成，见顶部更新）。~~另有一个已记录的开放问题：同一二进制两次 decode 有 ~0.45 % 像素差 1-2 LSB（RESEARCH §16.7）。~~
> **该开放问题已关闭（2026-12-13，RESEARCH §16.10）**：根因是队列缺 `ZE_COMMAND_QUEUE_FLAG_IN_ORDER`
> + oneDNN 的重排面板；修复并**重编**后整片 5/5 逐位相同（当时那两次是拿未修复的旧二进制跑的）。
>
> 新增：M0 参考（fp32）已经可以跑通，脚本见 `rt/tools/vae_ref_decode.py`；
> 精度探针 `rt/tools/vae_probe_{video,audio}.py`。**参考权重只有 `vae/`（diffusers 类）可加载**，
> `FL2VA/video_vae/source/` 里没有 `model.safetensors`。

---

## 1. 它到底是什么（从 checkpoint 和参考代码里读出来的，不是猜的）

### 1.1 视频：不是卷积 decoder，是 36 层 ViT decoder

`FL2VA/video_vae/klvae.py` 的 `AutoencoderKLLegacy` 只允许
`use_3d_conv=True` + `use_vit_decoder=True`；decode 是

```
z (B, 24, T, H, W) -> post_quant_conv (1x1x1, 24->24) -> ViT3DDecoder -> (B, 3, 4T, 16H, 16W)
```

`ViT3DDecoder`（`vae_vit.py:216`）**每个 latent 格子就是一个 token**（`x_embedder =
Linear(24, 2048)`，`proj_in.weight` 实测 `[2048, 24]`），不是 patch-16 的 ViT：

| 部件 | 实测形状 / 取值 |
|---|---|
| `x_embedder` | `[2048, 24]` |
| register tokens | `[1, 4, 2048]`（+1 个全零 cls token） |
| transformer blocks | **36** 层，`to_q/k/v/out` 各 `[2048, 2048]` |
| heads / dim | 32 × 64 = 2048，LayerNorm affine，**无 QK-norm** |
| FFN | `net.0` `[16384, 2048]`、`net.2` `[2048, 8192]` → **gated**（2×8192，GELU） |
| RoPE | 3D，`theta=100`，`rope_dim_ratio=0.75` → 64 维里 48 维旋转，`use_angle=True` |
| `norm_out` | LayerNorm(2048) |
| `proj_out` | `[3072, 2048]` → 每 token 3×4×16×16 个像素 |
| decoder 参数 | **2.424 G / 583 tensors → 4.51 GiB bf16**（checkpoint 是 F32，9.0 GB） |

时间/空间倍数：`vae_ratio=16`（空间 ×16），`vae_ratio_t=4`（时间 ×4）。这个 case 的 latent 是
`(57, 84, 48)` → 输出 `(228, 1344, 768)` 像素 = 8 s @ 28.5 fps、1344×768、706 MB uint8。

**tiling 是必须的，不是优化**：229,824 个 token 全注意力 = `2·N²·2048·36 = 7.8e15 FLOP`，
比整个去噪步（7.7e15）还大。参考实现的做法（`klvae.py`、`config.json`）：

* 空间：`decoder_tile_size=256` 像素（=16×16 个 latent 格子）、`decoder_tile_overlap_min=64`
  像素，`split_tiles()` 把重叠摊平，`blend()` 做线性过渡 → 1344×768 上是 6×3 = **18 块**；
* 时间：`decode_temporal()` 按 `tokens_chunk_size = ceil(clip_length/vae_ratio_t) = 5` 个 latent
  帧切块，`token_overlap = (-token_drop) % 5 = 2` → 每块 7 帧（28 像素帧），块间 blend；
  `frame_pre_padding = (-17) % 4 = 3`；
* **`causal_decoder` 默认 `True`**（`klvae.py:1120`）→ `t_causal=True` → 36 层 attention 是
  **block-causal**（`block_size = latent_H * latent_W`，suffix=True）：**时间因果、帧内全连接**。
  这一点很关键，它决定了下面三件事：
  1. 时间轴不能任意切（只能在帧边界切），参考的 5+2 帧分块 + `blend` 是**近似**（丢上下文再过渡）；
  2. 空间 tile 也是**近似**（每帧 4032 个格子被切成 256 个一组，帧内注意力被截断，靠 64 px
     重叠 + `blend` 遮缝）——参考实现自己就是这么做的；
  3. 因此存在一个**精确模式**：不切空间、57 帧一条过 → 229,824 token 的因果注意力，
     `2·N²·2048·36` 再对折（因果）≈ **3.9e15 FLOP**，hidden 941 MB（8 GiB 卡放得下，
     flash 风格 O(N) workspace）。这是精度最优路径，也是量化"切分到底损失了什么"的标尺。

### 1.2 音频：DAC + BigVGAN，151 M 参数

`FL2VA/audio_vae/minimax_h3_audio_vae.py` → `DacAudioVAE`；实测 `audio_vae` checkpoint
**151.3 M 参数 / 303 MB bf16**（`decoder` 912 tensors、`dec_in_proj`、`logs_proj`）。
`sampling_rate=32000`，`decoder_rates=[5,5,2,2,2,2,2]`（=800× 上采样），
`resblock_kernel_sizes=[3,7,11]`、alias-free resampling、Snake 激活。
纯 1-D 卷积 + 转置卷积 + Snake + 重采样，**没有 attention**，权重一次就能装下：
这是"小活"，一卡几百毫秒到 1 s 的量级，但 kernel 家族（conv1d/convT1d）`rt` 里一个都没有。

---

## 2. 代价算术（用去噪侧实测的 9.5 GB/s PCIe、~53 TF/s/卡）

| 量 | 值 | 说明 |
|---|---|---|
| 每 token 的线性 FLOP | 36 层 × 134 MFLOP = 4.8 GFLOP | qkvo 4·2048² + gated FFN 2·2048·16384 |
| 全部 token 的线性 FLOP | **1.11e15** | 229,824 token（与 tiling 无关） |
| 全注意力（不 tile，非因果） | 7.8e15 | 不可行 |
| 全注意力（不 tile，**因果**，精确模式） | 3.9e15 | 可行但慢，见下表 |
| 256-px tile + 全部 57 帧 | 3.1e13/tile × 18 = 5.7e14 | tile 内 14,592 token |
| **权重流量/pass** | **4.51 GiB** | decoder 全量，每个 tile-chunk 都要过一遍 |

于是 decode 是**权重流式带宽主导**的，tile/chunk 的选择就是在"权重 pass 数"和"注意力 FLOP"之间
取舍（`passes × 4.51 GiB / 9.5 GB/s` vs `FLOP / 158 TF/s`）：

| 方案 | 权重 pass | 权重时间 | 注意力（因果） | 线性 | 估计墙钟（3 卡合计） |
|---|---:|---:|---:|---:|---:|
| A：参考做法（256 px × 5 帧块） | 216 | 102 s | 0.7 s | 7 s | **~110 s** |
| **B：256 px，时间不切（57 帧一条过）** | 18 | 8.5 s | 1.8 s | 7 s | **~17 s**（overlap 后 12-14 s） |
| D：512 px tile | 6 | 2.8 s | 9.5 s | 7 s | ~19 s |
| E：不切空间（精确，229,824 token） | 1 | 0.5 s | 24 s | 7 s | **~32 s** |

（墙钟按 3 卡并行的**合计**吞吐算：9.5 GB/s PCIe、158 TF/s。单卡跑同一方案约 3 倍；
`PERF_adaln_and_fetch.md` 里那套 stream/GEMM overlap 的机制可以直接搬——本来就是为了
"搬几百 MB 权重同时把 GEMM 藏在后面"设计的。）

**结论：方案 B**（空间 256 px 切 18 块、时间一条过）是甜蜜点，比参考的实现快 5 倍以上；
B 与参考的差别只有"时间不切块"，而时间在因果 decoder 里本来就只能在帧边界切，
所以 **B 比参考更精确**（没有 5+2 帧分块再 blend 的近似），只保留参考也有的空间接缝；
**E** 是不切空间的精确解码（~32 s），用来给 B 的接缝误差定标（M4 的验收手段）。
再按 3 卡分摊这 18 个 tile（6 块/卡），权重流量与单卡总量相同、三卡并行，且可以和去噪侧一样
**把权重 stream 和 GEMM/attention overlap**（把 1.8 s + 7 s 藏到 8.5 s 的 stream 后面）。

音频：权重 303 MB、1 pass = 0.03 s；卷积 FLOP 在 50-100 GFLOP 级 → **< 1 s**。

---

## 3. 设计决策（要拍板的几件事）

1. **tile/chunk 的选择**：默认按 §2 的 B 方案（`--vae-tile 256`、时间一条过、因果），
   `--vae-tile 0` 走 E 的精确模式；A（参考的 5+2 帧分块）保留为逐块对照的开关。
   顺序：先 M3 做单 tile（对参考的 tile 内部），再 M4 做 B 的全图，最后用 E 量 B 的接缝。
2. **3 卡怎么分**：按 spatial tile 分（18 块 / 3 卡），每卡流全量权重 → 与去噪侧的
   `real_layer` 同构，可复用 `PinnedStage`/worker 线程/pread 那一套。
3. **权重精度**：checkpoint 是 F32（9.0 GB）。先做 **bf16**（4.51 GiB）——参考用的是 autocast
   关闭（`torch.autocast("cuda", enabled=False)`，即 F32 计算！），所以 bf16 会带来与参考的
   差异，需要单独定验收带（见 §5）。12-bit cinfba 是**可选**后手：权重流量再减 25%，
   但 VAE 是输出端，画质敏感，先用 bf16 跑通再谈。
4. **输出**：先写 `.npy`（像素 `[192,768,1344,3]` uint8 或 bf16、音频 `[2,256000]` f32；见顶部修订），
   **不做视频封装/编码**——那是 ffmpeg 一行的事，不要进 runtime。若需要 mp4，另写一个
   `tools/mux.py`。
5. **attention kernel**：tile 内 14,592 token、32 head —— 和去噪侧的 attention kernel 形状
   同族（`prod_*` 是 65536 长、4 段；这里是 14,592 单段），**优先复用** `attn_.whole()`
   （`whole` 在无 pad 时是精确的；这里 pad_keys=0，正好不受 TODO_07 §9 那个限制）。
6. **精度锚点**：VAE decode 是**非因果/因果混合**的确定性算子，参考实现可复现，所以验收应当
   是"逐位或 ≤1 ULP"，不是"像就行"。

---

## 4. 分阶段计划

* **M0 — 参考输出（不在 rt 里）**：用 `FL2VA/video_vae` + `FL2VA/audio_vae` 的官方代码、
  `.venv-cuda` 的 torch（2.15.0+cu132，diffusers 0.43 已装），把 `x_out_48` 解一次。
  注意 `FL2VA/video_vae/config.json` 指向 `source_safetensors_path: model.safetensors`，而那个
  目录里**没有**权重文件——权重是顶层 `vae/diffusion_pytorch_model-*.safetensors`（F32，9.0 GB）
  和 `audio_vae/diffusion_pytorch_model.safetensors`，M0 第一步就是确认参考代码实际加载哪一个
  （`MiniMaxH3VideoVAE` 是 diffusers 模块，`from_pretrained` 应该走顶层 `vae/`）。落成
  `vae_ref.npz`（像素 + 音频 + 中间张量：`post_quant_conv` 输出、第 0/17/35 层输出、
  第一块的 `proj_out`）。**这是后面所有验收的基准**，也是唯一的"外部真相"。
  验收：脚本能跑；输出尺寸 = (192,768,1344) / (2,256000)；把中间张量按 tile 切片存好。
* **M1 — tokenizer + embedder**：latent (57,84,48,24) → token 序列 + register/cls + 3D RoPE
  的 id 表；`x_embedder` 的 GEMM。验收：与 M0 的 `hidden_states`（进第一层前）逐位或 ≤1 ULP。
* **M2 — 一层 transformer**：LayerNorm → QKV → RoPE → attention → out-proj → 残差 →
  LayerNorm → gated FFN(GELU) → 残差。验收：与 M0 的第 0 层输出逐位/≤1 ULP；再跑 36 层看
  误差是否保持（预期 ≤2 ULP，因为全是 bf16 GEMM）。
* **M3 — 单 tile 全 36 层 + `norm_out` + `proj_out` + unpack**：一个 256 px tile、57 帧，
  输出与 M0 对应 tile 比对（允许 tile 边界处因 blend 不同而不同：先比 tile 内部）。
  验收：tile 内部 ≤2 ULP；`proj_out` 的 3072 维 unpack 顺序与参考一致（这是最容易搞错的地方）。
* **M4 — 全图 + 音频**：18 块拼 + `blend()` 重叠 + 时间（57 帧一条过）；音频 DAC decoder。
  验收：整帧与 M0 的 PSNR（像素）/ SNR（音频）≥ 参考自比对的噪声底；关键帧与
  `case-I2VA/keyframe.png` 的视觉一致性（人工）。
* **M5 — 接进 `run_real`** — ✅ **已完成（2026-12-14）**：`--vae-decode` 在写完最后一步的
  `x_out_*.npy` 之后释放 denoise 状态（device 20.5 GiB + reservoir 26.9 GiB），复用同 3 卡跑
  M4 的 video+audio decode，输出 `<real-out>/decode_<step>/{pixels_rt.npy,pixels_rt_fp32.npy,audio_rt.npy}`；
  日志给每段耗时（`M5: video decode ... total = unpat + build + runners + decode + stitch + write`、
  `audio decode`），可选 `--vae-ref`/`--audio-ref`；`RT_SLOW_EXIT` 照旧；`tools/mux_mp4.py` 封 mp4。
  命令、冒烟结果和"参考 latent 不同"的注意项见 [`REAL_INPUT.md`](REAL_INPUT.md) 的 M5 节。

---

## 5. 验收门槛（对齐现有文档的风格）

| 检查 | 门槛 |
|---|---|
| M0 参考输出 | 与官方代码一致（自比对：同一次跑两次逐位相同） |
| 逐层 hidden states（M1/M2） | ≤1 ULP（bf16 GEMM 的舍入；参考是 F32，所以要按 bf16 门限） |
| tile 内部 `proj_out`（M3） | ≤2 ULP |
| 整帧像素 vs 参考（M4） | PSNR ≥ 参考"bf16 vs F32 自比"的 PSNR（先测出来）；不做主观放大 |
| 音频 vs 参考 | SNR ≥ 参考"bf16 vs F32 自比"的 SNR |
| **确定性（M4）** | **同一二进制两次 decode 逐位相同**（2026-12-13 起可测；`rt/tools/vae_repeat_check.sh`，RESEARCH §16.10） |
| 端到端 | 49 步梯子 + decode 一次跑完，`decode` 段 ≤ 25 s（方案 B 预算 19 s + 余量） |
| 确定性 | 同一输入两次 decode 逐位相同 |

---

## 6. 风险 / 开放问题

1. **`blend()` 与 `frame_pre_padding` 的细节**：`token_drop=3`、`clip_length=17`、
   `frame_pre_padding=3` 这套组合是为了"块之间共享 3 帧上下文"，写错不会崩、只会让块边界处
   有轻微接缝。M3 先比 tile 内部，M4 再专门比块边界（相邻 tile 重叠 64 px 的 blend）。
2. **音频 latent 的帧数/采样率映射**：`640 × 800 = 512,000` 样本 = 32 kHz 下 16 s，而视频是
   8 s。这个 2× 关系必须在 M0 里用参考输出钉死（是 latent 640 帧、还是每帧 2 个 token、
   还是 64 kHz），否则音频会快/慢一倍。
3. **参考是 F32 计算**（`torch.autocast(enabled=False)`）：bf16 的像素差会有多少，M0 里先用
   "F32 参考 vs bf16 参考"量一遍，再决定 rt 用 bf16 还是 fp16/partial-f32（attention 的 softmax
   和 `norm_out` 至少应该 fp32）。
4. **block-causal mask 的 kernel**：`prod_*` 系列是"整段因果"，这里要的是"帧内全连接、
   跨帧因果"（block-causal，块 = 一帧的 4032 个 token，tile 内是 256 个）。两种实现：给现有
   attention kernel 加一个 block-size 参数，或者把 tile 的 token 重排成 [frame][token] 后按
   "帧块"两两调度（每对帧做一次全连接 tile-attention）。后者不需要改 kernel，但要多写调度；
   M3 再用 E 模式对拍。
5. **显存**：单 tile 14,592 token × 2048 hidden = 60 MB bf16，attention workspace 按 flash
   风格 O(N) 算，8 GiB 卡很宽裕；但如果走方案 D（512 px）就要 4×，仍够但要实测。
6. **它值不值得做**：如果目标只是"看一眼 49 步的结果对不对"，用官方代码解一次就够（M0），
   `rt` 里不实现也能接受。这个 TODO 的价值在于"整条 pipeline 纯 C++/Level Zero + 可重复"，
   以及 decode 那 ~19 s 的预算可控。
7. ~~**两次 decode 不逐位相同**~~ **已解决（2026-12-13/14，RESEARCH §16.10）**：最终根因是 **oneDNN 的
   packed 面板 + 队列没带 `ZE_COMMAND_QUEUE_FLAG_IN_ORDER`**（`src/l0.cpp` 一行；oneDNN 的
   `stream_impl_t::init_flags()` 无条件假设传入的 command list 是 in-order），完整证据链见
   [`SUSPECT_vae_ffn_staleness.md`](SUSPECT_vae_ffn_staleness.md) 头部。§16.9 的"w1 GEMM 偶尔把 `norm` 的
   少数行读成旧副本"是**中间结论**（把"读到了没写完的重排副本"误判成用户缓冲的旧值），方法学部分保留。
   **验收口径（M4，2026-12-14 实测）**：float PSNR ≥76 dB（79.95）、uint8 逐位相同 ≥98 %（98.70 %）、
   >2 LSB <1e-4 比例（71 px = 1.2e-7）、**同一二进制两次逐位相同**（6/6，sha256 `0af72de3…`；
   `rt/tools/vae_repeat_check.sh`）；decode 23.7 s。参考在 `out/vae_ref/`（fp32/CPU，12-14 重建，2722 s），
   验收产物 `out/vae_m4_run2/` —— 详见 [`TODO_11_m4_remaining.md`](TODO_11_m4_remaining.md) §1/§2。
   验证队列 flag 时记得 `RT_FFN1_TOKEN=0`（token 会把重排路径整个绕开，藏住 flag 的回归）。
   旧待办里 (a) 融合 w1+silu+w2 现在只剩性能意义（-0.3 ms/block）；(b) L2-only 的缓存实验已无对象；
   最小复发链 `VAE_SKIP=26 VAE_JIT_ONLY=ff1 ./build/vae_jit_probe <vae_dir> <x_out> 15 3` 仍可用于回归。

---

## 7. 工作量（按现有节奏估）

| 阶段 | 内容 | 估时 |
|---|---|---|
| M0 | 参考解码脚本 + 中间张量落盘 | 0.5 天 |
| M1 | tokenizer/embedder/RoPE id 表 + 比对 | 0.5 天 |
| M2 | 一层 transformer（复用 `real_layer` 的 GEMM 骨架）+ 36 层 | 1 天 |
| M3 | 单 tile 端到端 + `proj_out` unpack | 1 天 |
| M4 | 18 块拼接 + blend + 音频 DAC（卷积核新写） | 1.5-2 天 |
| M5 | 接进 `run_real` + 日志 + 文档 | 0.5 天 |

**总计 ~5 天**，其中音频的 conv1d/convT1d/Snake 是唯一全新的 kernel 家族（0.5-1 天），
视频那 4 天基本是把去噪侧已有的 GEMM/attention/norm 骨架搬到另一个权重布局上。

---

## 8. 与其它文档的关系

* `REAL_INPUT.md` — 49 步梯子（decode 的输入就是它的 `x_out_48`）；decode 接上后那里会多一列
  "像素 PSNR / 音频 SNR"。
* `PERF_adaln_and_fetch.md` — 9.5 GB/s、53 TF/s/卡 这些数就是本文档 §2 的分母；decode 若落地，
  应在那份文档的路线图里新增一行（decode 是**权重带宽主导**，和 fetch 是同一类问题）。
* `TODO_07_attn_tile_dispatch.md` — tile 内 attention 复用 `whole`（单段、无 pad），所以
  10-bit mask 那个老 bug 在这里不适用；但 `whole` 的 pad 限制（§9）意味着 decode 的
  `pad_keys` 必须是 0。
* `research/` 下的 host-fence / Ulysses 设计文档 — decode 是单卡就能跑完的活（18 块可切），
  不需要 A2A，除非要把 18 块分给 3 卡做流水。
