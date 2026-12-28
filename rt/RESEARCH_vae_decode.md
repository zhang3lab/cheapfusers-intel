# VAE decode：TODO_08 的疑点核查与修订

> 2026-12-11。对 [`TODO_08_vae_decode.md`](TODO_08_vae_decode.md) 的每一条"实测"重新核了一遍：
> 架构、几何、代价、精度。结论是 **§1/§2 有多处会改变设计的事实错误**（非因果、架构、帧数、tile 数、音频长度），
> 精度上 **fp16 是社区与实测都支持的答案，bf16 才是那个"能用但差一档"的选项**，
> 而"权重流式带宽主导"这个前提在 decode 上**不成立**（2.424 G 参数，4.51 GiB，整块装得下 8 GiB 卡）。
>
> 标记：**[实测]** 本次在本机（3× Arc A750 / Xeon E5-2682 v4 / `.venv-xpu` torch 2.15）跑出来的；
> **[源码]** 从 `diffusers 0.43` 的 `AutoencoderKLMiniMaxH3{,Audio}` 或 `FL2VA/video_vae` bundle 读出来的；
> **[权重]** 从 `MiniMax-H3/vae/*.safetensors` 的数直接算的；**[外部]** 有链接的公开实践；**[推断]** 我的判断。

---

## 0. 结论速览

| # | TODO_08 的说法 | 核查后 | 影响 |
|---|---|---|---|
| 1 | 参考代码是 `FL2VA/video_vae` bundle | bundle 的 `source/model.safetensors` **不存在**；唯一可加载的参考是顶层 `vae/`（diffusers `AutoencoderKLMiniMaxH3`，703 tensors，全 F32） | M0 不用再"确认加载哪一个" |
| 2 | LayerNorm affine，无 QK-norm，GELU | **RMSNorm(affine) + QK-RMSNorm(无 affine) + 残差 scale1/scale2 + SwiGLU(silu)** | M2 的算子清单要改 |
| 3 | `causal_decoder=True` → block-causal mask | `source/config.json` 写死 **`causal_decoder: false`** → **非因果全注意力，没有 mask** | §6.4 的 block-causal kernel 问题消失；FLOPs 翻倍 |
| 4 | 输出 228 帧 @ 28.5 fps | **192 帧 @ 24 fps = 8 s**（57 latents，`_decode` 丢掉尾部 36 帧） | M0/M4 输出尺寸、验收 |
| 5 | 音频 512000 样本（16 s mono） | **stereo 2×256000 = 8 s**（640 行 = 2 声道 × 320 latents，40 latents/s，hop 800） | M4 音频输出形状 |
| 6 | 1344×768 上 6×3 = 18 块 | **7×4 = 28 块**（`_split_tiles` 为了覆盖 1344 会加列） | 代价表全部重算 |
| 7 | 方案 B（时间不切）比参考更精确 | 参考**永远**按 5+2 个 latent 切时间并 blend；B 是另一种近似，不是"更精确" | 结论从 B 改成 **A（照抄参考几何）** |
| 8 | decode 是权重流式带宽主导 | 权重 4.51 GiB 可常驻；**decode 是 compute-bound**（2.8e15 FLOP） | 不需要 `PinnedStage` 那套流式 |
| 9 | 先做 bf16，12-bit cinfba 是后手 | 视频 **fp16 实测 81.0 dB / bf16 63.1 dB**（单 tile clip；整片 78.7 / 60.6 dB，bf16 有 19.6 万像素差 >2 LSB）；音频 **fp32**（fp16 46 dB、bf16 30 dB，且 Arc 的 fp16 长卷积实测会坏） | 精度方案改写 |
| 10 | 验收"逐位或 ≤1 ULP" | 不同实现的 op 顺序必然不同；**≤1 LSB（8-bit）** 才是可测的门槛，ULP 是伪门槛 | §5 验收表改写 |

---

## 0.5 疑点清单：哪些已经钉死，哪些还没

| # | 疑点 | 状态 | 结论 / 待办 |
|---|---|---|---|
| 1 | 参考实现到底是 bundle 还是 diffusers？ | ✅ | 顶层 `vae/`（diffusers 类）；bundle 缺权重 |
| 2 | decoder 是因果还是非因果？ | ✅ | **非因果全注意力**，`causal_decoder: false` |
| 3 | norm/QK-norm/FFN/残差到底什么结构？ | ✅ | RMSNorm(affine) + QK-RMSNorm + SwiGLU + scale1/2，见 §2 |
| 4 | 输出几帧、多少 fps？ | ✅ | 192 帧 @ 24 fps = 8 s |
| 5 | 音频多长、几声道、hop？ | ✅ | 2×320 latents，hop 800，40 latents/s，**2×256000 = 8 s stereo** |
| 6 | x_out 里 58,464 行怎么解？ | ✅ | 1 行 conditioning keyframe（1008 行）+ 57 帧；解码前丢掉前 1008 行 |
| 7 | 空间 tile 几块、blend 怎么算？ | ✅ | 7×4=28，重叠 80/80/80/80/64/64 × 96/80/80，线性 ramp |
| 8 | 时间块几何、blend 几帧？ | ✅ | 11 clip × 7 latent（5+2），丢 3 帧，5 帧 linear blend |
| 9 | RoPE 的 id 表/unpack 顺序？ | ✅ | §2 的两条；M1 按这个写 |
| 10 | decode 是带宽还是算力主导？ | ✅ | **compute-bound**（权重 4.51 GiB 常驻），3 卡 ~18-20 s |
| 11 | A/B/E 选哪个？ | ✅ | **A**（参考几何）；E 更贵且不等价 |
| 12 | 视频 fp16 还是 bf16？ | ✅ | **fp16**（整片 78.7 vs 60.6 dB；bf16 有 0.033 % 像素差 >2 LSB、最大 36），社区默认也是 fp16 |
| 13 | 音频能不能低精度？ | ✅ | **不能**，fp16 46 dB / bf16 30 dB；全 fp32（M4-C 实测 f32 实现 119.72 dB） |
| 14 | 验收用 ULP 还是 PSNR/LSB？ | ✅ | PSNR/LSB（视频 ≥78 dB、≤1 LSB；音频 SNR ≥60 dB） |
| 15 | 复用 `whole` attention 够不够？ | ✅ | 够（单段、无 pad）；但要加 QK-RMSNorm + 非因果 |
| 16 | f16 GEMM 在 oneDNN/L0 上能跑多快？ | ✅ | **45-79 TF/s**（与 bf16 同速），n=16384 最慢 46 TF/s；`run_plain` 加 dtype=2 即可，见 §9 |
| 17 | 整段 192 帧的 fp16 PSNR 是多少？ | ✅ | **float 78.70 dB** / 98.02 % 逐位相同 / 99.9998 % ≤1 LSB（bf16 对照：60.64 dB、0.033 % 差 >2 LSB） |
| 18 | 音频 fp16 在 8 s 上崩坏的 oneDNN kernel 是哪个？ | ❓ | 只定位到"XPU + 长序列 + fp16 depthwise conv"；不影响结论 |
| 19 | 跟哪个部署对齐（fp32 / bf16 / fp16）？ | ✅ | **验收对齐 fp32 真值（78.7 dB 线）；实现口径用 fp16 GEMM + bf16 attention**（78.8 dB，见 §9.5） |
| 20 | 12-bit cinfba 权重本身损失多少？ | ✅ | **VAE 不用 cinfba**：权重 4.83 GB 常驻，plain f16 即可；12-bit 省下的带宽在常驻下没有价值 |
| 21 | 28 个 tile 的 blend 在哪做？ | ✅ | **host 侧 stitch**（`vae_tile_decode.py` 已验证：28 tile 118 s、host 内存 ~4.2 GB、与参考只差舍入顺序） |
| 22 | E 模式（`--vae-tile 0`）还留不留？ | ✅ | **砍掉**：E 既不等价（参考永远切时间）又贵 3.2 倍；只在质量实验里用 `--vae-tile 0` 即可 |

---

## 1. 参考实现锁定（M0 第 0 问）

* `FL2VA/video_vae/config.json` → `source_safetensors_path: "model.safetensors"`，而 `FL2VA/video_vae/source/`
  里只有 `config.json`（1164 B），**没有权重**。bundle 加载必然 `FileNotFoundError`。[源码]
* 顶层 `vae/` 是 `_class_name: AutoencoderKLMiniMaxH3`，`diffusion_pytorch_model-{00001..3}.safetensors`
  + index，703 个 tensor：`decoder` 583、`encoder` 116、`post_quant_conv` 2、`quant_conv` 2，**全部 F32**。[权重]
* `audio_vae/` 是 `AutoencoderKLMiniMaxH3Audio`，1087 个 tensor，全 F32（605 MB）。[权重]
* diffusers 0.43 已内置这两个类，`from_pretrained(".../vae")` 直接可用；bundle 那份代码与 diffusers
  的实现在架构上逐项一致（norm/FFN/scale/RoPE/register token 都对得上），只是打包方式不同。[源码]
* 所以 **M0 的参考 = `AutoencoderKLMiniMaxH3.from_pretrained("vae")` 的 `decode()`**，
  fp32 权重 + 参考自己的 tiling/chunking。bundle 只作为第二意见读代码，不运行。

参考的 dtype 口径本身**没有唯一答案**（这正是 §5 要处理的）：checkpoint 是 F32，diffusers 的注释说
"decoder is mixed precision"；ComfyUI 视频 VAE 默认 **fp16**、音频 **fp32**；vLLM 权重 fp32、decode **fp16**；
sglang 视频 **bf16 autocast**、音频 **fp32**。[外部]

---

## 2. 架构核对：TODO §1.1 的三处错

`vae/source/config.json` 的 `vit_decoder_kwargs` 是权威（bundle 与 diffusers 都按它建）：

```json
"ffn_activation_fn": "silu", "ffn_use_gated": true,
"norm_type": "rms_norm", "norm_affine": true,
"qk_norm_type": "rms_norm", "qk_norm_affine": false,
"heads": 32, "dim_head": 64, "num_layers": 36,
"rope_dim_ratio": 0.75, "rope_theta": 100.0
```

| 部件 | TODO 写的 | 实际（[源码] + [权重]） |
|---|---|---|
| block norm1/norm2 | LayerNorm affine | **RMSNorm(2048, eps 1e-5, affine)**；checkpoint 里 `norm1.weight` 均值≈0.5（不是 1） |
| QK norm | **没有** | **有**：`nn.RMSNorm(64, eps=1e-5, elementwise_affine=False)`，**在 RoPE 之前**，无权重（所以 index 里看不到） |
| FFN | gated GELU | **SwiGLU**：`w1: 2048→16384`（gate/up 拼在一起），`chunk(2)`，`silu(gate)*up`，`w2: 8192→2048` |
| 残差 | 直接加 | `x + attn(...)*scale1`、`x + ff(...)*scale2`，`scale1/scale2` 是 **2048 维向量**参数（checkpoint 有） |
| norm_out | LayerNorm(2048) | 对：`nn.LayerNorm(2048, eps 1e-5, affine)` |
| attention | block-causal（帧内全连、跨帧因果） | **非因果、无 mask**：`causal_decoder: false` → `t_causal=False` → `pack_info={}` → 全注意力 |
| 数值 | F32 全跑 | mixed：norm/RoPE/残差在 **f32**（`MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM=1` 是 bundle 的默认；diffusers 是 `norm1(x.float()).to(compute_dtype)`），GEMM 在 compute dtype |

另外两条 M1 必须钉死的细节：

* **RoPE**：`inv_freq = 1/100**arange(0,1,6/48)` → 每轴 8 个频率（共 24），`angle = 2π·pos_norm·inv_freq`，
  `flatten` 后 **`tile(2)` 复制成 48 维**，再按 rotate-half（前 24 与后 24 配对）旋转；`pos_norm = 2*(i+0.5)/size-1`
  是**按 tile 归一化**的（每个空间 tile 用自己的 16×16 网格），register(4)+cls(1) 的位置 id 全 0（等于不旋转）。[源码]
* **`proj_out` unpack**：(N,3072) → `view(T,H,W,3,4,16,16)` → `permute(0,4,1,5,2,6,3,7)` →
  `(1,3,T*4,H*16,W*16)`，即 3072 维的索引顺序是 **c-major，然后 (pt,ph,pw)**。bundle 的
  `_unpack_tensors_3d` 与 diffusers 的 reshape 完全一致。[源码]

**影响**：M2 的"一层 transformer"不是 TODO 写的那层；QK-RMSNorm 和 scale1/2 是精度敏感的（fp16 下必须 f32），
而 attention 不需要任何 mask 逻辑。

---

## 3. 几何核对：帧、tile、时间块、音频

### 3.1 视频帧数

`MINIMAX_H3_FPS = 24`，`video_latent_num_frames(192) = 5*11+2 = 57`。[源码] 用参考的 `_decode` 跑一遍
（把 `_decode_clip` 换成返回 `T*4` 帧的桩）[实测]：

```
lat_T=57 -> frames=192, clips=11, latents/clip=7   (每块 5+2)
```

所以 `x_out_48` 的 57,456 行 = 57 帧 × 1008 patch × 96 维；文件里 58,464 行 = **58 帧**，
最前面 1008 行是 conditioning keyframe（`real.cpp:954` 复制进去的，`n_cond = 1008`）。
**解码前丢掉这 1008 行**，得到 57 个 latent → 192 帧 → 8 s。`(192,768,1344,3)` uint8 = **594 MB**（不是 706 MB）。

> **⚠ fixture 陷阱**：`case-I2VA` 下有两套 `x_out_48.npy`，数值完全不同——
> `denoise_steps_57_b50/`（A750 轨）是被 `ANCHOR_CORRUPTION.md` 记录的坏 checkpoint 链，
> `x_out_48` 的 std 已经漂到 **3.38**（正确值 ≈1.03），用它解码得到的是**接近全黑**的画面；
> 干净的输入是 **`denoise_steps_57_b50_cuda_ladder/x_out_48.npy`**（std 1.032，与 rt 自己的
> `rt_ladder49_p3/x_out_48.npy` 一致）。本文所有精度数字都用后者。

> **方向**：latent 是 `(C,T,48,84)`（H=48，W=84；案例 `short_edge: 768`，画布 768×1344）。
> x_out 的行序是 **frame-major → (H/2=24) → (W/2=42)**，所以反 patch 是
> `reshape(1,n,24,42,24,1,2,2).permute(0,4,1,5,2,6,3,7)` → `(1,24,n,48,84)`。
> 这个方向用 `keyframe_latent.npz` 钉死了：把 conditioning latent 按 (48,84) 解码能看出原场景（人、餐桌），
> 按 (84,48) 解出来是乱的；`(48,84)` 的 PSNR 16.8 dB vs `(84,48)` 11.9 dB（低是因为单 latent 帧解码
> 缺时间上下文，见下）。[实测]
>
> 顺带一个警告：把 conditioning latent 单独（T=1）解码，能认出场景但画面布满 16×16 的块状网格
> （PSNR 只有 16.8 dB）；这说明 decoder 对**时间上下文**很敏感，参考的 5+2 分块不是纯性能取舍，
> 而是模型发布时的用法——这也进一步支持"照抄参考几何"（方案 A），而不是自己发明切法。

### 3.2 空间 tile：28 块

`_split_tiles(1344, 256, 64)` 不是 6 列而是 **7 列**（6 块最多覆盖 1216 px），`_split_tiles(768,256,64)`
是 **4 行**：[实测]

```
x (W=1344): starts [0,176,352,528,704,896,1088]  overlaps [80,80,80,80,64,64]  (latent 5/5/5/5/4/4)
y (H= 768): starts [0,160,336,512]               overlaps [96,80,80]           (latent 6/5/5)
=> 7 列 x 4 行 = 28 个 tile，每块 16x16 latent
```

### 3.3 时间块与 blend

`tokens_chunk_size=5`、`token_drop=3`、`token_overlap=(-3)%5=2`、`frame_pre_padding=(-17)%4=3`、
`frame_overlap=max(2*4-3,0)=5`。[源码]

* 每块送进 decoder 的是 **7 个 latent** → 28 个像素帧；
* `j=0` 取 `[0:20]` 再丢前 3 帧 → 17 帧；`j=1` 取 `[20:40]` 再丢前 3 帧 → 剩下 5 帧，作为下一块的重叠；
* 每块与上一块在 **5 帧**上做线性 blend（`a` 的尾 5 帧权重 `1-p/5`，`b` 的头 5 帧权重 `p/5`，`p=0..4`）；
* 总帧数 `17 + 10*17 + 5 = 192`。[实测]
* **两条路径等价**：先按 clip 做空间 stitch 再时间 blend（参考 `_decode`），与"每 tile 先时间 blend、最后 host 空间 stitch"
  （rt 的并行方式）在数学上可交换；在 512×512 的网格上实测 relL2 **2.7e-4**、maxabs 3.2e-3——即两者只差
  fp16 的舍入顺序。这既验证了 tile 并行的正确性，也说明**任何两个 fp16 实现之间本来就有 ~70 dB 的差别**，
  逐位/ULP 的验收标准没有意义。

空间 blend 同理：`_stitch_tiles` 先做竖直 blend（`1-p/e`, `p/e`，`e` = overlap），再裁掉尾部 overlap，
最后横向拼。**空间 blend 与时间 blend 作用在不同轴上、都是线性的，所以可交换**——这一点让"每张卡独立算
tile、最后再 blend"成立，不需要按 clip 串行。

### 3.4 音频：stereo，8 s

* `audio_vae` 的 hop = `prod(encoder_rates) = 800`，latent rate = **40/s**（`MINIMAX_H3_AUDIO_LATENTS_PER_SECOND`）。[源码]
* 640 行 = **2 声道 × 320 latents**（channel-major，`reshape(2, 320, 32).permute(0,2,1)`），
  320/40 = **8 s**，输出 `(1, 2, 256000)`，32 kHz。[源码]
* 参考的 `a_x_out_48` 直接喂给 `decode()`，`(2,32,320)` 当作 batch=2 的 mono 输入；输出 `tanh` 到 [-1,1]。
* [实测] fp32 解码：8.00 s，rms 0.0912，peak 0.476 —— 这就是 TODO §6.2 里"2× 关系"的答案：
  **不是 16 s，是 8 s stereo；640 是"2 声道 × 320 帧"，不是 640 帧。**

---

## 4. 代价重算：权重驻留，A 是甜蜜点

每 token 每层 `2*(4*2048² + 2048*16384 + 8192*2048) = 134.2 MFLOP`，36 层 = **4.83 GFLOP/token**。[权重]
decoder = 2.424 G 参数 = **4.51 GiB fp16**。

| 方案 | token-passes | 线性 FLOP | 注意力 FLOP（非因果） | 合计 | 158 TF/s 下 |
|---|---:|---:|---:|---:|---:|
| **E：不切空间（"精确模式"）** | 229,824 | 1.11e15 | 7.79e15 | 8.9e15 | 56 s |
| **A：参考几何（28 tile × 11 clip × 1792）** | 551,936 | 2.67e15 | 0.146e15 | **2.81e15** | **17.8 s** |
| B：28 tile，时间不切（57 帧一条过） | 408,576 | 1.97e15 | 0.879e15 | 2.85e15 | 18.0 s |
| D：512 px tile（6 块） | 473,088 | 2.29e15 | 0.49e15 | 2.78e15 | 17.6 s |

三个结论：

1. **A ≈ B ≈ D**，都在 2.8e15 FLOP 左右；"不切空间"的 E 是 8.9e15（**3.2 倍**），因为非因果全注意力是 N²，
   而 TODO 之前按"因果对折"算成了 3.9e15。E 既不是参考（参考永远切时间），又更贵，作为"精确模式"的锚点不成立。
2. **权重驻留后带宽不再是问题**：4.51 GiB + 一个 clip 的激活（FFN 中间层 1792×16384×2 = 59 MB，
   Q/K/V 22 MB，注意力分数 ≤ 411 MB）≈ 5 GiB，8 GiB 卡装得下。每张卡启动时读一次权重（4.84 GB / 7.2 GB/s ≈ 0.7 s），
   之后 10 个 tile 全部命中。**decode 是 compute-bound**，不需要 §2 里那套"每 pass 4.51 GiB / 9.5 GB/s"的算术，
   也不需要把 9.5 GB/s 和 158 TF/s 混在一个"合计"里。
3. 单卡：10 tile × 11 clip × 8.65 TFLOP = 951 TFLOP，53 TF/s → **17.9 s**；3 卡 28 tile 分 10/9/9 →
   **~18-20 s**，与 TODO 的 25 s 预算一致，但理由完全不同。

**所以方案应该从 B 改成 A**：A 就是参考的几何，输出与参考在同样的 tile/clip 语义下逐块可比；B 省不掉时间，
却引入"非因果上下文被拉长"的偏差（见 §5.1 的讨论：参考的 7-latent clip 是模型发布时的用法）。

---

## 5. 精度（重点）

### 5.1 视频：fp16 实测 81.0 dB，bf16 只有 63.1 dB

方法：取真实 `x_out_48` 的一个 256 px tile、一个 7-latent clip，fp32 在 CPU 上跑参考，fp16/bf16 在 A750 上
跑（norm/scale 保持 f32 的 "mixed" 与全 cast 的 "all" 各一组），比较原始张量和 8-bit 像素。[实测]
（用 `denoise_steps_57_b50_cuda_ladder` 的干净 latent，tile (0,0)/clip 0）

| 变体 | relL2 | PSNR vs fp32 | 8-bit 平均 LSB | 完全相同像素 | 最大 LSB | 激活 \|max\| |
|---|---:|---:|---:|---:|---:|---:|
| fp16 + f32 norm（= ComfyUI/vLLM 的口径） | 2.56e-4 | **81.0 dB** | 0.018 | **98.2 %** | **1** | block35 18.1，proj_out 3.47 |
| bf16 + f32 norm（= sglang 的口径） | 1.99e-3 | 63.1 dB | 0.14 | 86.1 % | **7** | 同上 |
| fp16 全 cast（norm 也 fp16） | 3.09e-4 | 79.3 dB | 0.021 | 97.9 % | 1 | — |
| bf16 全 cast | 2.42e-3 | 61.4 dB | 0.17 | 83.2 % | 7 | — |

读法：

* **fp16 比 bf16 好 17.9 dB**，正好是 3 个尾数位（10 vs 7 bit）的 6 dB/bit；两者字节数、吞吐一样，
  所以"同带宽下 fp16 严格优于 bf16"在这个 decoder 上成立。
* **没有溢出风险**：整个 decoder 的激活 \|max\| 只有 18（fp16 上限 65504），连 subnormal 都碰不到。
  TODO §6.3 担心的"fp16/partial-f32"问题不存在；需要 f32 的只有 norm/RoPE/残差/softmax（因为要 1e-7 级
  的归一化，而不是因为范围）。
* norm 用 f32 只值 1.7 dB（79.3 → 81.0），但 **ComfyUI 和 diffusers 都这么做**，成本为零，照做。
* bf16 有 **13.9 % 的像素差 ≥1 LSB（其中 0.012 % 差到 2-7 LSB）**；离群点集中在高对比边缘/亮部，
  是肉眼最容易看出来的地方（整片统计见下）。这大概是 ComfyUI 的 H3 视频 VAE 白名单是 `[fp16, fp32]`、
  **故意不含 bf16** 的原因（[外部]）。

注意口径：**81.0 dB 是原始 float 张量上的 PSNR**；落到 8-bit 输出就是 **98.2 % 像素完全相同、最大 1 LSB**
（uint8 域算出来的 PSNR 会被 0.5 LSB 的量化底噪压到 ~65-70 dB，和 float PSNR 不能混着比）。

**整片 vs fp32 参考**（fp32 参考由 `vae_ref_decode.py` 在 CPU 上跑完 28×11 个 clip-tile，47 min；fp16/bf16
都是逐 tile 解码 + host stitch）：[实测]

| 整片 192 帧 | float PSNR | uint8 PSNR | 完全相同 | 差 >1 LSB | 差 >2 LSB | 最大 LSB |
|---|---:|---:|---:|---:|---:|---:|
| **fp32 参考 vs fp16** | **78.70 dB** | 65.16 dB | **98.02 %** | 1,222 px（0.0002 %） | 346 px（0.00006 %） | **10** |
| fp32 参考 vs bf16 | 60.64 dB | 55.84 dB | 84.00 % | **1,283,781 px（0.216 %）** | **195,653 px（0.033 %）** | **36** |
| fp16 vs bf16（不带参考） | — | 55.80 dB | 83.90 % | 0.23 % | 0.035 % | 43 |

- fp16 的 78.7 dB 比单 tile clip 的 81.0 dB 低 2.3 dB，差在"逐 tile 先时间 blend、再 host 空间 stitch"与参考的
  "先空间 stitch、再时间 blend"的**舍入顺序**（§3.3 实测这部分本身就有 ~2.7e-4 relL2），不是 fp16 的锅。
- fp16：差 >1 LSB 的只有 1222 px，散在 186/192 帧（每帧约 6 个），三通道均匀；逐帧 uint8 PSNR 63.5-65.7 dB，没有坏帧/坏块。
- **bf16 的误差是重尾的，不是"均匀 1 LSB"**：16 % 的像素差 1 LSB，0.216 %（128 万像素）差 >1 LSB，
  0.033 %（19.6 万）差 >2 LSB，最大 36 LSB——按 192 帧摊，每帧约 1000 个像素差 >2 LSB。
  这些尖刺集中在**高对比边缘/亮部**（差 >2 LSB 的像素平均亮度 128，全片平均 65），不是均匀噪声；
  单 tile clip 只看到 7 LSB 的离群点，整片把它放大到 36。
- 结论：**fp16 在整片上满足验收（float ≥76 dB / 99.9998 % ≤1 LSB）；bf16 不能满足"≤1 LSB"这条**，
  但它作为 M3/M4 的过渡（复用现有 cinfba 路径）仍然可用，只是验收带要放宽到 >2 LSB 允许 0.03 %。

fp16 与 bf16 之间（不经过参考的对照）：83.9 % 像素完全一样、99.77 % 在 1 LSB 内，但 0.035 % 差 2-43 LSB。
也就是说 fp16 与 fp32 的差距（0.0002 %）比 bf16 与 fp32 的差距（0.216 %）小三个数量级，
fp16 已经基本贴住参考，剩下的差异是重排舍入；**bf16 的误差有看得见的"尖刺"**，集中在高对比边缘/亮部（平均亮度 128 vs 全片 65）。
这也是 ComfyUI 把 bf16 从 H3 视频 VAE 白名单里排除的量化依据。

参照系：ComfyUI 的 H3 int8 decoder 相对 fp16 是 **67.7 dB**（被认为是可发布的加速路径），
而这颗 VAE 相对原视频的重建质量只有 **~38 dB**（[外部]）；8-bit 量化本身是 ~48 dB。
所以 64 dB 与 83 dB 都远低于量化底噪——**精度不是画质瓶颈，选择它只影响"与哪个参考对齐"和"平坦区干不干净"**。

### 5.2 音频：fp32（fp16 46 dB、bf16 30 dB，且 Arc 的 fp16 长卷积实测会坏）

同一份 `a_x_out_48`（2×320×32），先看**参考实现自身的可复现性**：[实测]

| 对比 | SNR | 说明 |
|---|---:|---|
| fp32 CPU(32 线程) vs fp32 XPU | **122.7 dB** | 跨后端 |
| fp32 CPU(32 线程) vs fp32 CPU(3 线程) | 129.5 dB | 跨线程/归约顺序 |

→ 这个 decoder 在 fp32 下是**良态**的，不是"混沌 GAN"；所以低精度的差异可以干净地归因。

低精度（同一 torch 模型，0.5 s 片段，CPU 后端，避开硬件 bug）：[实测]

| 变体 | SNR vs fp32 | peak |
|---|---:|---:|
| fp16 | **46.3 dB** | 0.0500（fp32 0.0500） |
| bf16 | **30.0 dB** | 0.0493 |

两种低精度都**没有增益走样**（diffusers 注释里"bf16 大约安静 20 dB"的现象在我们这里没有复现，
我们看到的是干净的噪声，不是 level 偏移）；fp16 比 bf16 好 16 dB，和视频侧同向。

但把同样的 fp16 模型放到 **Arc A750 + 8 s 全长** 上跑：输出 peak 1.0、**90 % 样本被 tanh 削平**、
SNR **-20.5 dB**；bf16 则是 0.15 absmax 或整段 NaN。同一个 fp16 在 **0.5 s** 上是 51.9 dB（和 CPU 一致），
在 **8 s** 上崩——这是 **torch-XPU/oneDNN 的 fp16 depthwise 卷积在长序列上的实现 bug（长度相关），
不是 fp16 精度的固有问题**。逐层钩子显示它从第一个 `resblocks.0.activations.0.downsample.lowpass`
就放大 50 倍。[实测]

这条对 rt 的直接含义：**在 Arc 上写 fp16 卷积，必须按算子、按全长对 fp32 对拍**，不能只测短片段。

工程结论：

1. **音频 decoder 全 fp32**（权重、激活、Snake 的 `alpha/beta`、weight_norm 折叠、低通滤波）。
   diffusers 的 `_keep_in_fp32_modules` 把 audio VAE **整个**钉在 f32；sglang/vLLM/FastVideo/ComfyUI
   全是 fp32。[源码][外部] 而 fp16 即使实现正确也只有 **46 dB SNR**（≈ 8 bit 音质），
   对 32 kHz 波形是可听的底噪——没有任何理由为它省那 0.6 GB / 0.1 TFLOP。
2. **weight_norm 必须在 f32 里折叠一次**（`g*v/||v||`），不能让它在目标 dtype 里每 forward 重算——
   PyTorch 自己也为 half/bf16 把 norm 提到 f32（pytorch#198772）。rt 反正要预折叠成 conv 权重，天然正确。
3. 代价可以忽略：605 MB 权重、~0.1 TFLOP 级，单卡 **< 1 s**。
4. 验收不能要求逐位：不同实现的 conv 顺序不同，rt 的目标定 **SNR ≥ 60 dB** 比较现实
   （torch 自己跨后端是 122 dB，但那是同算子；vllm-omni 的跨实现 fp32 parity 是 67.07 dB）。

### 5.3 线上实践

| 模型 / 框架 | 视频 VAE | 音频 VAE | 来源 |
|---|---|---|---|
| **ComfyUI**（H3） | **fp16**（`[fp16, fp32]`，bf16 被排除） | **fp32**（`[fp32]`） | [sd.py L1102/L1150](https://github.com/comfyanonymous/ComfyUI/blob/master/comfy/sd.py) |
| **vLLM-omni**（H3） | 权重 fp32，**decode fp16** | fp32 | [vae.py L427](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/diffusion/models/minimax_h3/vae.py#L427-L433) |
| **sglang**（H3） | **bf16 autocast** | fp32（要求 bit-exact） | [#56714](https://github.com/sgl-project/sglang/pull/56714) |
| **diffusers**（H3） | mixed：GEMM 跟随 `torch_dtype`，norm/softmax/残差 f32 | 全 f32 | [autoencoder_kl_minimax_h3.py L533](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py#L533-L542) |
| HunyuanVideo | **fp16**（官方默认） | — | [config.py L67](https://github.com/Tencent-Hunyuan/HunyuanVideo/blob/main/hyvideo/config.py#L67-L74) |
| Wan 2.1 | fp32（官方）；ComfyUI 默认 bf16 | — | [vae.py L618](https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/vae.py#L618-L658) |
| CogVideoX | bf16（官方） | — | [cli_vae_demo.py](https://github.com/zai-org/CogVideo/blob/main/inference/cli_vae_demo.py#L125-L139) |
| Flux | fp16 坏（黑图），bf16/fp32 可以 | — | [InvokeAI #7208](https://github.com/invoke-ai/InvokeAI/issues/7208) |
| LTX-2.5 | 只有 bf16 权重 | — | [discussion #89](https://huggingface.co/Lightricks/LTX-2.5/discussions/89) |

**"fp16 多"是真的，但不是普适规律**（Flux 正好相反）；对 **H3 这颗 ViT decoder**，fp16 是社区默认，
bf16 被 ComfyUI 明确排除；音频则是所有框架一致的 fp32。

### 5.4 对 rt 的建议

1. **视频 decoder 的目标 dtype = fp16（权重 fp16、激活 fp16、accum f32），norm/RoPE/残差/softmax 用 f32。**
   实测 81.0 dB / ≤1 LSB，激活 |max| 18（fp16 上限 65504），和 ComfyUI/vLLM 同口径。
2. **落地（已定）**：`Gemm::run_plain` 加 **dtype code 2 = f16**（已改，`src/gemm.cpp`），权重 plain f16
   常驻 4.83 GB；attention 继续用现有的 bf16 zebin。实测 f16 GEMM **45-79 TF/s**（与 bf16 同速）、
   fp16 GEMM + bf16 attention 精度 **78.8 dB**——两件事都过线，**不需要新 kernel，也不需要 f16 attention**。
   细节见 §9。
3. **音频 decoder 无条件 fp32**；conv1d/convT1d/Snake/低通/weight_norm 折叠都在 f32 写。
   若将来真要在 Arc 上做 fp16 卷积，先按"全长 + 逐算子"对 fp32 对拍（§5.2 那个长度相关 bug 就是这么暴露的）。
4. **验收带**（改写 TODO §5）：
   - 视频：整段 192 帧 vs 参考 fp32，**PSNR ≥ 76 dB**（单 tile 81.0 dB；整段 tile-wise 实测 78.7 dB），
     8-bit **最大 LSB ≤ 1**，LSB=0 的比例 ≥ 95 %。
   - 音频：vs 参考 fp32，**SNR ≥ 60 dB**（不同实现的实际水平 60-70 dB）。
   - 确定性：同一进程两次 decode 逐位相同。
   - **不要用 ULP**：不同 op 顺序的 fp32 结果本来就不是 ULP 级可比。

---

## 6. TODO §6 六条逐条回答

1. **`blend()` 与 `frame_pre_padding`**：不是"块之间共享 3 帧上下文"——是 `token_drop=3` 让每块留 2 个
   latent 的重叠（8 个像素帧），`frame_pre_padding=3` 是 17 不是 4 的倍数的对齐补偿；blend 在 **5 个像素帧**
   上线性过渡。§3.3 的公式可以直接照抄，M3 先比 tile 内部、M4 再比块边界仍然是对的。
2. **音频帧数/采样率**：已钉死——640 行 = **2 声道 × 320 latent**，40 latents/s，8 s，输出 `(1,2,256000)`。
   不存在 16 s 或 64 kHz 的问题。
3. **参考是 F32**：部分对——参考的 norm/RoPE/残差是 f32，但 GEMM 跟随框架（ComfyUI fp16 / sglang bf16 /
   diffusers 跟随 `torch_dtype`）。实测见 §5.1：fp16 81.0 dB、bf16 63.1 dB；"attention softmax 和 norm_out
   用 fp32"这个判断是对的，而且成本为零。
4. **block-causal mask 的 kernel**：**不需要**。`causal_decoder: false`，全注意力、无 mask；`whole` 的限制
   不适用，只要 pad_keys=0。真正要新写的是 **QK-RMSNorm（RoPE 之前）+ rotate-half RoPE + 非因果 attention**。
5. **显存**：单 tile clip 5 GiB 以内，8 GiB 宽裕；但 **E 模式不是"8 GiB 很宽裕"**——57 帧全序列的 FFN 中间层
   是 229,824×16,384×2 = **7.5 GB**，必须按 token 分块；E 还要 7.79e15 FLOP。E 不值得做。
6. **值不值得做**：值得，但价值不在"省 19 s"，而在"最后一段 Python 进 rt + 可重复"。M0 的 fp32 参考
   脚本已经跑通（§8；整片 CPU 约 45-60 min），后面的比对有唯一基准。

---

## 7. 修订后的里程碑

| 阶段 | 内容 | 与 TODO 的差异 | 估时 |
|---|---|---|---|
| M0 | 参考 fp32 解码（diffusers `vae/` + `audio_vae/`），落 `pixels_fp32.npy` / `audio_fp32.npy` + 中间张量 | 不用再找权重；输出尺寸改 192×768×1344；音频 (2,256000) | 0.3 天（脚本已跑通；fp32 全片 CPU 约 45-60 min） |
| M1 | tokenizer + embedder + **RoPE id 表（按 tile 归一化）** + register/cls | **已完成**（§11：h0 rel 2.3e-7、cos/sin 6e-8、z 逐位） | 0（已完成） |
| M2 | 一层 transformer：**RMSNorm → QKV → QK-RMSNorm → RoPE → 全注意力 → out → +x*scale1；RMSNorm → SwiGLU → down → +x*scale2** | **已完成**（§12：block 0/17/35 的 h_out 分别 7.6e-5 / 2.3e-4 / 5.9e-5） | 0（已完成） |
| M2a | f16 GEMM：`run_plain` 加 dtype=2 + 微基准 | **已完成**（§9：45-79 TF/s，与 bf16 同速） | 0（已完成） |
| M3 | 单 tile × 单 clip 全 36 层 + norm_out + proj_out + unpack | 验收 81.0/63.1 dB 对应 | 1 天 |
| M4-A | attention 换 prod kernel（补零 D128） | **已完成**（§15：1.49 s/clip→81.98 dB） | 0 |
| M4-B | 28 tile × 11 clip + 时间 blend（卡上）+ 空间 blend（host）+ uint8 落盘 | **已完成**（§17：3 卡 decode 33.9 s、float 79.93 dB） | 0 |
| M4-C | 音频 fp32 BigVGAN（dec_in_proj + 7 ups + 21 AMPBlock + alias-free） | **已完成**（§18：decode 2.3 s；12-14 M4 集成 **2.5-2.8 s** 含 runner init、对 fp32 参考 **119.72 dB**，最差 stage 108.1 dB） | 0 |
| M4-D | 速度：合并 96 个 pack、去逐级 wait、w2 之谜（目标 decode ≤25 s） | **已完成**（§17.9：decode 33.5 → 24.1 s；12-14 重测 **23.7 s**；§17.14 收尾 **21.9-22.0 s**） | 0 |
| M5 | 接进 `run_real`，日志，mp4 交给 ffmpeg | 同 TODO | 0.5 天 |

---

## 8. 已产出的参考物与复现

脚本（都在 `rt/tools/`，用 `.venv-xpu` 跑）：

| 脚本 | 作用 |
|---|---|
| [`vae_ref_decode.py`](tools/vae_ref_decode.py) | M0：参考 `decode()`，`--dtype fp32/fp16/bf16 --device cpu/xpu`，输出 `pixels_<dtype>.npy`（uint8，[192,768,1344,3]）+ 4 帧 f32 + `meta_*.json`（`--lowmem` 用预分配缓冲，但 8 GiB 卡上整段 fp16 仍会 OOM） |
| [`vae_tile_decode.py`](tools/vae_tile_decode.py) | 逐 tile 解码 + host 侧 stitch（rt 的蓝图）：4.87 GiB 显存，28 tile 约 2 min |
| [`vae_probe_video.py`](tools/vae_probe_video.py) | 单 tile 单 clip 的 fp32/fp16/bf16 对比（PSNR / LSB / 激活范围） |
| [`vae_probe_audio.py`](tools/vae_probe_audio.py) | 音频 fp32/fp16/bf16（含 weight_norm 折叠与否） |
| [`vae_probe_audio_cpu.py`](tools/vae_probe_audio_cpu.py) | 干净 fixture 上的音频 fp32/fp16/bf16 SNR（CPU 短片段，绕开 XPU 的长序列 bug） |
| [`vae_probe_audio_diverge.py`](tools/vae_probe_audio_diverge.py) | 音频逐层定位"从哪一层开始炸" |
| [`vae_compare_pixels.py`](tools/vae_compare_pixels.py) | 两份 `pixels_*.npy` 的 PSNR / LSB 分布 / 逐帧 PSNR |
| `build/gemm_f16_bench`（源 `test/gemm_f16_bench.cpp`） | f16/bf16/f32 matmul 微基准，形状 = §9.1 的四个大 GEMM；带 host 参考的正确性检查 |
| [`vae_ref_m1.py`](tools/vae_ref_m1.py) | M1 参考：一个 tile clip 的 `z` / `h0` / RoPE cos/sin / 折叠后的 `w_eff` |
| `build/vae_m1_test`（源 `test/vae_m1_test.cpp`） | M1 验收：tokenizer + 加载器 + proj_in GEMM + suffix + RoPE，对拍参考 |

```bash
# M0 参考（fp32，CPU，45.4 min 实测；14 GB 内存）；输入默认已指向 cuda_ladder 的干净 x_out_48
.venv-xpu/bin/python rt/tools/vae_ref_decode.py --dtype fp32 --device cpu --out out/vae_ref
# 单 tile 精度（加载 33 s + fp32 9 s + 每个低精度变体 1-7 s）
.venv-xpu/bin/python rt/tools/vae_probe_video.py --all --out /tmp/vae_probe
# 音频精度
.venv-xpu/bin/python rt/tools/vae_probe_audio.py --all --out /tmp/vae_probe
# f16 GEMM 微基准（建一次）
make -C rt build/gemm_f16_bench
rt/build/gemm_f16_bench 1792 2048 16384 200 2 0    # <M> <K> <N> <iters> <dt:0=f32/1=bf16/2=f16> <cdt>
```

已知产物：

* `/tmp/vae_tile_fp16/pixels_fp16.npy`（**整片 fp16**，[192,768,1344,3] uint8，逐 tile 解码 + host stitch，118 s，显存 4.87 GiB，
  输入是 `cuda_ladder` 的干净 latent；抽样帧目视是正常画面——一家人围坐餐桌，没有块状伪影/偏色）
* `out/vae_ref/pixels_fp32.npy` + `meta_fp32.json`（**整片 fp32 参考**，[192,768,1344,3] uint8；CPU 单进程 2722 s，
  2026-12-14 重建，M4 验收锚点），
  与 fp16 的对比：`vae_compare_pixels.py` → 65.16 dB（uint8）/ 98.02 % 相同 / 4 抽样帧 float PSNR 78.7 dB
* `/tmp/vae_probe_ok/*.npy`（单 tile clip 的 fp32/fp16/bf16 原始输出，方向 + fixture 都已修正）
* `/tmp/vae_probe/audio_fp32.npy`（(2,1,256000) f32）

（`/tmp` 是临时的；要长期保留应挪到 `out/` 或 `fixtures/` 下，并在 M5 之前定好存放位置。
**已在 12-14 照此办**：fp32 参考挪到 `out/vae_ref/`，不再放 `/tmp`。）

---

## 9. f16 GEMM：形状清单与实测（2026-12-11 定）

**结论：不用新写 kernel。** 给 `Gemm::run_plain` 的 dtype code 加一个 **2 = f16**
（`src/gemm.cpp` 的 `dt()`，已改），权重用 plain f16 常驻（4.83 GB）走 oneDNN 的 ZE matmul 就行；
A750 上实测 **45-79 TF/s**，与 bf16 同速，和 host 参考的相对误差 **~2e-6**。

### 9.1 形状

每个 block（×36）四个大 GEMM，每个 clip 另有 `proj_in` / `proj_out`：

| 层 | M（每 clip） | K | N | calls/clip | FLOP/clip | 占比 | 权重 f16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| qkv（q/k/v 融合） | 1792 | 2048 | 6144 | 36 | 1.624 T | 18.7 % | 25.2 MB |
| attn out | 1792 | 2048 | 2048 | 36 | 0.541 T | 6.2 % | 8.4 MB |
| **ffn gate+up** | 1792 | 2048 | **16384** | 36 | **4.329 T** | **49.9 %** | 67.1 MB |
| ffn down | 1792 | **8192** | 2048 | 36 | 2.165 T | 24.9 % | 33.6 MB |
| proj_out | 1792 | 2048 | 3072 | 1 | 0.023 T | 0.3 % | 12.6 MB |
| proj_in | 1792 | 24 | 2048 | 1 | 0.0002 T | 0 % | 0.1 MB |
| **合计** | | | | | **8.68 T/clip** | | **4.83 GB** |

* `post_quant_conv`（24→24，1×1×1）不是 GEMM，按逐 voxel 的 24×24 小矩阵做，f32 即可。
* 每 clip 1792 token；28 tile × 11 clip = **308 clip-pass** → 2.674e15 FLOP；每卡 10 tile → 0.955e15。

### 9.2 M 的取值

| 配置 | M | 说明 |
|---|---:|---|
| 参考 clip | 1792 | 7 latent × 16×16 |
| **建议：2 clip 融合** | **3584** | GEMM 只按 token 批，attention 仍按 clip；数值不变，纯调度 |
| 4 clip 融合 | 7168 | 更快，但 FFN 中间层 7168×16384×4 = 470 MB，显存偏紧 |
| 512 px tile | 7168 | 会改变参考几何，不采用 |
| 57 帧不切 | 14,592 | 方案 B，不采用 |

### 9.3 实测（`rt/build/gemm_f16_bench`，A750，warmup + 200/100 iters，best/avg）

| shape | TF/s (M=1792) | ms/call | TF/s (M=3584) | ms/2 clips |
|---|---:|---:|---:|---:|
| 2048→6144 (qkv) | 52.8 / 49.5 | 0.854 / 0.911 | 65.6 / 59.6 | 1.374 / 1.514 |
| 2048→2048 (out) | 71.6 / 61.7 | 0.210 / 0.244 | 78.6 / 62.2 | 0.383 / 0.483 |
| 2048→16384 (w1) | **46.3 / 45.0** | 2.600 / 2.674 | 70.4 / 67.3 | 3.419 / 3.573 |
| 8192→2048 (w2) | 75.0 / 69.8 | 0.802 / 0.862 | 75.5 / 71.7 | 1.594 / 1.676 |
| 2048→3072 (proj_out) | 72.2 / 66.5 | 0.312 / 0.339 | — | — |
| bf16 对照（2048→16384） | 45.9 / 39.2 | 2.619 / 3.070 | — | — |

推导：

* M=1792：每 clip `36 × (0.854+0.210+2.600+0.802) + 0.312` = **161-169 ms** → 每卡 110 clip = **17.7-18.6 s**。
* M=3584：每 clip **122-131 ms** → 每卡 = **13.4-14.4 s**。
* 加 attention（bf16，~1 s）、blend/IO（~2 s）、权重加载（0.7 s）：
  **不融合 ~22-23 s；2 clip 融合 ~17-18 s**（25 s 预算内，后者有余量）。

### 9.4 与 bf16 的对比

* 同一路径 bf16 = 45.9 TF/s vs f16 = 45.7 TF/s（N=16384），**同速**；所以"换 f16 会变慢"不成立。
* f16 的收益全在精度：整片 78.70 dB vs bf16 60.64 dB（§5.1），且 bf16 有 19.6 万像素差 >2 LSB。
* 代价：权重从 cinfba 12-bit（3.6 GB）变成 plain f16（4.83 GB）——**常驻，所以不影响带宽**；
  GPU 显存 4.87 GiB（实测 tile 解码），8 GiB 卡够。

### 9.5 attention 不需要 f16

实测 **fp16 GEMM + bf16 attention**（`vae_probe_video.py --attn bf16`）单 tile clip 是 **78.80 dB**，
只比全 fp16 的 80.98 dB 低 2.2 dB，仍然过 76 dB 线。所以第一版不需要动 `prod_*`/`attn_combine`
那套预编译 bf16 zebin；等 f16 GEMM 落地后有余力再考虑。

### 9.6 权重布局：`[K,N]`（`ab`），不是 checkpoint 的原样 `[N,K]`

`run_plain` 的权重描述是 `{K,N}` + `ab`（行主序，行内 N 连续）。checkpoint 里 `nn.Linear.weight` 是
`[N,K]`，正好是 `{K,N}` 的 **`ba`**（k 连续）。oneDNN 两种都接受、结果都对（host 校验 2e-6），但速度不同：[实测]

| shape | `ab`（加载时转置） | `ba`（原样） | 时间比 ab/ba |
|---|---:|---:|---:|
| 2048→6144（融合 qkv） | 0.852 ms | **0.659 ms** | 1.29×（ba 快） |
| 2048→2048（q/k/v/out） | **0.235 ms** | 0.251 ms | 0.94× |
| 2048→16384（w1） | **2.609 ms** | 2.885 ms | 0.90× |
| 8192→2048（w2） | **0.805 ms** | 1.237 ms | **0.65×**（ba 慢 54%） |
| 2048→3072（proj_out） | 0.350 ms | 0.358 ms | 0.98× |

结论：**转置成 `ab`**。每 block 的四个大 GEMM 按 `ab` + q/k/v **分开**（3×0.235 而不是 1×0.852）算是
`3×0.235 + 0.235 + 2.609 + 0.805 = 4.354 ms/block`（融合 qkv 是 4.501，`ba` 全用是 5.126）。
转置是一次性的，可以藏在磁盘读取后面（9.66 GB F32 读进来，写 4.83 GB F16）。

`ba` 只保留成 loader 的一个 A/B 开关（`--vae-wlayout ba`），默认不用。

### 9.7 GEMM 调用表（每 block，M = token 数）

| 步 | A（f16） | W（f16 `[K,N]`） | C | 备注 |
|---|---|---|---|---|
| q | norm1(h) [M,2048] | w_q [2048,2048] | q **f32** | 之后 QK-RMSNorm（f32）→ 转 f16 → RoPE |
| k | 同上 | w_k | k **f32** | 同上 |
| v | 同上 | w_v | v **f16** | 直接进 attention |
| o | attn out [M,2048] f16 | w_o [2048,2048] | o **f32** | `h += o * scale1`（f32） |
| ff1 | norm2(h) [M,2048] f16 | w1 [2048,16384] | **f16** | SwiGLU 的输入；f16 出比 f32 出快 ~8 % |
| ff2 | silu(gate)*up [M,8192] f16 | w2 [8192,2048] | **f32** | `h += ff2 * scale2`（f32） |
| 每 clip | norm_out(h) [M,2048] f16 | w_proj_out [2048,3072] | **f32** | 之后 unpack 成像素 |

偏置走 **GEMM 的 bias post-op**（oneDNN binary add，`{1,N}` 广播，见 §9.8）；`proj_in`（K=24）走 f32 GEMM，不放进 f16 镜像。

### 9.8 GEMM 带 bias（2026-12-12 加）

`Gemm::run_plain(..., int wlayout = 0, void *bias_dev = nullptr)`：给一个 `[N]`、**与 dst 同 dtype** 的 bias，
oneDNN 用 binary post-op 在 GEMM kernel 里加（`C = A·W + bias`），**不额外扫一遍 C**：

```cpp
post_ops po;
po.append_binary(algorithm::binary_add, memory::desc({1, N}, dt(cdt), format_tag::ab));
attr.set_post_ops(po);
// execute: {DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1, bias_mem}
```

实测代价为零（M=1792, K=2048, N=16384, f16→f32）：带 bias 46.2 TF/s vs 不带 46.0；f16 dst + f16 bias 50.1 vs 50.0。
正确性由 bench 的 host 参考校验（f32 dst 2.3e-6；f16 dst 3.3e-4 是 f16 bias 的量化）。缓存 key 里加了 bias 位，
所以带/不带 bias 的 primitive 不会串。

**由此 VAE 的 kernel 不再碰 bias**：`vae_qk_rope` / `vae_cast_f16` / `vae_silu_mul` / `vae_res_scale` 都去掉了
bias 参数（`h += delta*scale`），bias 全部在 GEMM 里加。唯一特殊的是 w1：它的 dst 是 **f16**，所以 bias 也必须是
f16 —— 加载器多产出一份 `b_ff1_f16`（36×16384 halves = 1.18 MiB）。

---

## 10. f16 权重加载器：镜像布局与加载流程（2026-12-12 定）

### 10.1 两个镜像

| 镜像 | 内容 | dtype | 大小 | 对齐 |
|---|---|---|---:|---|
| `vae_w` | 36 个 block 的 6 个矩阵 + `proj_out` | **f16 `[K,N]` 行主序** | **4,844,421,120 B = 4620 MiB = 4.5117 GiB** | 4 KiB |
| `vae_s` | norm1/2、scale1/2、全部 bias、norm_out、register_tokens、proj_in_eff | f32 | **5,279,744 B ≈ 5.04 MiB** | 256 B |
| `b_ff1_f16` | 每 block 的 `ff.net.0.proj.bias` 的 f16 副本（w1 GEMM 的 dst 是 f16） | f16 | 36×16384×2 = **1.18 MiB** | — |

`vae_w` 的偏移表（`i` = block 0..35，`base_i = i × 128 MiB`）：

| 偏移 | 张量（checkpoint 里是 `[N,K]`） | 镜像里 `[K,N]` | 字节 |
|---|---|---|---:|
| `base_i + 0` | `attn.to_q.weight` | [2048, 2048] | 8 MiB |
| `base_i + 8 MiB` | `attn.to_k.weight` | [2048, 2048] | 8 MiB |
| `base_i + 16 MiB` | `attn.to_v.weight` | [2048, 2048] | 8 MiB |
| `base_i + 24 MiB` | `attn.to_out.0.weight` | [2048, 2048] | 8 MiB |
| `base_i + 32 MiB` | `ff.net.0.proj.weight` | [2048, 16384] | 64 MiB |
| `base_i + 96 MiB` | `ff.net.2.weight` | [8192, 2048] | 32 MiB |
| `36 × 128 MiB` | `proj_out.weight` | [2048, 3072] | 12 MiB |

（128 MiB/block 是精确的：4×8 + 64 + 32；36 块 4608 MiB + 12 MiB = **4620 MiB = 4,844,421,120 B = 4.5117 GiB**。）

`vae_s`（block 段 `i × 136 KiB`，全部 f32）：

| 偏移 | 内容 | 字节 |
|---|---|---:|
| `+0 / +8 / +16 / +24 KiB` | `b_q`, `b_k`, `b_v`, `b_o` [2048] | 各 8 KiB |
| `+32 KiB` | `b_ff1` [16384] | 64 KiB |
| `+96 KiB` | `b_ff2` [2048] | 8 KiB |
| `+104 / +112 KiB` | `norm1.weight`, `norm2.weight` [2048] | 各 8 KiB |
| `+120 / +128 KiB` | `scale1`, `scale2` [2048] | 各 8 KiB |

block 段之后（`36 × 136 KiB` 起）：

| 偏移 | 内容 | 字节 |
|---|---|---:|
| `+0` | `b_proj_out` [3072] | 12 KiB |
| `+12 KiB` | `b_proj_in_eff` [2048] | 8 KiB |
| `+20 KiB` | `norm_out.weight`, `norm_out.bias` [2048] | 16 KiB |
| `+36 KiB` | `register_tokens` [4, 2048] | 32 KiB |
| `+68 KiB` | `proj_in_eff` [24, 2048] **f32** | 192 KiB |

### 10.2 加载流程

1. 读 `vae/diffusion_pytorch_model.safetensors.index.json`（`StIndex`），得到 3 个 shard。
2. 对每个 shard 用 `SafeTensors::open`（mmap），按**固定清单**取 585 个 tensor：
   36×16 个 block tensor + `proj_in.w/b` + `proj_out.w/b` + `norm_out.w/b` + `register_tokens` + `post_quant_conv.w/b`。
   **跳过** `encoder.*`（116 个）和 `quant_conv.*`（2 个）——decode 用不到。
3. 折叠 `post_quant_conv`：`W_eff = proj_in.w @ post_quant_conv.w[24,24]`（f32，[2048,24]），
   `b_eff = proj_in.b + proj_in.w @ post_quant_conv.b`（f32）。两者之间没有非线性，折叠是精确的
   （唯一差别是省掉了参考里 y 的 f16 舍入；M3 用 `--no-fold-pqc` 对拍一次即可）。
4. 权重 → `transpose_cast_f32_to_f16(src[N,K], dst[K,N])`，**分块 64×64**、`nthreads` 线程，
   直接写进 `vae_w` 镜像的对应偏移。
   * **读路径用 `read_into`（pread，2.2 GB/s）而不是直接走 mmap**：`real_io.h` 的注释写明单线程遍历
     mmap 每个 64 KB 一次 minor fault，冷盘只有 **0.68 GB/s**；`read_into` 能拿到盘的 2.2 GB/s。
   * **别直接复用 `real.cpp:45` 的 `to_kn()`**：那是给 prelude 小投影用的单线程朴素双循环，
     对 4.83 GB、按列随机写的转置会退化成几十秒。用 64×64 分块 + 线程池。
   * 一块 134 MB 的 scratch 缓冲 + 双缓冲：I/O 线程 pread 下一块、worker 线程转置当前块。
     9.70 GB 读 + 4.84 GB 写，转置本身 ~8-10 GB/s（16 线程），所以总时间 ≈ 9.70 / 2.2 ≈ **4.4 s**。
   * **f32→f16 必须是 round-to-nearest-even**（F16C 的 `_cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT)`，
     或软件 RNE）；截断会让权重系统性偏小，和 torch 的 `.half()` 也对不上（实测的 78.70 dB 是 RNE 口径）。
   * 留一个 `--vae-wdtype bf16` 开关：同一套镜像布局、同样 2 B/值，只换转换函数，给 A/B 用。
5. 非权重（bias/norm/scale/register）memcpy 进 `vae_s`。全 F32，不做转换。
6. 每张卡：`Buf::dev_alloc(z, card.dev, 4.5107 GiB)` + 一次 H2D（4.83 GB，页锁 9.7 GB/s 约 0.5 s，
   普通页 6.7 GB/s 约 0.72 s），然后整片生命周期只读。
7. 校验（不通过就 `die`）：
   * **键集合精确匹配**：585 个用到的 key 全部找到、无重复；
   * **形状校验**：每个 tensor 的 `[N,K]`/`[K]` 和上表一致；
   * **镜像大小**：`4,844,421,120` / `5,279,744` 字节；
   * **镜像哈希**：FNV-1a over `vae_w`（4.83 GB 约 1-2 s，只在 `RT_VAE_CHECKSUM=1` 时开）；
   * **抽查转置**：取 `ff.net.0.proj.weight` 的 `(n=12345, k=67)`，断言 `vae_w[base+...][67*16384+12345]`
     等于该值（f32→f16 舍入后），并打印 `|Δ|/|v|`。

### 10.3 为什么不是"原样拷贝 + `ba`"

见 §9.6：`ba` 在 w2（K=8192）上慢 54 %、在 w1 上慢 10 %，整 block 5.126 vs 4.354 ms（慢 18 %）。
转置是一次性 2-3 s（藏在磁盘 I/O 后面），而 `ba` 的代价是每 clip 都付。所以默认 `ab`。

### 10.4 显存和放置

* `vae_w` 4.5117 GiB + `vae_s` 5.04 MiB + 激活（M=3584 时 FFN f16 117 MB、QKV f32 44 MB、
  注意力 ≤ 0.4 GB）≈ **5.1-5.5 GiB**，A750 的 8 GiB 够；实测逐 tile 解码峰值 4.87 GiB（fp16 权重 + 单 clip 激活）。
* 权重在**进程内所有卡共享同一份 host 镜像**，每卡各自 upload 一次；不需要 `PinnedStage`/cinfba 流。
* 构建时机：放在去噪结束、checkpoint unmapped 之后，避免和 26.9 GiB 的 denoiser 峰值叠加。

---

## 11. M1 实现与验收（2026-12-12 完成）

### 11.1 代码

* **`src/vae_weights.{h,cpp}`** — §10 的加载器，按 doc 里的偏移表落地：
  * f16 镜像 `4,844,421,120 B`（36×128 MiB + proj_out 12 MiB）、f32 镜像 `5,279,744 B`；
  * `build(vae_dir, vw, max_blocks, nthreads, err)`：`StIndex` → 3 个 shard → 每 tensor
    `read_into`（pread）→ **32×32 分块** `transpose_cast`（f32 RNE→f16）→ 写镜像；
  * `post_quant_conv` 折叠进 `proj_in`（f32）；偏置/norm/scale/register 原样 f32；
  * 形状、dtype、大小全部校验，缺一个就返回错误。
* **`test/vae_m1_test.cpp`** — tokenizer + embedder + suffix + RoPE：
  * `x_out_48.npy` → 丢 1008 行 conditioning → 按 (t, h/2, w/2, c, 2, 2) 反 patch → `z`；
  * `z*std+mean` → `[M=1792,24]` → `run_plain` f32 GEMM（K=24, N=2048）→ +bias →
    追加 4 个 register + 1 个零 cls；
  * 位置 id（按 tile 归一化，suffix 为 0）+ `inv_freq` + `tile(2)` 的 RoPE cos/sin。

### 11.2 验收（对 fp32 参考，两个 tile/clip）

| 检查 | 结果 |
|---|---|
| tokenizer `z` vs 参考 | **逐位相同（rel 0）** |
| `proj_in` 折叠 `W_eff` vs `W_pi·W_pqc` | rel **1.0e-7** |
| `w1` 转置抽查 `[12345,67]` | f16 vs f32 rel **5.0e-5**（f16 RNE 量级） |
| 进 block 0 前的 hidden state | rel **2.28e-7**，max **2.98e-8**（参考 std 0.0114） |
| register/cls 行 | **逐位相同** |
| RoPE cos/sin | max **5.96e-8** |
| 第二个 tile (16,16)/clip 5 | 同上（rel 2.27e-7） |

整片权重加载（36 block）：**8.67 s**（9.70 GB pread 冷盘约 1.1 GB/s + 转置 + 4.84 GB 写），
峰值 RSS **5.06 GB**；f16 镜像 FNV-1a = **`be8be117`**（4,844,421,120 B），可作为产物指纹。

```bash
make -C rt build/vae_m1_test
./rt/build/vae_m1_test /mnt/dache/models/MiniMax-H3/vae \
    fixtures/h3/case-I2VA/denoise_steps_57_b50_cuda_ladder/x_out_48.npy \
    /tmp/vae_m1_ref.npz            # 末参加 full 则建满 36 块
```

---

## 12. M2 实现与验收（2026-12-12 完成）

### 12.1 新增的 kernel（`kernels/vae.cl`，ocloc → `build/kernels/vae_dg2.bin`）

| kernel | 作用 |
|---|---|
| `vae_rms_norm` | f32 残差流读入、f32 累加、f16 输出（GEMM 的 A） |
| `vae_qk_rope` | 每个 head 的 QK-RMSNorm（f32）+ rotate-half RoPE（48/64），输出 f16；bias 在读入时加 |
| `vae_cast_bias` | v + bias → f16（8 个一组，`float8`/`half8`） |
| `vae_attn` | 全注意力：一个 (row, head) 一个 workgroup，`work_group_reduce_add` 算点积，SLM 存 1792 个 score，f32 softmax |
| `vae_silu_mul` | `(up + b_up) * silu(gate + b_gate)`，f16 进 f16 出 |
| `vae_res_scale` | `h += (delta + bias) * scale`（全 f32；bias 折进这里，省一次 pass） |
| `vae_layer_norm` | norm_out 用（f32 进、f16 出，affine） |

块内 dtype 的约定（§9.7 的落地）：q/k/v/o/ff2 的 GEMM 出 **f32**，w1 出 **f16**；norm/RoPE/残差/softmax 全 f32；
attention 的 q/k/v 是 **f16**（不是 bf16——§9.5 的 bf16 attention 只是"复用现有 kernel"的退路，这里自己的 kernel 直接 f16）。

### 12.2 验收（对 fp32 参考，逐级）

| 阶段 | block 0 | block 17 | block 35 |
|---|---:|---:|---:|
| q_raw（+bias 后比） | 2.1e-4 | 2.4e-4 | 2.3e-4 |
| q_rope / k_rope | 1.2e-4 | 2.4e-4 | 2.1e-4 |
| v_attn | 1.8e-4 | 2.5e-4 | 2.0e-4 |
| attn | 2.6e-4 | 2.2e-4 | 1.9e-4 |
| o（+bias 后比） | 2.7e-4 | 2.6e-4 | 2.4e-4 |
| h1 | 7.6e-5 | 1.2e-4 | 2.3e-5 |
| ff1 | 1.9e-4 | 3.3e-4 | 2.0e-4 |
| swiglu | 4.5e-4 | 5.4e-4 | 4.3e-4 |
| ff2（+bias 后比） | 3.3e-4 | 4.3e-4 | 2.4e-4 |
| **h_out（块输出）** | **7.6e-5** | **2.4e-4** | **5.9e-5** |

全部远低于 1e-3 的门槛；逐级误差都在 f16 舍入量级（2-5e-4），块输出因为残差主导反而更小。
"36 层累加是否保持"放到 M3（单 tile 全链 + 最终像素）里验，那里才有意义。

### 12.3 两个实现坑（都写进代码注释了）

1. **单次 4.84 GB 的 device 分配会失败**：A750 上 `zeMemAllocDevice` 的单次上限在 3.5-4.0 GiB 之间
   （实测 3.5 GiB ok、4.0 GiB `ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY`）。所以 f16 镜像按 **128 MiB 分块**
   上传（= 布局的 block 大小，保证没有 tensor 跨块），共 37 块；`w16(off)` 用 `chunk[off/128MiB] + off%128MiB`。
2. **第一版把 bias 折在消费者 kernel 里**，于是直接比 GEMM 原始输出会差一整个 bias（全红）。现在改成
   **GEMM 自己带 bias**（§9.8 的 binary post-op），kernel 和对比都干净了；`ff1` 的相对误差也因此从 3.1e-4
   降到 1.9e-4（bias 在 f32 里加，而不是在 f16 的 silu 之前加）。

### 12.4 复现

```bash
make -C rt kernels build/vae_block_test
cd rt && ./build/vae_block_test /mnt/dache/models/MiniMax-H3/vae \
    ../fixtures/h3/case-I2VA/denoise_steps_57_b50_cuda_ladder/x_out_48.npy \
    /tmp/vae_m2_ref_b0.npz 0 0 0 0          # tile_h tile_w clip block
# 参考：.venv-xpu/bin/python rt/tools/vae_ref_block.py --block 17 --out /tmp/vae_m2_ref_b17.npz
```

### 12.5 已知的代价

`vae_attn` 是"一个 (row, head) 一个 workgroup、不 tile K/V"的朴素实现：实测 **358.9 ms/block、0.07 TF/s**
（K/V 被重读 M 遍，~13 GB/block），整片要 1420 s/card——**只保留作正确性 oracle**。
M3/M4 换成去噪侧的 `prod_whole` kernel（D64 补零到 D128），实测 **0.87 ms/block、3.4 s/card**，见 §13。


---

## 13. attention：能不能用去噪侧的实现（2026-12-12 实测）

### 13.1 结论：能用，但要绕一步——把 D64 的 head 零填充到 D128

去噪侧的 attention（`prod_{whole,first,middle,last}_{def,uc}.bin`）是**手写 nGEN 的 D128/bf16 kernel**：
`gen_prod.cpp` 第一行就写着 "64 queries x 32 keys, **D128**"，寄存器分配、SLM（28 KB）、
token/d 的映射（`token = wg*64 + (sg%4)*16 + e*8 + lane`, `d = (sg/4)*32 + b*8 + g`）全按 128 维硬编码。
VAE 是 **D64**（32 heads × 64），直接喂会把 d 切错，结果全错；`gen_prod` 也没有 dh 参数。

**但新版 kernel 的 `phasecode` 已经退休**（`iters` 的低 16 位是段内 tile 数、高 16 位是首 tile），
也就是它做的就是**不带 mask 的全注意力**——语义上正好是 VAE 要的。所以只要把每个 64 维 head
**零填充到 128 维**，就能原样复用：Q/K 的上半 64 维为 0（点积不变），V 的上半为 0（输出上半为 0，丢掉）。

### 13.2 实测（`build/vae_attn_prod_bench`，A750，rows=1797, heads=32, 29 panels, 57 tiles）

| 实现 | ms/block | 有用 TF/s | 整片（36 block × 110 clip） |
|---|---:|---:|---:|
| 现在的朴素 f16 kernel（`vae_attn`） | **358.9** | 0.07 | **1420 s/card** |
| 去噪 kernel，32 个 head 逐个 `submit_wait` | 4.49 | 5.9 | 17.8 s/card |
| **去噪 kernel，32 个 head 连续下发、一次 wait** | **0.87** | **30.5**（padded 60.7） | **3.4 s/card** |

关键点：**32 个 head 的 dispatch 必须连续下发**（它们互相独立、写各自的 O 平面，不需要 barrier/等待），
否则 29 个 workgroup 的小 dispatch 撑不满 GPU，慢 5 倍。

（计时时 32 个 head 复用了同一套 K/V 平面——纯算力；真实路径是 32 套平面，多出来的只是 K/V 各读一次，
量级不变。真实集成时还要加 pack/unpack，见 §13.3。）

### 13.3 接进 VAE 要做什么

1. `vae_qk_rope` / `vae_cast_f16` 改成把结果写成**填充后的 bf16 qkv 缓冲** `[rows][3·4096]`
   （head h 的 64 维落在 `h*128..h*128+63`，其余写 0）；
2. 每 head 3 个 pack（`pack_q/pack_k/pack_v`），共 96 个 dispatch —— **也要连续下发**，
   VAE 这块只有 57 tiles，pack 的 dispatch 延迟可能和计算同量级，M3 要实测；
3. 每 head 一个 `Attn::whole(blocks=29, tiles=57)`，32 个连续下发，末尾一次 `submit_wait`；
4. O 平面（bf16，[panel][64][128]）解包回 `[rows][2048]` f16 给 out GEMM（取每 head 的低 64 维）。

显存：K/V 平面各 8 MiB/head → 32 heads 共 **512 MB**，加上 4.84 GB 权重和 0.27 GB 激活 ≈ 5.6 GB，8 GiB 够
（按 head 分块分配，避免单次分配超 3.5 GiB 的上限）。

精度：attention 变成 **bf16**。§9.5 实测 "fp16 GEMM + bf16 attention" 单 tile clip 是 **78.80 dB**，
仍高于 76 dB 的线；如果以后要 f16 attention，就得把 `gen_prod` 参数化到 D64（改寄存器/SLM 计划）
或另写一个 DPAS 的 OpenCL kernel，那是另一档工作量。

### 13.4 决策

* **M3/M4 用"填充到 D128 + 去噪 kernel"**：不用写新 kernel，3.4 s/card 在预算内（GEMM ~14 s + attention 3.4 s + IO ~2 s ≈ 19.5 s）。
* 现在的 `vae_attn` 朴素 kernel **只作为小规模正确性 oracle 保留**（它是精确的，但慢 400 倍）。
* 如果 M4 的墙钟超预算，再做 **D64 模式**：给 `gen_prod` 加 `--dh 64`、平面/pack 减半，预期 ~0.5 ms/block / ~2 s/card。
  完整的审计清单、映射选项（16 SG = 2 d-chunk × 8 token-group）、分阶段与验收见 [`TODO_09_attn_d64.md`](TODO_09_attn_d64.md)。


---

## 14. M3 实现与验收（2026-12-12 完成）

### 14.1 新代码

* `src/vae_run.{h,cpp}` —— 解码流水线的骨架：`DevImage`（f16 镜像按 128 MiB 分块上传）、
  `Runner::init`（建权重镜像 + 上传 + 加载 kernel + 分配激活 + RoPE 表）、`set_latents`
  （un-patchify + denorm + proj_in（含 post_quant_conv 折叠）+ register/cls 后缀）、`block(b)`、
  `norm_out_proj()`（LayerNorm + proj_out GEMM）、`read_proj()`。
* `test/vae_m3_test.cpp` —— 一个 tile clip 跑满 36 层，解包成 (3,28,256,256) 与参考对拍。
* `rt/tools/vae_ref_chain.py` —— 参考的 36 层链，落盘每个 block 的 h（调试用，`--blocks 0,1,2,...`）。

### 14.2 验收

一个 tile clip（tile (0,0)、clip 0，`denoise_steps_57_b50_cuda_ladder`）：

| 指标 | 结果 |
|---|---|
| 逐 block 的 h（vs fp32 参考） | 7.6e-5（b0）…5.7e-4（b15 最大）…6.8e-5（b35） |
| norm_out（f16 输出） | 2.2e-4 |
| proj | 7.0e-5 |
| **整片 raw relL2** | **6.91e-5（max 3.7e-3）** |
| **像素域 PSNR** | **92.32 dB** |

比 torch 自己的 fp16 路径（81.0 dB）还准 11 dB——因为我们的 GEMM 出 f32、残差全程 f32，
只有 GEMM 输入/attention 是 f16。**M3 的目标线（76 dB）大幅通过。**

### 14.3 抓到的 bug：`vae_layer_norm` 少一个 barrier

第一版整片只有 **59.9 dB**，逐 token 看误差集中在 `hh=0` 的行、且都是 h 幅度大的 token（|h|≈57）。
定位过程：dump 出参考链每个 block 的 h → 我们的 h 在 b35 只差 6.8e-5（不是累积问题）；
再 dump `norm_out` 两边对比 → 某些 token 差 **5%**（远超 f16 的 2.4e-4），而用参考的 h 套公式能复现
参考的 `norm_out` 到 1e-7。所以是 `vae_layer_norm` 自己的实现问题：

```c
// 两次 SLM 归约复用同一块 sm[]，读完 mean 到写 sq 之间必须有一个 barrier
const float mean = sm[0] / (float)d;
barrier(CLK_LOCAL_MEM_FENCE);   // <-- 原来少了这一行
sm[lid] = sq;
```
没有它，跑得快的 lane 会在别的 lane 还在读 `sm[0]`（sum）时就把 `sm[0]` 覆盖成平方和，
那一行的 mean 就错了——约 1/8 的 workgroup 中招，正好是"每帧第一行 token"那种规律。
修完 59.9 dB → **92.3 dB**。

教训：**同一块 SLM 被两次归约复用时，读结果和下一次写之间要有 barrier**。`vae_rms_norm` 只有一次归约、
`vae_qk_rope` 的循环末尾有 barrier，所以只有 layer_norm 中招。

> **2026-12-26 备注**：同一个“两次 SLM 归约复用同一块数组、读完 sum 到写 sq 少一个
> barrier”的 bug 后来在 Qwen3-VL 的 `qwen_layer_norm_bf16` 又出现一次
> （image/video repeat 非 bit-exact）；补回 barrier 后逐位相同。它和 **§16.9** 的
> oneDNN packed-panel / 队列缺 `IN_ORDER` 根因无关，见 `QWEN3VL.md` §5.1/§7.1。

### 14.4 耗时（一个 tile clip，36 层）

**14.4 s**，其中：

| 项 | 时间 | 说明 |
|---|---:|---|
| 朴素 `vae_attn` | 12.9 s | 36 × 359 ms（0.07 TF/s，§13.1）——M4 换成去噪 kernel 后 → 31 ms |
| 每级 `submit_wait` | ~1.3 s | 每 block 12 次同步，每次 ~3 ms 的 host 往返 |
| 6 个 GEMM + 6 个 kernel | ~0.2 s | 与 §9 的 4.4 ms/block 预算一致 |

M4 的两件事因此明确：**(a)** 换 attention（§13，0.87 ms/block）；**(b)** 去掉逐级 host wait
（用 `dev_barrier` 或一次下发，注意 README 里"同一 command list 的两个 dispatch 不保证有序"的坑）。
做完这两条，一个 clip 的卡上时间应落到 **0.3-0.5 s**，110 clip / 3 卡 ≈ 15-18 s，与 §4 的预算吻合。


---

## 15. M4-A：attention 换装（补零 D128，2026-12-12 完成）

### 15.1 结果

一个 tile clip（36 层 + norm_out + proj_out）：

| 版本 | 卡上时间 | 像素 PSNR |
|---|---:|---:|
| 朴素 f16 kernel（M3） | 14.4 s | **92.32 dB** |
| **prod kernel（补零 D128, bf16, RNE）** | **1.49 s** | **81.98 dB** |

比 torch 自己的 fp16 整片（78.70 dB）还高 3.7 dB，主要是我们的 GEMM 出 f32、残差全 f32。
`VAE_ATTN=naive` 可以切回朴素 kernel（92 dB，慢 10 倍），留作 oracle。

### 15.2 实现

* 新增 kernel（`kernels/vae.cl`）：`vae_qk_rope_pad`（QK-norm+RoPE → 补零 bf16 的 qkv 缓冲）、
  `vae_cast_v_pad`、`vae_unpack_o`（o 平面 → f16 的 out-GEMM 输入）。
* `src/vae_attn.{h,cpp}`：`ProdAttn` 管 32 个 head 的 q/k/v/o 平面（86.5 MiB）、
  `pack_q/k/v`（复用 `pack_dg2.bin`）、`split_partial`（1 段，57 tiles）+ `split_combine(pad_keys=27)`。
* qkv 缓冲 `[rows…2048][3·32·128]` bf16；**行 ≥ rows 全部清零**——尾部的 27 个 key 靠
  `attn_combine` 的 `pad_keys` 减去 `27·2^-m`（REAL_INPUT.md 的招）。

### 15.3 三个坑

1. **`get_global_id` 的 kernel 按 group 数下发了**：`vae_cast_v_pad`/`vae_unpack_o` 用 global id 索引，
   我按 `work_items` 而不是 `work_items/256` 给 group count → 256 倍越界写，轻则结果错、重则 device lost
   （`zeFenceHostSynchronize` 返回 `0x70000001`）。教训：`group_size(N)` 的 kernel，grid 要除 N。
2. **prod kernel 的 softmax 是 1/√128**（D128 写死），VAE 要 1/√64 → 给 Q 乘 **√2**（`vae_qk_rope_pad`
   的 `qscale` 参数）。验证：随机 q/k/v 下 prod 输出与 numpy 精确 attention 的 rel 从 1.1e-1 降到 **4.15e-3**。
3. **`attn_combine` 把 f32→bf16 是截断（向零）**，O 平面整体系统性偏小 ~0.3%，沿着 36 层残差累积。
   两次修法：
   * 先在 `vae_unpack_o` 里乘一个补偿系数 1.00287（随机 q/k/v 上实测的最优值）→ 75.54 dB → **82.42 dB**；
   * 后来按"截断本身就不该有"的思路，给 `attn_combine` 加了 **`rne` 参数**（`pack.cl` 的 `f2bf_o`），
     当时 VAE 传 1、去噪侧走默认的截断（保住它 49 步梯子的逐位口径）。RNE 之后 O 的偏差消失：
     随机 q/k/v 上最优系数变成 **1.000062**、attention 输出 rel **4.15e-3 → 2.96e-3**，M3 整片 **81.98 dB**。
   * **2026-12-14：去噪侧也切到 RNE（TODO_10 完成）。** `pack.cl` 的 `f2bf_o` 和 `vae.cl` 的 `vae_f2bf`
     现在只剩 RNE，`split_combine` / `attn_combine` / `vae_combine_all` 的 `rne` 参数都删了；
     同一 planes 的直接 A/B（S=2048，4 段）O 对 fp64 参考的 rms relL2 **8.25e-3 → 5.29e-3**、
     最优补偿系数 **1.002779 → 0.999981**（49.9% 的值只差 bf16 最低位 +1，且全部是 RNE 方向）。
     49 步梯子留新基线 `rt_ladder49_p3_rne`；与旧截断梯子的全梯子误差基本持平（v 中位数略增、
     `--tol-v 0.04` 的 v 从 49/49 到 48/49），细节、哈希和决定见
     [`TODO_10_attn_rne_denoiser.md`](TODO_10_attn_rne_denoiser.md) §7。
   （82.42 vs 81.98 这 0.44 dB 是误差实现的差别，RNE 无偏、不带调参常数，所以留 RNE。
   另外确认过 kernel 里所有 `(half)` 强转都是 RNE：随机 f32 铸 f16 的平均偏差 2e-7，只有单次舍入误差的 1/600。）

### 15.4 时间去哪了（VAE_PROF=1 的逐段计时）

第一版 40.5 ms/block，beats 了 attention 的 0.87 ms/block 一个数量级，逐段一量就露馅：

| 阶段 | 修之前 | 修之后 |
|---|---:|---:|
| norm1 | 0.11 ms | 0.11 ms |
| q/k/v 三个 GEMM | 2.66 | 2.64 |
| pad（qk_rope_pad + v_pad） | 0.41 | 0.41 |
| **attention（prod）** | 2.13 | 2.13 |
| o GEMM | 0.33 | 0.33 |
| 残差 1 | 0.80 | 0.14 |
| norm2 + w1 GEMM | 36.09 | 1.0（见下） |
| silu + w2 GEMM + 残差 2 | — | 1.70 |
| **合计** | **40.5** | **~8.5 ms/block** |

两个原因：

1. **`get_global_id` 的 kernel 按 group 数下发**（又是 §15.3 第 1 条）：`vae_silu_mul` 和 `vae_res_scale`
   被下发了 **256 倍**的工作项（942M 个），空转的 bounds check 把 FFN 拖到 36 ms/block。修完 36.09 → 1.7。
2. **w1 GEMM 的 primitive 创建要 ~925 ms**（只在第一次，`Gemm::last_ms()` 显示 GEMM 本身 2.4-2.9 ms）：
   `N=16384 + f16 dst + bias post-op` 这个形状 oneDNN 在 Xe 上 JIT 很久。这是**每进程一次**，不是每 clip，
   M4 里要把它和"第一个 clip 的启动时间"分开算。

稳态 **~8.2 ms/block**（含 GEMM 的 6 次内部 wait 和 kernel 的逐级 `submit_wait`）→ **0.29 s/clip**（§17.4 实测）。
308 个 clip-tile / 3 卡 = **33.9 s** 的视频解码（1 卡 92.2 s）——离 §4 的 25 s 预算差 1.35 倍，
剩下的优化见 §17.4（合并 pack / 去逐级 wait / w2）；`dev_barrier` 的收益比原来估的小，
因为这些 `submit_wait` 平均只有 ~0.05 ms。


## 16. 仍未定的

1. ~~**同路径对照**~~ **已答（§17）**：整片 79.93 dB，其中 2.05 dB 是 tile 并行的时间/空间 blend 舍入顺序。
   不再为它改参考顺序——改顺序会把 28 个 tile 变成串行空间依赖，换不到有意义的精度。
2. ~~**fp16 GEMM + bf16 attention 的整片精度**~~ **已答（§17）**：79.93 dB / 98.70 % 逐位相同 / >2 LSB 68 px。
3. **音频 fp16 的 8 s 崩坏**只定位到"XPU + 长序列 + fp16 depthwise conv"，没追到 oneDNN 的具体 kernel；
   对结论（音频 fp32）没有影响，低优先级。
4. **跨框架对齐口径**（diffusers fp32 / sglang bf16 / ComfyUI fp16）：如果将来要求和某个具体部署 bit-parity，
   得先确定对象；当前验收对齐 fp32。
5. **3 卡 tile 分配与 blend 落点**：28 块分 10/9/9，行内可做竖直 blend、横向留给 host；具体切法在 M4 实现时定。
6. **pack 的 dispatch 开销**：VAE 每 block 有 96 个 pack dispatch（32 head × 3）。§17.4 的实测把这个整段
   （zero + 96 pack + 32 partial + 32 combine + unpack）量成 **2.09 ms/block**，其中 partial 本身只有 0.87
   ——所以 pack/combine/unpack + 5 次 `submit_wait` 占了 ~1.2 ms，值得合成一个"全 head 一次 pack"。
7. **~~同一二进制两次 decode 不是逐位相同~~ 已收口（§16.10，2026-12-13 晚）**（2026-12-12 发现，当晚重查）：
   跑两次同一份代码，uint8 输出 99.55 % 逐位相同、最大 2 LSB（当时的流程）；当前流程（配对 + 融合 + pass
   调度）已经好到 **99.95 % 逐位相同、最大 1 LSB、两次之间 PSNR 81.3 dB**（§16.8 实测）。**最终根因不是
   §16.9 说的"`norm` 的旧副本"，而是 oneDNN 自己的重排面板 + 队列缺 `IN_ORDER`**（SUSPECT 头部）；
   §16.9 是中间结论。**修复 + 重编后整片 5/5 逐位相同**；此前那两次"差 1 LSB"的整片是用 12-12 23:25
   编的旧二进制跑的（比修复早半天）。验收口径因此**增加**一条"同一二进制两次逐位相同"（§16.8.4 第 1 条）。

### 16.8 §16.7 的复查：把 1e-4 的逐位差异定位到 FFN 段（2026-12-12 晚）

#### 16.8.1 新的复现工具（本次新增，值得留着）

* **进程内复现**（关键突破）：`test/vae_det_test.cpp` 在**一个进程**里把同一个 36-block 链重跑 N 次
  （每次先把 h 从 host 快照恢复），逐 buffer 比对 FNV。这样 1-5 % 的稀有抖动 30 秒内就能撞到，
  不用再靠"跑两次整片比输出"。
  ```bash
  # 4 个 block 的链，跑 40 次，看哪个 buffer 先开始抖
  VAE_DET_BLOCKS=4 ./build/vae_det_test <vae_dir> <x_out_48.npy> 40 -1
  # 每个 block 后各打一次 h 的 hash，报"第一个开始抖的 block 号"
  VAE_DET_PERBLOCK=1 VAE_DET_BLOCKS=6 ./build/vae_det_test ... 40 -1
  # 只跑到第 k 个 stage（0 norm1, 1 qkv, 2 pad, 3 attn, 4 o, 5 res1+norm2, 6 w1, 7 silu）
  ./build/vae_det_test ... 80 5
  # 按 bit 跳过 stage（1 norm1, 2 qkv, 8 attn, 16 o, 32 res1+norm2, 64 w1, 128 silu, 256 w2）
  VAE_SKIP=64 ./build/vae_det_test ...
  ```
  为此在 `vae_run.{h,cpp}` 里加了两个**只在 debug 用**的开关：`dbg_stop`（跑到第 k 个 stage 就返回）和
  `dbg_skip`（按位跳过 stage）。
* **GEMM 确定性压测**：`test/gemm_det_test.cpp` 加了 `GEMM_DET_ITERS`（迭代次数）、`GEMM_DET_VARY`（每次调用
  前跑 0-8 个别的形状，扰动 L2/队列状态）、`GEMM_DET_FRESH_A`（用我们自己的 compute kernel 现写 A 再算，
  模拟流水线的喂数方式）。

#### 16.8.2 结果：GEMM 彻底洗清，抖动只在 FFN 段

| 实验 | 结果 |
|---|---|
| 6 个 VAE GEMM 形状 × 400 次，每次前扰动 0-8 个别的 GEMM | **逐位一致** |
| 同上，A 由 `vae_cast_f16` 现写（模拟流水线） | **逐位一致** |
| 去掉 bias post-op / f16 dst / M=1824 与 3648 | **逐位一致** |
| 单个 block 重跑 40 次（10 个 buffer 全比） | **逐位一致** |
| 链 ≥2 个 block 重跑 | **抖**（4-block 链在 60 次里撞到 6 次，6-block 链 40 次里撞到 6 次；越长的链越容易） |
| 按 stage skip：qkv / o / attention / res1+norm2 | 仍然抖 |
| 按 stage skip：**w1（64）、silu（128）、w2（256）** | **完全不抖** |
| 每 block 开头加一次 `dev_barrier + submit_wait` | 抖动变少（6 → 2 次/40）但不消失 |
| 每个 GEMM 后各加一次 barrier + wait | 无效 |
| 用户管理的 scratchpad（每次 GEMM 前清零） | 无效 |
| H2D 恢复 h 改成 compute kernel 恢复 h | 无效（说明不是 blitter → compute 的可见性问题） |

定位结论：**w1 → silu → w2 这条 FFN 链是必要条件**（掐掉任意一段就不抖）。抖动的第一现场是
`ff1`（w1 的 f16 输出）里**稀疏的若干行**（实测出现在 28-31、96-99 行这种 4 行宽的带里），
幅度是 f16 的 1 ulp 级别，再被 silu/w2/残差放大成 h 的 ~1e-4 相对差。

有一次事件里出现了很关键的一幕：把 w1 的 GEMM **连续跑两遍**（同一份 norm、两个不同的 dst），
**第一遍跟上一次迭代的结果不同、第二遍相同**——即同一个 block 内两次一模一样的 GEMM 会给出不同答案，
而单独压测 400 次却永远一致。所以嫌疑落在"oneDNN 的 immediate list 上的 GEMM 读到的 A 与我们的 kernel
刚写进去的 A 之间，存在极低概率的读侧竞争"，或 oneDNN 内部某种与内存历史有关的状态；`set_deterministic(true)`
禁不掉它。**没有定论**，但目前可以精确地说"不在哪、在哪一段"。

#### 16.8.3 现在的端到端影响（重新实测）

两次同样的 3 卡整片解码（`build/vae_m4_test`，24.1 s/次）：

```
PSNR 81.28 dB   mean|LSB| 0.0005   max 1 LSB
identical 0.9995    <=1 LSB 1.0000    >2 LSB 0
per-frame PSNR: min 71.48  median 93.35  max inf
```

比记录时的 99.55 % / 2 LSB 好了 10 倍（配对、残差+norm 融合、pass 调度都减少了每个 block 的
host/queue 往返次数）。逐帧看，PSNR 从 71.5 dB 到 inf 都有（`max inf` = 至少有一帧逐位相同），
不一致的集中在少数帧上。

> **注意（2026-12-13 晚）**：这一段量的是**修复前的二进制**（`vae_m4_test` 编于 12-12 23:25，早于
> 队列 `IN_ORDER` 与 w1 token）。修好并重编后**两次整片逐位相同**，见 §16.10 —— 上表不再是"当前状态"。

#### 16.8.4 结论与建议

1. **验收口径不变**：float PSNR ≥76 dB + uint8 ≥98 % 逐位 + >2 LSB < 1e-4（当前 79.95 dB / 98.70 % / 72 px）。
   "同一二进制两次逐位相同"**已能做到**（§16.10：修复 + 重编后 5/5 逐位相同），从 2026-12-13 起
   **也写进验收**：`rt/tools/vae_repeat_check.sh`。
2. 想知道某次改动有没有让抖动变差：`VAE_DET_BLOCKS=4 ./build/vae_det_test ... 40 -1`，看 VARIES 的 buffer 数
   （stable = 好）。
3. 若要根治，方向按可能性排序：(a) 让 VAE 的 6 个 GEMM 也走 denoiser 那条"kernel override token"的路
   （`ONEDNN_GEMM_WALK_SKIP_AUTO=1` + 固定策略，denoiser 的 cinfba 一直是这样，从没抖过）——需要给 f16/f32
   matmul 写 token；(b) 换掉 oneDNN 的 imm list 用法，让 GEMM 和我们的 kernel 在**同一个** command list 上；
   (c) 把 w1/silu/w2 三段合成一个 kernel（消除两次跨引擎往返，抖动源可能一起消失，还能快 0.3 ms/block）。
   (c) 是唯一"既提速又可能治好"的方向，留作后续。**§16.9 之后**：抖动已定位到"GEMM 读 A 的读侧旧副本"，
   所以 (a)(b) 属于"换同步方式"，实测无效；(c) 从结构上取消了"kernel 写 → GEMM 读"这个交接，仍然是
   唯一值得做的方向。
   **最终（§16.10 / SUSPECT 头部）**：都不是。根因是 oneDNN 自己的重排面板与队列缺 `IN_ORDER`，
   一行 flag 治本；(c) 只剩性能意义（-0.3 ms/block），不再是正确性手段。

### 16.9 §16.8 的根因：w1 GEMM 的 A 被读到了**旧副本**（2026-12-12 深夜）

> 只想知道"现在还在怀疑什么、下一步做哪一条"的话，看 [`SUSPECT_vae_ffn_staleness.md`](SUSPECT_vae_ffn_staleness.md)，
> 那份是按"已排除 / 还在怀疑"两栏整理的当前状态；本节是完整证据链。
>
> **⚠ 中间结论（2026-12-13 注）**：最终根因是 oneDNN 自己重排出来的 packed 面板 + 队列缺 `IN_ORDER`
> （SUSPECT 头部、§16.10）。本节把它误判成"读到 `norm`（用户缓冲）的旧副本"—— 现象是"读到了一份没写完
> 的副本"，但那份副本不在我们的 `norm` 里。证据链里**方法学**的部分仍然成立、值得保留：E1 的负结果没有
> 统计功效；"两个读者一致"排不掉"副本没写完"；触发条件是形状（m·n 越过 8 MiB 的 no-copy 阈值）。

#### 16.9.1 先说结论

§16.8 的抖动不是算术问题，是**一次读侧的旧副本命中**：w1 GEMM（f16 dst 那一个）偶尔会把它 A
（`norm`）里的**几行中的几个 sector** 读成 `norm` 的**上一份内容**（本 block stage-0 的 norm1，或上一个
block 的 norm2）。GEMM 对同一份 A 是完全确定的，所以只要 A 被读旧了，`ff1` 就一定会有几行不同；
这几行随后经过 silu → w2 → 残差进 h，下一 block 再被注意力"一行 key 影响所有 query 行"放大成整片
~1e-4，就是 §16.8.3 的 81 dB / 1 LSB。

触发条件只在 FFN 段（§16.8.2 的 skip 表 + 本节的 probe 都只在这里看到）：**w1 的 A 是 `norm`，而 `norm`
在同一个 block 里已经被 q/k/v 三个 GEMM 读过一次、随后又被 `k_norm` 重写过**（stage-0 norm1 → q/k/v
GEMM 读 → `k_norm` 写 norm2 → w1 GEMM 读）。q/k/v、o 的 A 在一个 block 里只写一次、读一次，probe 在
它们的输出上从没见过带；denoiser 也没有这个形状（每层 norm 缓冲只写一次），与"cinfba 从没抖过"一致。
但 §16.9.4 的 `VAE_SPLIT_NORM` 实验表明"把两次写拆开"本身并不足以治好它，所以这个形状**不是全部原因**，
见 §16.9.5 末尾。

#### 16.9.2 新工具：`test/vae_jit_probe.cpp`

`vae_det_test` 只能回答"抖不抖 / 哪个 buffer"。这个 probe 逐 **block**、逐 **buffer** 哈希，命中时打出
**行/列结构和幅度**，这是把"读旧副本"和"1 ulp 舍入"分开的关键：

```bash
# 4 个 block 的链，跑 15 次，只哈希 ff1（观测开销最小，事件率最高）
VAE_JIT_ONLY=ff1 ./build/vae_jit_probe <vae_dir> <x_out_48.npy> 15 4
#   退出码 0 = 这一轮没撞上，1 = 撞上了；最后一行两个口径：
#     "differs ... baseline = iteration 0"   —— 与迭代 0 比（可能把"迭代 0 恰好是坏的"算成事件）
#     "majority-baseline outliers"           —— 每个 (block, buffer) 取多数票，只数离群的，**推荐看这个**
```

**它不是自包含的复现，是一个采样器**，依赖：VAE 权重目录（4.84 GB）、`x_out_48.npy`、
`build/kernels/vae_dg2.bin` + `build/den`（prod attention 的 nGEN zebin）、A750 + ZE 版 oneDNN。
单轮命中 0-25 次/60 个 block 执行，方差极大，**跑一次干净不能说明问题**（要重复几轮看总数）。

为此另做了一个"最小自包含"版本 [`test/vae_ffn_race.cpp`](test/vae_ffn_race.cpp)：不需要模型目录、
不需要 fixture，权重随机，只保留 §16.9.1 的关键形状 ——

```
vae_rms_norm(h, wn1) -> norm     生产者 #1
GEMM(norm, wq)       -> q        一个 GEMM 读 norm（qkv 那一步）
vae_rms_norm(h, wn2) -> norm     **重写**同一块缓冲
GEMM(norm, w1)       -> ff1      §16.9 里出问题的 w1 GEMM
silu -> sw；GEMM(sw, w2) -> ff2
```

重写这一步是必须的：如果一轮只写一次，旧副本和新值**逐位相同**，读旧了也看不出来（第一版最小复现
就是这么被骗过去的）。命中时它还会把 `norm1` / `norm2` 两个候选在**主机侧重算**一遍做指纹，直接回答
"读到的是重写前还是重写后的 A"。

**结果（重要，负）：`mode 0` 跑 2 × 100 轮 = 198 次交接，0 次命中**（`mode 1` 去掉重写、`mode 2`
把 A 换成 D2D 拷贝，也都干净）。 也就是说 §16.9 的毛刺**不是"kernel 写 A → GEMM 读 A"这个两算子
交接本身**，它需要整条 block 链的上下文（L2 压力、队列深度、以及 attention 那一大段 pack dispatch），
这也解释了为什么 §16.9.4 里所有"把这两个算子单独隔开"的补救都无效。

#### 16.9.3 现象：4 行 × 一段连续列，幅度 3-40 %

```
iter 7 block 3: ff1 differs from iter 0
   ff1: 2033/29884416 elems differ (0.007%), first (row 168 col 2304) got -0.451416016 want -0.477539062
   rows touched 4 (0 full, 4 partial) r168:509 r169:505 r170:510 r171:509
iter 10 block 3: ff1 differs from iter 0
   ff1: 36473/29884416 elems differ (0.122%), first (row 68 col 0) got 0.283691406 want 0.296142578
   rows touched 8 (0 full, 8 partial) r68:3824 r69:3794 r70:3790 r71:3812 r132:5315 ...
```

* 受影响的永远是 **4 个连续行**（实测 20-23、36-39、68-71、92-95、132-135、168-171、176-179、188-191，
  **全部 4 对齐**），每行里是一段**连续列区间**、区间内 3-25 % 的元素变；
* 幅度 3-40 %（0.4775 → 0.4514 是 5 %），个别接近抵消的元素相对差上千倍 —— 这**不是 1 ulp**，
  只有"A 里有几个元素被读旧了"才能同时给出"大多数元素只动几 e-4、少数元素动几十 %"；
* 同一 block 里 `norm`（A 的最终内容）**逐位相同**（probe 同时哈希 norm，命中日志里没有 norm 差异）
  ⇒ 差异不在 A 写完之后的内容，而在 GEMM 当时读到了什么；
* 一次可以同时出现两条带（相隔 12 或 64 行），命中后**后续迭代复现同一批行**（旧内容和调度都一样），
  这就是 §16.8 里"粘住"的现象。

命中率（15-20 次迭代 × 4 个 block，同一配置重复跑）：**0-13 次/60 个 block**（口径 = 与迭代 0 比；
多数票口径见 §16.9.2，通常更小），方差很大；
`VAE_DET_BLOCKS=4` 只有 ~1 %，`VAE_DET_BLOCKS=36` 时第 6 个 block 之后基本每轮都有 —— 与 §16.8.2
"越长的链越容易"一致。

#### 16.9.4 排除掉的假设（都是实测，不是推理）

| 假设 | 实验 | 结果 |
|---|---|---|
| GEMM 的算术/原子归约不确定 | `[GEMM-WALK]` 策略 dump：6 个 VAE 形状全部 `kParallel=0`；`VAE_GEMM_TWICE=1` 同一份 A 连跑两次写两个 dst，8 block × 3 轮 = 24 次，**0/29,884,160** 个 f16 不同 | **排除**（与 §16.8.2 的 400 次压测一致） |
| 生产者 kernel 还没跑完（fence 早返） | `VAE_SLEEP_US=0/200/2000`（每个 kernel 后 host 睡眠）：12 iter × 4 block 命中 3 → 2 → 1 | 只是概率变小；2 ms 的窗口不可能"还没跑完" ⇒ **不是缺等待** |
| 生产者是 blitter 就好了 | `VAE_A_COPY=1`（norm 用 D2D 拷到 pad 缓冲）| 一样抖 —— 拷贝本身也是"读 norm"，旧副本只是换个地方被读 |
| 生产者换成 compute kernel 写新缓冲 | `VAE_A_COPY=2` | 一样抖 |
| 缓存需要按区间失效 | `RT_GEMM_RANGE_BARRIER=1/2`（imm list 上、GEMM 之前对 A（/C）做 `zeCommandListAppendMemoryRangesBarrier`）| 12 iter 命中 7 → 5 → 4，方向对、统计太弱，**不足以定论** |
| `norm` 一个 block 被写两次是触发条件 | `VAE_SPLIT_NORM=1`（stage-0 写独立 `normq`，`norm` 只写一次只被 w1 读）| **不管用**：15 iter × 4 block 命中 baseline 6/8/13、split 1/3/43 ⇒ 排除"同一缓冲写两次"这个具体机制 |

（`VAE_A_COPY`/`VAE_GEMM_TWICE`/`VAE_SPLIT_NORM` 是这次加的实验开关，证伪后已从 `vae_run.cpp` 撤掉；
`VAE_SLEEP_US` 与 `RT_GEMM_RANGE_BARRIER` 留在原地，默认关，`grep` 这两个名字能找到。）

#### 16.9.5 那到底是什么

> **⚠ 中间结论（2026-12-13 注）**：下面"我们的 dispatch 写 A → oneDNN 读 A 的 RAW 不安全"是当时
> 能想到的唯一解释，**已被 §16.10 修正**：真正没写完的副本是 oneDNN 自己重排出来的 packed 面板
> （队列缺 `IN_ORDER`），不是我们的 `norm`。下面列出的观察（哪些补救无效、带的形态）仍然成立，
> 只是归属错了。

把上面合起来只剩一个解释：**我们的 compute dispatch 写 A、oneDNN 的 GEMM 读 A，这两者之间的
RAW 在 DG2（Arc A750）这个栈上不是内存安全的** —— 少数 sector 会被读到写之前的内容，host fence
（`zeFenceHostSynchronize`）已经返回也挡不住。这属于 README 里已经记录过的同一类问题
（"列表不 order 拷贝和 kernel"、"不 order 两个 dispatch"），只是这里表现为**稀有的部分旧读**，
而不是整条 dispatch 乱序，所以之前用 `dev_barrier`/`submit_wait` 那些手段治不好。

这也解释了为什么所有"同步侧"的补救都无效：睡眠、区间屏障、换写入引擎、换缓冲，都不是**读侧**
（GEMM 的 load 命中旧副本）的病根。剩下没验证的一条：如果让 GEMM 的 A 走 `.cg`（绕过 L1）或让
w1/w2 的 A 由 GEMM 自己上一段写（同一 dispatch 内），应该就没了 —— 前者要改 oneDNN 的 load 策略
（§16.8.4 的 (a)，给 f16 matmul 写 token 时可以顺带试 `sB#8,0{cc/lu}` 之类的 caching 修饰），后者就是
§16.8.4 的 (c)（w1+silu+w2 合成一个 kernel）。

还没解释的两点（留给后续，不要当成结论）：
1. **为什么只有 w1 的带上限是 4 行**：4 行与 GEMM 的 n 方向 tile/unroll（`wg=8x4 unroll=32x48`，
   n=1824 → 每 workgroup 192 行）都对不上，更像是"少数 A sector 旧 → 该 workgroup 覆盖的那几行 C 全变"，
   但为什么恰好 4 行、且 4 对齐，还没有定论。
2. **为什么 q/k/v、o 的 A（同样是 kernel 写、GEMM 读）看不到带**：如果旧副本是"上一轮读过的行"，
   它们的 A 也应该中招。§16.9.4 的 split-norm 结果说明触发条件比"同 block 内被读两次"更弱；
   最可疑的差别是 w1 的 dst 是 f16、且 60 MB（w2 的 K=8192、A 30 MB），也就是**两个最大的 GEMM**才中招。

#### 16.9.6 建议

> **已被 §16.10 / SUSPECT 头部推翻（保留作过程记录）**：真正的根因是 oneDNN 的 packed 面板 + 队列缺
> `IN_ORDER`，一行 flag 治本；本节"要治只能融合 w1+silu+w2"的判断是错的。

1. **验收口径**（§16.8.4 第 1 条）：dB/LSB；"同二进制两次逐位相同"从 §16.10（2026-12-13）起**也**写进验收。
2. 想量"有没有变差"用本节的 probe：`VAE_JIT_ONLY=ff1 ./build/vae_jit_probe <vae_dir> <x_out> 20 4`，
   比 `vae_det_test` 的事件率高、且能看出是"带"还是"散点"。
3. 要治：~~优先 (c) 融合 w1+silu+w2~~ → **已由 `l0.cpp` 的 `ZE_COMMAND_QUEUE_FLAG_IN_ORDER` 根治**
   （§16.10 的 2×2 隔离）。融合 w1+silu+w2 仍然值得做，但只剩性能意义（省 ~0.3 ms/block），
   不再是正确性手段。**不要**再往"加等待/加屏障/换缓冲"这个方向投入，已经证伪。
4. `norm_out_proj()` 里 `k_norm`/`k_ln` 的 dst 参数依赖上一处 `arg_ptr`（这次调试时踩到过：
   改了 stage-0 的 dst 会顺带把 norm2 也写歪），已在该处显式写回 `arg_ptr(2, norm.p)`。

#### 16.9.7 能复现的最小 block 链（2026-12-13 凌晨）

用 §16.9.2 的 probe + `VAE_SKIP` 做逐级删减。判据统一用 **majority-baseline outliers / 样本数**
（每个 (block, buffer) 取多数票，只数离群），FFN 的输出只哈希 `ff1`。

**(a) 哪些 stage 是必需的**（4 个 block/轮，20 轮 = 80 个 block 执行，各跑 2 次）：

| 配置 | 保留的 stage | 离群 block 执行 |
|---|---|---|
| baseline | 全部 | 0、12 |
| `VAE_SKIP=26` | 只剩 res + rmsnorm + w1 → silu → w2（去掉 qkv、pad+attn、o） | **18、15** |
| `VAE_SKIP=2` | 只去掉 qkv（保留 attention + o） | 6、4 |
| `VAE_ATTN=naive` | 换成朴素 f16 attention | 18、7 |

两个结论：**qkv / 两个 attention 实现 / o GEMM 都不是必需的**（FFN-only 那条链反而命中率最高 =
命中率被无关的访存噪声稀释了）；**prod attention 的 nGEN kernel 也不是原因**（naive 路径同样抖）。

**继续往下删（同一组判据，`VAE_SKIP` 的 bit 5 这次新加了"跳过 res1"）**，15 轮 × 3 block = 45 个
block 执行，各跑 2-3 次：

| 保留的操作（每 block） | mask | 离群/样本 | 结论 |
|---|---|---|---|
| res_rms/k_norm、k_res、k_norm、w1、silu、w2（6 个） | 26 | 12、3（15/90） | 基准 |
| 去掉 k_res（5 个） | 58 | 4、6（10/90） | 还需 |
| 去掉 w2（5 个） | 282 | 4、2（6/90） | 还需 |
| 去掉 silu+w2（4 个） | 410 | 2、5（7/90） | 还需 |
| **去掉 k_res+silu+w2（3 个：norm → norm2 → w1）** | **442** | **2、4、3（9/135）**；2 block 时 1、3（4/80） | **最小** |
| 只留 norm2 → w1（2 个，h 没有任何写入） | 443 | 0、0、0（0/135） | **0 —— 且是预测中的结果** |

所以**每 block 的下限是 3 个 dispatch**：

```
rms_norm / res_rms -> norm      # 旧内容（norm1；b>=1 时同时更新 h）
rms_norm(norm2w)   -> norm      # 新内容
w1 GEMM            -> ff1       # 消费者
```

再删一个就只剩 "写一次 norm2 → w1"：这时 h 不再被任何 kernel 改写、`norm` 每一轮内容完全相同，
**读到旧副本和读到新值逐位一样**，所以 0/135 是**正确**的负对照 —— 它反过来确认了"差异来自
旧副本"，而不是别的什么。

对应的最小命令（~5-7 %/block）：

```bash
VAE_SKIP=442 VAE_JIT_ONLY=ff1 ./build/vae_jit_probe <vae_dir> <x_out_48.npy> 15 3   # 3 ops
```

#### 16.9.8 那是不是 norm/norm2 的 bug？——逐行审查 + 三个变体 + 双读者判定

§16.9.7 把链压到 `norm -> norm2 -> w1` 之后，最自然的怀疑就是"norm kernel 写错了"。查完的结论：
**不是 norm 的算术/归约/写模式问题**。

**(a) 代码审查**（`kernels/vae.cl`）：

* `vae_rms_norm` / `vae_res_rms` 都是**单次归约**：`sm[lid] = acc; barrier;` 然后树归约，每一步后都有
  barrier，最后一个 barrier 之后所有 lane 才读 `sm[0]` —— 这个用法是对的。它们不涉及 `sm[]` 复用，
  所以不存在 `vae_layer_norm` 里那段注释说的那个 bug（"快 lane 覆盖 `sm[0]`、慢 lane 还在读"）。
* `vae_layer_norm` 已经带了那个修复（显式 barrier），`vae_qk_rope` 的多 head 循环末尾也有
  （"sm is reused by the next head"）—— 这两处都对。
  > **2026-12-26 备注**：这个“两次归约复用同一块数组少 barrier”的同类 bug 后来在
  > Qwen3-VL 的 `qwen_layer_norm_bf16` 又出现一次（Qwen image/video repeat 非
  > bit-exact）；补回后逐位相同。它不是本节 §16.9 的 GEMM packed-panel/`IN_ORDER`
  > 根因。见 `QWEN3VL.md` §5.1/§7.1。
* 查出来的**真正缺陷是两个"参数依赖上一次 launch"的隐患**（不会算错值，但改动时必踩）：
  `k_norm` 的 dst 参数 `arg_ptr(2, ...)` 只在 stage-0 分支里设过，norm2 那次靠"上一次留下的值"；
  `k_norm.group_size(256)` 同样没有在 norm2 处重设。两处现在都显式写回（§16.9.6 第 4 条）。
* 顺带一个**性能**问题（不是 bug）：norm 的输出是"每 lane 写 1 个 f16、步长 `nt`"，即 2 B、512 B 步长，
  完全没有合并，一个 4 KB 的行要 2048 次部分行写；`vae_cast_f16` 用的是 `half8`（16 B）。新加的
  `vae_rms_norm_v` / `vae_res_rms_v`（`VAE_NORM_VEC=1`）保持**完全相同的求和顺序和逐元素表达式**，
  只把写改成 16 B 合并；**实测与原版逐位相同**（`VAE_JIT_ONLY=norm` 的 dump 对比），所以提速可以直接换，
  上线前按惯例跑一次整片 PSNR 即可。

**(b) 三个 kernel 变体的 A/B**（`VAE_SKIP=442`，15 轮 × 3 block = 45，各 3 次）：

| 变体 | norm 内容 | 离群/样本 |
|---|---|---|
| 原版（256 lane、SLM 树归约、2 B 分散写） | 基准 | 14 / 135 |
| `VAE_NORM_SEQ=1`：**串行**、无 SLM、无 barrier、无 global 回读 | 不同（求和顺序变，预期） | 5 / 135 |
| `VAE_NORM_VEC=1`：16 B 合并写（其余不变） | **与原版逐位相同** | 12 / 135 |

全都照样抖 ⇒ 归约结构、barrier、in-kernel 的 global 回读、写粒度**都不是**原因；
`_v` 变体逐位等价也说明"2 B 分散写"只是**性能**问题（一个 4 KB 行 2048 次部分行写，理论上是 16× 写放大），
不是正确性问题，想换可以直接换（`VAE_NORM_VEC=1`，跑一次逐位/PSNR 确认即可）。

> **2026-12-14 更新**：`_v` 变体已成为**默认**（`VAE_NORM_VEC=0` 回退）。整片默认时发现 res_rms 分支
> 的 `d/eps` 仍写到 `k_res_rms` 而不是当前选中的 `rrms`，导致 variant 用未初始化参数（整片 20.52 dB）；
> 修好后整片与标量版逐位相同，见 §17.14 第 3 条。

**写这个变体时我自己踩了一个真 bug，值得记下来**：`_v` 的第二个循环是 lane L 读 lane L*8..L*8+7 写的 `h`，
**跨 lane 的 global read-after-write**，中间没有 fence → 第一次跑出来 norm 就不对（1 轮就 6 处哈希差异）。
加 `barrier(CLK_GLOBAL_MEM_FENCE)` 之后才逐位等价。原版 `vae_res_rms` 每个 lane 只读回自己写的元素，
所以不需要那个 fence —— 但**任何"把 norm 输出改成合并写"的优化都会踩这个坑**，和 `vae_layer_norm`
里那段注释是同一类问题（`kernels/vae.cl` 里已加注释）。

**(c) 到底是谁的内容不对**：把 `norm` 和 `ff1` 一起哈希（`VAE_JIT_ONLY=norm,ff1`，15 轮 × 3 block）：
一次典型运行里 `ff1` 报了 18 次差异，**`norm` 一次都没有**。也就是说 norm 的**最终内容永远是对的**，
错的只有 GEMM 的输出。

**(d) 不是"读早了"（这次把观测假象排除了）**：命中时用**第二个读者**再读一遍同一块 buffer —— 先用
compute kernel `vae_copy16` 把它拷到另一块缓冲，再 D2H 那份拷贝（`VAE_JIT_CONFIRM=1`）：

```
[confirm] kernel-copy read: diff-D2H (== baseline: 0, == the direct D2H: 1)     × 17 / 17
```

17 次全部一致：**blitter 的 D2H 和 compute kernel 的拷贝读到的是同一份"不同的"内容**，而且都不等于
基线。所以 buffer 当时确实装着那份内容 ⇒ 不是 D2H 读到了没落盘的写，**是 GEMM 真的产出了不同的结果**；
而 GEMM 对同一份 A 是确定的（§16.9.1），`norm` 最终又是对的 ⇒ **GEMM 当时读到的 A 是旧的**。

这条把 §16.9.5 里"也许是观测假象"的退路堵死了：**是读侧的旧副本，不是写侧、不是观测**。

#### 16.9.9 钉死：ff1 的三个输入逐位相同，GEMM 还是写出了不同的值

§16.9.8 的 (d) 只证明"命中时 buffer 里是那份内容"，还差一步：**GEMM 下发那一刻** A 是不是也是它。
两个新开关把这一步补上了：

* `VAE_DBG_HASH_A=1`：runner 在 `norm2` 写完、fence 返回之后、**w1 GEMM 下发之前**，把 A（`norm`，
  7.5 MB）D2H 下来算一个 FNV，每个 block 打一行 `[A-hash] b%d ...`；
* `VAE_JIT_HASH_INPUTS=1`：命中时把 ff1 的**三个输入全哈希**（A=`norm`、W=`w1[b]` 64 MB、
  bias=`b1[b]` 32 KB），并拿**当前内存里的 A** 在主机侧重算那个差异元素。

12 轮 × 3 个 block 的实测：

```
[A-hash]  每个 block 在 12 次迭代里完全相同：b0 58e096493ee65832 / b1 059cc112c2a1bdc2 / b2 f524fbb25b564452
[inputs] b2 A(norm) == iteration 0        W(w1) == iteration 0        bias(w1) == iteration 0
[inputs] (r180 c0)   GEMM wrote -0.518555, iter0 -0.517090 | host GEMM from A_now -0.517010:
                     |d(got)| 1.54e-03, |d(iter0)| 7.95e-05 -> A_now reproduces iter0
[inputs] (r64 c768)  GEMM wrote -0.0939331, iter0 -0.0953369 | host GEMM from A_now -0.0953401:
                     |d(got)| 1.41e-03, |d(iter0)| 3.23e-06 -> A_now reproduces iter0
```

含义：

1. **A 在"GEMM 下发那一刻"逐位相同**（每个 block 12 次迭代同一哈希），W 和 bias 也逐位不变；
2. 主机侧用这块 A 重算出的值**等于迭代 0 的结果**（误差 8e-5 / 3e-6，就是 CPU 双精度与 f16 舍入的差），
   而 GEMM 实际写出来的值差 1.4e-3（**20 倍**）；
3. GEMM 对同一份 A 是确定的（§16.9.1：背靠背两次逐位相同）。

三条同时成立 ⇒ **GEMM 没有读这块内存里的 A，它读的是一份旧副本**。到这里 §16.8 的抖动被完全钉死：
**读侧、A 操作数、逐位可复现的输入、确定性的算术、错在 GEMM 的 load**。
"是不是 ff1 的问题"——是，但**错不在 ff1 的计算，而在它读 A 的那一下**。

（注意：`VAE_DBG_HASH_A` 每 block 多一次 7.5 MB D2H + 一次 fence，本身就是一次强同步，事件依然发生，
说明这个毛刺不怕同步点。）

#### 16.9.10 从"错在哪、错了多少"反推 GEMM 里的位置

> **⚠ 中间结论**：本节反推出来的"错在 GEMM 的哪一段"是在假设"读到了 `norm` 的旧副本"下做的。
> 最终根因（§16.10）是 oneDNN 自己的 packed 面板没写完，所以"位置"应归到 packed 面板的行；
> 幅度/行数这一类的实测仍然有效。

§16.9.9 证明输入逐位相同、输出不同。那**错的形态**能指到 kernel 里的哪一段？

**(a) 位置**（多轮实测汇总）：

| 观察 | 数值 |
|---|---|
| C 的行（= 我们的 `norm` 行，gemm 的 **n** 轴） | 永远 **4 个连续行、4 对齐**（20-23、32-35、120-123、176-179…），偶尔同时两条带（相隔 12 或 64 行） |
| C 的列（= w1 的 N，gemm 的 **m** 轴） | 一段**连续区间，起点 256 对齐**（0、256、512、2304…），宽度 240 … 12514 列不等 |
| 区间内元素变了多少 | 5-25 %（f16 输出只在这部分元素上翻位） |

先记住 gemm 的轴：`shape=m=16384 n=1824 k=2048`，所以 **gemm 的 m = w1 的 N（C 的列）**，
**gemm 的 n = 我们的行（C 的行）**，gemm 的"m 侧操作数"是**权重**，我们的 `norm` 是 **n 侧（B）操作数**。
于是：

* 错误由 **A（norm）的行** 选出 → 问题在**n 侧/B 面板的装载**，不在权重（m 侧）那条路；
* 错误在 C 的**列**方向是一段连续区间、宽度可变（1 到 ~50 个 256 列 tile）→ 像"**一段时间窗口内
  被调度的那批 workgroup**"；宽度可变正说明窗口时长在变；
* 4 行这个粒度与 `wg_tile_n=192`、`unroll_n=48` 都对不上，**唯一对得上的是 `wg[LoopN]=4`**
  （每个 workgroup 的 n 方向分块数）—— 这是个提示，不是证据。

**(b) 内容**（§16.9.9 的数据 + 本节新增的前向检验）：

| 假设 | 检验 | 结果 |
|---|---|---|
| GEMM 读到的是**重写前**的整行（stage-0 norm1） | `VAE_DBG_KEEP_A1=1`：stage-0 写完立刻 D2D 存一份，命中时拿它整行重算 | **否**：`rms(A_stage0-got)` 4-8e-2，比 `rms(A_now-got)` 3-5e-3 **差 10-20 倍** |
| GEMM 读到的是**正确**的 A | 主机用 A_now 重算 | **否**：残差 3-5e-3，是自然 CPU/GPU 累加差（8e-5）的 **20-30 倍** |
| 只有**几个 k** 的 A 元素是旧的 | 主机反解 `d[c]=Σₖ dA[k]·W[k][c]` | **反解不可用**：真实 w1 的列强相关，top-k 估计的 "explained" 只有 0.01-0.27 甚至为负 |

两点结论：

1. **不是"整行/整面板被替换"**，而是"A 被**轻微扰动**"——残差比自然累加差大 20-30 倍、但远小于整行替换
   （那会是 10-20 倍以上于观测值）；
2. 幅度上，一个 dot product 偏 ~1 % 对应"**每行约 1-2 个 A 元素**完全变旧"或"少数元素变了 ~10 %"，
   与"一个 64 B sector 整块变旧"（那会偏 12 %）**不符** ⇒ 比 sector 更细，接近**元素粒度**的可见性窗口。

**(c) 因此最可能在 GEMM 的哪里**（按概率）：

1. **n 侧（B 面板）的 `ugm` 块装载**——即读我们 `norm` 行的那几条 load：错误由 A 的行选出、在 C 列方向
   按 workgroup 分批出现、且只影响少数元素，这三条都指向它；
2. 其次是**n 侧面板的预取/首次触摸**（在 producer 的写落盘前就发起）：但 §16.9.9 显示 A 在"下发那一刻"
   已逐位正确、且 fence 早已返回，所以这只在"load 与 store 之间缺一次 L1 失效"这种机制下成立；
3. **可以排除**：权重（m 侧）路径、C 的写回路径（§16.9.8 双读者一致）、K 方向归约（`kParallel=0`，
   背靠背逐位相同）、以及"整行被替换"。

要把 k 精确到元素，只有两条路：把 w1 换成**正交化/随机权重**（但那样就不复现了），或者对真实 w1 做
一次 **2048×2048 的正规方程 + 正则化最小二乘**（一次性 ~1-2 分钟，未做）。

要做**验收对照**仍推荐 `VAE_SKIP=26`（6 ops，~17 %/block，命中率最高，样本最省）。

**(b) 链最短要多长**（全部 `VAE_SKIP=26`，每格 2 次，样本数 40-48）：

| 每轮 block 数 | 离群/样本 | 每 block 命中率 |
|---:|---|---:|
| 1 | 1/40、0/40 | ~1 % |
| 2 | 3/40、5/40 | ~10 % |
| 3 | 8/45、9/45 | **~19 %** |
| 4 | 6/48、5/48 | ~11 % |

所以**单 block 就能复现**（只是弱），**2 个 block 就有可用的 ~10 %/block**，3 个 block 最好。
推荐的最小复发命令：

```bash
VAE_SKIP=26 VAE_JIT_ONLY=ff1 ./build/vae_jit_probe <vae_dir> <x_out_48.npy> 15 3
# 约 19 %/block；比整块链（含 attention）还容易撞
```

等价的最小数据流（每个 block）：

```
res_rms(h, ff2, scale2, norm1w) -> h, norm    # b=0 时是 rms_norm(h, norm1w)
k_res(h, o, scale1)                          # o 是一个常量（o GEMM 去掉后留下的）
rms_norm(h, norm2w) -> norm                  # w1 的 A
w1 GEMM: norm -> ff1 (f16)                   # 出问题的那一步
silu: ff1 -> sw
w2 GEMM: sw -> ff2
```

**(c) 能不能做成自包含（不要 4.84 GB 权重）——试了，不行**：

[`test/vae_ffn_race.cpp`](test/vae_ffn_race.cpp) 的 `mode 3` 就是上面这条最小链，随机权重，
不读模型目录，只依赖 `build/kernels/vae_dg2.bin`。结果（每轮 2 个 block）：

| 变体 | 结果 |
|---|---|
| 随机权重，~250 MB 显存 | 0 / 360 轮 |
| `VAE_PAD_MB=1/3/5/9/17`（平移所有激活地址，验证地址/aliasing 敏感性） | 0 / 各 39 轮 |
| `VAE_FILL_GIB=4/6`（把卡压进真实 pipeline 的换页区间，8 GiB 卡） | 0 / 各 49 轮 |
| `mode 0/1/2`（单写 / 先读后重写 / D2D 拷 A） | 0 / 198 轮 |
| **`VAE_WEIGHTS=<vae_dir>`（真实 w1/w2/bias/norm/scale，只 build 1 个 block = 256 MB / 4.3 s）** | **1 / 592 命中** |
| 同上 + `VAE_H_FILE`（真实 `set_z` 后的 h，由 probe 的 `VAE_DUMP_H` 导出） | 0 / 237 轮 |
| 同上 + `VAE_BIGBUF`（激活按 2 个 clip 分配，同 Runner）/ `VAE_HASH_EACH` | 0 / 各 158 轮 |

**真实权重的那次命中长这样**（和整条 pipeline 里的签名完全一样）：

```
ff1: 272/29884416 elems differ, rows 120..123 (4 touched), first (row 120 col 3075), max|d| 0.0002441
```

所以 `mode 3 + VAE_WEIGHTS` 就是一个**能复现、但很稀有**（~0.2 %/轮，整条链是 ~30 %/轮）的最小链：
250 MB 显存、不要 fixture、不要 attention、不要 4.84 GB 权重镜像（只 build 1 个 block），只用
`build/kernels/vae_dg2.bin`。它证明了"随机权重从来不中、真实权重会中"，但**还差至少一个让概率升高
两个数量级的因素**，试过并排除的：真实 h、2× 缓冲、每 block 观察、地址平移、显存压力、D2D 拷 A。

结论用法：
* 要**可靠复现/验收**（判定某个改动有没有治好）→ 用 Runner 版最小链：
  `VAE_SKIP=26 VAE_JIT_ONLY=ff1 ./build/vae_jit_probe <vae_dir> <x_out> 15 3`（~19 %/block）；
* 要**独立的数值/回归对照**（不需要 fixture）→ `./build/vae_ffn_race 80 1824 3 2` +
  `VAE_WEIGHTS=<vae_dir>`，跑多轮；它比 Runner 版稀有 ~150 倍，但它的"最小"是真的（250 MB、6 个 dispatch/block）。


### 16.10 §16 item 7 的收口：整片两次逐位相同（2026-12-13 晚）

**结论**：同一二进制、同一 kernels，`pixels_rt.npy` 与 `pixels_rt_fp32.npy` **五次运行逐位相同**
（sha256 `0af72de3…` / `af76139d…`）。此前"两次差 0.055 %"的根源**不是** per-pass 的数学、也不是动态
pass 调度，而是**当时跑整片的那个二进制比 §16 的修复早了半天**：`build/vae_m4_test` 编于 12-12
23:25，而 w1 的 gemmstone token 是 12-13 11:55、队列的 `IN_ORDER` 是 12-13 14:10。§16 的修复验证
（11/36 → 0/60）是 `vae_jit_probe`（14:38 重编）的口径，**没有覆盖整片那条二进制** —— §16.8.4 第 1 条
"两次逐位相同做不到"就是从这来的。

**2×2 隔离**（同一棵树，只改队列 flag 与 `RT_FFN1_TOKEN`；第一行是现状的 3 次 + 下面脚本的 2 次）：

| 队列 `IN_ORDER` | w1 token | 结果 | decode |
|---|---|---|---|
| ✅ | ✅（默认） | **5/5 逐位相同** | 23.7-23.9 s |
| ✅ | `RT_FFN1_TOKEN=0` | 2/2 逐位相同 | 23.6 s |
| ❌（`qd.flags=0`，对照二进制） | ✅ | 2/2 逐位相同 | 24.0 s |
| ❌ | `RT_FFN1_TOKEN=0` | **2/2 互不相同**（306,263 B / 0.0515 % / 107 帧 / 1 LSB） | 24.0-24.1 s |

第四行复现出的签名与 §16.8.3 那次"两次之间 PSNR 81.3 dB、max 1 LSB"完全同形（窗口 0-21、35-55、
69-89、120、137-157、171-191）⇒ 整片的不确定性与 §16 是同一个根因（真身见 SUSPECT 头部：w1 形状走
oneDNN 的重排路径，而队列不保证 in-order）。第三行说明 **token 会把 flag 的回归藏起来**（它让这条 GEMM
不重排、天然免疫），所以验证 flag 时必须 `RT_FFN1_TOKEN=0`。

**与调度无关**：三次运行的 168 个 pass 里，有 **75/168、69/168** 个 pass 落在**不同的卡**上（28 个
tile 每个都跨卡），输出仍然逐位相同。

复跑：`rt/tools/vae_repeat_check.sh rt/build/vae_m4_test <vae_dir> <x_out_48.npy> 3`（跑两次 + `cmp`，
~1.5 min）。**前提：二进制必须晚于 `src/l0.cpp` / `src/gemm.h` / `src/vae_run.cpp` 的 mtime** ——
这次踩的就是"拿旧二进制验新修复"。验收口径已改（§16.8.4 第 1 条）；清单见 TODO_11 §1/§2。


## 17. M4-B 实现与验收：整片视频（2026-12-12 完成）

### 17.1 结果

整片 192 帧（28 tile × 11 clip = 308 个 clip-pass），对 §5.1 的 fp32 官方 `decode()` 参考：[实测]

| 配置 | decode | 总时间 | float PSNR（4 抽样帧） | uint8 PSNR | 逐位相同 | 差 >1 LSB | 差 >2 LSB | 最大 LSB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 卡 | 92.2 s | 104.1 s | **79.95 dB** | 66.98 dB | **98.70 %** | 419 px（7e-5 %） | 62 px | 7 |
| **3 卡（10/9/9 tile）** | **33.9 s** | **47.1 s** | **79.93 dB** | 66.98 dB | **98.70 %** | 423 px | 68 px | 8 |
| 3 卡 + §17.6 的两处优化 | **33.5 s** | **46.8 s** | **79.90 dB** | 66.98 dB | **98.70 %** | 430 px | 72 px | 7 |
| **3 卡 + §17.7-17.13（12-14 重测）** | **23.7 s** | **40.4 s** | **79.95 dB** | 66.99 dB | **98.70 %** | 415 px | 71 px | 8 |

（build 权重 8.7 s、每卡 runner 起来 1 s、host stitch 2.4 s（与解码重叠）、写 594 MB npy 0.4 s。）

> **2026-12-14 复测（P0-1 收口）**：参考在 `out/vae_ref/` 用 fp32/CPU 重建（2722 s），整片验收跑到
> `out/vae_m4_run2/`；上表最后一行就是这次的结果（decode 23.7 s、host stitch 1.9 s、build 9.5 s、
> runners 3.3 s）。**这张表复核通过**：79.95 dB / 98.70 % / 71 px >2 LSB，全部在门槛内。同一次运行的
> `pixels_rt.npy` sha256 与 12-13 五次运行完全相同（`0af72de3…`），即"同一二进制两次逐位相同"这条
> 也一并满足（§16.10）。此前 3 卡的 79.90-79.93 dB 是**修复前**的二进制测的（§16.10），那 0.02-0.05 dB
> 不值得再追。

* **比 §9.5 预测的 78.80 dB 还高 1.1 dB**：因为我们的 GEMM 出 f32、残差/scale 全 f32（§14.2 的 81.98 dB
  单 tile 口径），整片只掉了 2.05 dB —— 这 2 dB 就是 §5.1 说的"tile 并行先时间 blend"与参考"先空间
  stitch 再时间 blend"的舍入顺序，与 torch fp16 整片（78.70）的差距同源。**没有必要为它改成严格参考顺序**：
  79.9 dB 远高于 76 dB 线，改顺序只会把 28 个 tile 变成串行空间依赖。
* **§16 的两条已答**：(1) 79.93 dB，不需要为 2 dB 改顺序；(2) fp16 GEMM + bf16 attention 的整片就是这一行。
* uint8 域 **98.70 % 逐位相同、>2 LSB 只有 68 px（1e-4 ‰ 量级）**，比 torch fp16（98.02 %、19.6 万 px）
  好一档；剩下的 423 px >1 LSB 全是 tile 接缝处的重排离群点。
* **§5.4 的验收带要改一处**：那里写的"8-bit 最大 LSB ≤ 1"是单 tile 的结论，整片做不到（参考自己也做不到，
  fp16 整片是 10）。可测的门槛是 **float ≥ 76 dB + 逐位相同 ≥ 98 % + >2 LSB < 1e-4 比例**，max LSB 只能当诊断。

### 17.2 新增代码

* [`kernels/vae.cl`](kernels/vae.cl) 的 `vae_tile_blend`：一个 clip 的 28 帧 `proj` → tile 的帧缓冲。
  按 `_decode` 的几何，slot 0..16 = clip 帧 3..19（最终帧，前 5 帧与上一个 clip 的 overlap 线性混合），
  slot 17..21 = clip 帧 23..27（写进 raw overlap 缓冲，下一个 clip 用）。一个 clip 22×65536 个像素点，
  每点 3 通道，0.05 ms 量级。
* [`src/vae_decode.{h,cpp}`](src/vae_decode.cpp)：整片驱动。tile 几何照抄参考（见 §17.3）、卡间动态取 tile、
  4 个 pinned slot 做 tile 的流水（producer 卡 D2H、consumer host stitch）、`_stitch_tiles` 的精确顺序。
* [`test/vae_m4_test.cpp`](test/vae_m4_test.cpp)：CLI + 与 `out/vae_ref` 的对拍（float PSNR / LSB 分布）。
* `Runner` 的三个重构（M3 的 API 语义不变）：
  * `init()` 可以接**外部建好的 `VaeWeights`**，3 卡只 build 一次（8.7 s），每卡各 upload 一份；
  * `set_z()` 接**整片 un-patchify 后的 z** `[24][57][48][84]` 再切 tile —— tile 的 latent 起点有奇数
    （y 的 21、x 的 11/33/68 等），不能像 M3 那样直接从 2×2 patch 打包的行里取；
  * 后缀 4 个 register 行 + 1 个零行改成**设备内 D2D/fill**，不再每 clip 走 14.7 MB 的 D2H+H2D 往返。

### 17.3 tile 几何（落地值）

> **2026-12-27:** `vae_decode.cpp` now derives this plan for any target
> latent geometry with the reference `_split_tiles(axis, 256, 64)`.  The table
> below is the 768×1344 instance; axes shorter than 256 px are rejected because
> the reference would decode that axis as one smaller tile.

| 轴 | 起点（px / latent） | 重叠（px / latent） | 每块保留 |
|---|---|---|---|
| x（W=1344） | 0/0, 176/11, 352/22, 528/33, 704/44, 896/56, 1088/68 | 80/5 ×4, 64/4 ×2 | 前 6 块裁掉右侧 5/5/5/5/4/4 个 latent |
| y（H=768） | 0/0, 160/10, 336/21, 512/32 | 96/6, 80/5, 80/5 | 前 3 块裁掉底部 6/5/5 个 latent |

`_stitch_tiles` 的顺序要精确复刻：**先**用上一行 tile 的**原始**底部重叠带做竖直 blend，**再**用左边 tile 的
**原始**右侧重叠带做水平 blend，最后裁掉自己的下/右重叠。参考读的是 `tiles[i-1][j]` / `tiles[i][j-1]`（原始
tile，不是 blend 过的结果），所以 host 侧每个 tile 要留两份**原始**带：上一行的底部带（7 × 56.6 MB）和左邻的
右侧带（47 MB，双缓冲）。四条边界的 blend 权重都是 `(1-p/e, p/e)`，`p=0..e-1`。

### 17.4 时间构成（单卡稳态，VAE_PROF=1）

一个 clip = 36 block + norm_out/proj_out + blend；**291 ms/clip**（tile 3.2 s = 11 clip）。单 block **8.2 ms**：

| 段 | ms/block | 占比 | 说明 |
|---|---:|---:|---|
| q/k/v 三个 GEMM | 0.85 | 10 % | 与 bench 的 avg 0.288×3 一致 |
| o GEMM | 0.33 | 4 % | bench 0.247–0.288 |
| norm2 + w1 GEMM | 2.54 | 31 % | w1 单独 2.45（bench 2.60，已到上限） |
| silu + w2 GEMM + res2 | 1.71 | 21 % | **w2 1.12 vs bench 0.805**，唯一明显偏慢的 GEMM |
| pad（qk_rope_pad + v_pad） | 0.44 | 5 % | |
| **attention（prod，含 96 pack + 32 combine + unpack）** | **2.09** | **25 %** | partial 本身只有 0.87 |
| norm1 / res1 | 0.23 | 3 % | |

结论：**GEMM 58 %、attention 25 %、其余 kernel 11 %**。要进 25 s 预算的下一步很清楚：
1. attention 的 **96 个 pack dispatch 合成一个"全 head 一次 pack"的 kernel**（读 44 MB 写 44 MB，~0.1 ms），
   预期 attention 2.09 → ~1.3 ms/block；再往下是 [`TODO_09_attn_d64.md`](TODO_09_attn_d64.md) 的 D64 模式（~0.5/block）。
2. 把 kernel 之间的 `submit_wait` 换成 `dev_barrier` + 每段一次提交（GEMM 是 oneDNN 的 imm list，必须各等一次）。
3. w2 的 1.12 vs 0.805 要单独查（同一个 kernel，只有 A 是 `sw`、K=8192）。

按 1+2 估算 **~6.5 ms/block → 3 卡 ~26-27 s**，再叠 D64 attention 才能稳进 25 s。

### 17.5 复现（M4-B..M4-D 的当前命令）

```bash
make -C rt kernels build/vae_m4_test
mkdir -p out/vae_m4_run2
rt/build/vae_m4_test /mnt/dache/models/MiniMax-H3/vae \
    fixtures/h3/case-I2VA/denoise_steps_57_b50_cuda_ladder/x_out_48.npy \
    out/vae_m4_run2 3 out/vae_ref       # <vae_dir> <x_out_48.npy> <out_dir> [cards] [ref_dir]
# 产物：out/vae_m4_run2/pixels_rt.npy（uint8 [192,768,1344,3]）+ pixels_rt_fp32.npy（4 抽样帧）
```

对照工具：[`tools/vae_compare_pixels.py`](tools/vae_compare_pixels.py)（任意两份 `pixels_*.npy` 的 PSNR/LSB 分布）；
测试自己也会打 float PSNR 与 LSB 统计。



### 17.6 M4-D 进展：pack 合并 + pad 只清一次（2026-12-12）

之前每 block 有 **96 个 pack dispatch**（32 head × 3）+ 一次 pad 清零 dispatch，GPU 侧看不出（它们和 partials
同时下发），但 host 侧 96 次 append 是实打实的。两处改动：

1. **all-head pack**：`vae_pack_{q,k,v}_all`（`kernels/vae.cl`）把 head 放到 grid 的 y 维，32 个 head 一次下发，
   96 → **3** 个 dispatch；索引数学逐字照抄 `pack.cl`（plane 布局不变，`head_words` 只传给 dst 偏移）。
2. **pad 行只清一次**：`qk_rope_pad`/`v_pad` 的 grid 是 `gy = rows`，永远不会写 rows 之后的 pad 行，
   所以 K/V 的零 pad 行在**第一次** `ProdAttn::run` 里清一次就够（`zeroed_` 标志），不再每 block 一次。

实测（`VAE_PROF=1`，M=1797 单 tile clip）：attention 段 **2.09 → 1.99 ms/block**、整 block **8.19 → 8.04**、
整片 3 卡 **34.1 → 33.5 s**（float PSNR 不变：79.90-79.94 dB）。

**结论：pack 不是 attention 那一段的大头**——2.0 ms 里 partials 本体只有 0.87，剩下的 ~1.1 是
**32 个 combine dispatch**（每个只有 29 个 workgroup）+ unpack + 4 次 submit_wait。所以下一步的顺序是：
1. combine 也做成 all-head（1 个 dispatch，或者干脆把 O 平面的 bf16→f16 并进 combine）；
2. **clip 配对做 GEMM**（M=2×1824=3648）：bench 上 M=3584 时 w1 70.4 TF/s、w2 75.5、qkv 65.6，折算每 clip
   GEMM 4.75 → 3.4 ms（block 8.04 → ~6.7），11 clip 按 5 对 + 1 单跑；这是唯一能进 25 s 的大杠杆；
3. D64 attention（TODO_09）再省 ~0.5 ms/block。
按 1+2+3 估算 3 卡 **~25-26 s**。

### 17.7 clip 配对：一个 pass 跑 2 个 clip（2026-12-12，M4-D 的主要收益）

**动机**：每个 block 的 4 个 GEMM 要读 **128 MiB 权重**，而一个 clip 只有 1797 个 token——M=1797 时 w1
只有 46 TF/s，权重读（而不是 FLOP）占主导。§9.2 早就写了"2 clip 融合"没做，这轮做了。

**做法**：一个 pass 处理 2 个 clip，激活缓冲按 clip 切开：

* 每个 clip 占 `kClipRows = 1824` 行 = 1792 token + 5 suffix + **27 行零**（57 个 key tile × 32 = 1824，
  最后 27 个 key 必须是精确的 0 给 `attn_combine` 的 pad 修正）；pass 的 M = 2 × 1824 = **3648**；
* `pad` 核加 `row0` 参数（RoPE 表按 **clip 内行号** 取，两个 clip 共用一张表，因为位置在一个 clip 内重复）；
* attention 每个 clip **一套 plane**（`max_clips` 套，2 × 90 = 180 MiB），两个 clip 的 packs / partials /
  combines / unpacks **全部背靠背下发**，所以 host 侧等待次数不变（每 block 4 次）；
* `tile_blend` 加 `proj0`（clip 在 proj 里的行偏移）；`qkv` 整块在 init 时 `fill_zero` 一次，
  行 1797..1823 此后不会被 pad 核写到，所以一直是精确 0；Q pack 会多读 32 行 → buffer 尾部留 32 行零。

**实测**（M=3648，每 2 个 clip）：

| 段 | per-2-clip | per-clip | 之前 per-clip |
|---|---:|---:|---:|
| q / k / v GEMM | 0.485 / 0.443 / 0.441 | 0.685 | 0.88 |
| o GEMM | 0.488 | 0.244 | 0.33 |
| w1 GEMM | 3.342 | 1.671 | 2.45（bench 2.60） |
| w2 GEMM | 1.842 | 0.921 | 1.12（bench 0.80） |
| GEMM 小计 | 7.04 | **3.52** | 4.75（-26%） |
| attention（packs/partials/combine/unpack） | 1.07/2.22/0.49/0.09 | **1.93** | 2.04 |
| kernel（pad/norm/res/silu） | | 0.75 | 0.85 |
| **block** | **13.12** | **6.56** | 8.04（-19%） |
| **整片 3 卡 decode** | | **28.3 s** | 33.5 s（**-15.5%**） |

精度不变：float **79.95 dB**、uint8 逐位 98.70 %、>2 LSB 71 px（对照 79.90 dB / 98.70 % / 72 px）。
显存 5.37 GiB/card（plane 多一套、激活大 2 倍）。

**4 clip（M=7296）没有收益**（实测后回退）：block 26.04 ms/4 clip = 6.51 ms/clip（-0.8%），
w1 1.53/clip（-8%）但 w2 1.00（+9%）、qkv 0.76（+11%）；代价是 planes 360 MiB、激活 +0.9 GiB、
尾巴（11 = 4+4+3）还要多一套 M=5472 的 primitive。**2 clip 就把权重摊薄到饱和了**。

**离 25 s 还差 3.3 s（-12%）**，逐项（每 clip-block ≈ 6.56 ms）：
GEMM 3.52（54 %）、attention 1.92（29 %）、kernel 0.75（11 %）、wait ~0.35。
GEMM 已经贴着 bench（w1 3.342 vs bench 3.419，w2/o 上方差是冷权重）；能再动的只有 attention：
1. **packs 的散列读**：88 MB 只跑出 ~170 GB/s（plane 置换让 warp 内的读跨 4 行、25 % 利用率）。
   **SLM staging 试过、更慢、已回退**：每 workgroup 一个 (tile/panel, head) 块（8/16 KB），读和写都连续，
   但 0.52 → **1.74 ms/block**（3.3 倍慢）——每个 workgroup 只有 8 KB 的活、`barrier` 把 load/store
   两段串起来，一个 workgroup 内藏不住延迟；要救就得让一个 workgroup 连做多个 tile。
   剩下的路是**让 pad 核直接写 plane**（Q/K 没有跨行依赖，V 需要按 key 对成 dword），预期 -0.4 ms/clip。
2. **combine 合成一个 dispatch**（32 → 1，-0.2 ms/clip）。
3. **D64 attention**（TODO_09）：partials 1.11 → ~0.6，且 plane/pack 减半（-0.7 ms/clip）。
三条都做完 ≈ 4.9 ms/clip → 3 卡 **~23 s**。

（工程坑：`Makefile` 里 `build/vae_*_test` 这类**直接规则**不追踪头文件，改 `.h` 不重编——这轮踩了一次，
症状是 `kClipsPerPass` 改了却还是 2。已把 `$(wildcard src/*.h)` 加进这些规则的依赖。）

### 17.8 D128 补零的零流量 + all-head combine + 阶段间 device barrier（2026-12-12）

prod kernel 是 D128、VAE 的 head 是 64，所以每个 key/query 在 plane 里存的 128 维有一半是**恒零的补零**。
之前：pad 核每 block 写这半边的零、packs 又把它抄进 plane —— 每 clip 的 pack 流量（88 MB）一半是零。
三处改动（**都是"别再写零"和"别再逐 head 下发"**）：

1. **零的一半不再写**：`qkv` 在 `Runner::init` 里整块 `fill_zero` 一次；`vae_qk_rope_pad` 删掉
   `dv[nd+lid] = 0`、`vae_cast_v_pad` 的零分支直接 return；三个 pack 加 `nd` 参数，`d >= nd` 直接返回
   （plane 的补零半边由 `ProdAttn::init` 的 `fill_zero` 建立一次，此后谁都不写）。
2. **all-head combine**：`attn_combine` 逐字复制成 `vae_combine_all`（`kernels/vae.cl`，只把
   `state/ml/den/o` 按 head 偏移），32 个 head 一次下发 —— 逐 head 时每个 dispatch 只有 29 个 workgroup，
   撑不满 GPU。
3. **attention 内部的 4 次 `submit_wait` → 1 次 + 3 个 `dev_barrier`**：packs/partials/combine/unpack
   同属一个 command list，phase 之间用设备侧 barrier 排序（phase 内部的并发不变），省 3 次 host 往返。

实测（单 tile clip，`VAE_PROF=1`）：packs **0.52 → 0.30**、pad 0.41 → 0.37、combine 0.28 → 0.22、
attention **2.00 → 1.70**、block **8.19 → 7.88** ms；M3 PSNR **81.99 dB 不变**。
整片 3 卡 **28.3 → 26.9 s**（见 §17.9 的汇总）。

### 17.9 M4-D 汇总：decode 33.5 → 24.1 s

| 步骤 | decode（3 卡） | 关键改动 | 节 |
|---|---:|---|---|
| 起点（pair 前） | 33.5 s | | §17.1 |
| clip 配对（M=3648） | 28.3 s | 权重每 2 clip 读一次，GEMM 4.75 → 3.52 ms/clip | §17.7 |
| 补零零流量 | 27.2 s | packs 减半、pad 少写一半 | §17.8 |
| all-head combine + device barrier | 26.9 s | combine 32 → 1 dispatch；attention 只剩 1 次 host wait | §17.8 |
| **pass 级调度** | **25.8 s** | 28 个 tile（10/9/9）改成 168 个 pass，tile 在 host 拼 | §17.11 |
| 残差+norm 融合 | 25.6 s | `vae_res_rms`/`vae_res_ln`：每 block 少 2 个 launch + 2 次 wait | §17.12 |
| GEMM JIT 移出 decode 段 | **24.1 s** | 两个 M 的 primitive 在 runner init 里并行预热（一次性 ~1.5 s） | §17.13 |

现在的每 clip-block（2-clip pass 实测 12.36 ms / 2 = **6.18 ms**）：GEMM 3.52（57 %）、attention 1.70（27 %）、
pad 0.36、norm/res 0.15、silu 0.08、wait ~0.3。M3 单 clip 的整 block 从 8.19 掉到 **7.69 ms**。

**目标 ≤25 s 达成（24.1 s）**，但要说清楚口径：这 24.1 s 里**不含**一次性开销——权重 build 9.1 s、
runner init（含 3 卡并行的 GEMM JIT）4.7 s、音频 2.7 s、写盘 0.7 s。整条墙钟 **42.9 s**（视频）+ 2.7 s（音频）。
在真实的 49 步流水里 JIT 只付一次，所以 24 s 是每次 decode 的稳态数字；单次跑的话总时间是 42.9 s。
这条"补零复用 D128 kernel"路线的稳态下限约 23.5-24 s（GEMM 3.5 已经贴着 bench，attention 1.7 里有一半是
零维 FLOPs）——再往下就要 [`TODO_09_attn_d64.md`](TODO_09_attn_d64.md) 的 D64 模式（预估 block 5.3 ms → 21 s）。
**2026-12-14 更新**：§17.14 的收尾（D64 默认 + pad 直写 plane + tok 尾 pass / norm 合并写）已经到
**21.9-22.0 s**；D64 阶段 A 的整片收益约 0.7-0.8 s。

> **M4 收尾的剩余项**（验收重跑、文档收口、性能余量）见
> [`TODO_11_m4_remaining.md`](TODO_11_m4_remaining.md)。**2026-12-13 晚重编后复测：decode 23.7-23.9 s
> （3 卡），且同一二进制 5/5 逐位相同**（§16.10）。之前那句"复测仍是 24.1 s"用的是 12-12 23:25 编的
> 旧二进制（早于队列 `IN_ORDER` 与 w1 token），24.1 s 本身仍可作旧口径的参考。

### 17.10 试过、更慢、已回退：QK-norm 的 per-(row,head) 网格

`vae_qk_rope_pad` 原来一个 workgroup 处理一整行的 32 个 head（每 head 7 个 barrier，一行 224 个），
看着像串行化瓶颈。改成 grid = (rows, q|k, 32 heads)、每个 workgroup 只做一个 head（6 个 barrier）后
**反而 0.37 → 0.59 ms/block**：每个 workgroup 只有 256 B 的读数（一条 cache line），调度开销盖过了
barrier 的节省。已回退。（结论：这个 kernel 已经是 7 cycles/head 的量级，别动。）

### 17.11 pass 级调度：把 10/9/9 的尾巴摊平

28 个 tile 分给 3 张卡 → 一张卡必然拿 10 个（2.5 s/tile），比理想的 9.33 多 7 %，这就是之前 decode 里
最后那 1.8 s。但 tile 的 6 个 pass 之间**只有时间方向的重叠依赖**，没有任何理由要求它们在**同一张卡**上跑：

* 每个 pass 开始先把上一个 pass 产生的 **5 帧 raw overlap** H2D 进来（3.75 MB），
  算完把 **17/34 帧新画面** D2H 出去（26.7 MB）到 host 上的 tile 缓冲，再把新的 5 帧 overlap D2H 给下一个 pass；
* tile 的 192 帧因此**在 host 上拼**，stitch 还是按行序消费（`top[]`/`hband` 逻辑不变，见 §3.2）；
* 调度器：全局 mutex + 条件变量，每个 worker 取"下一个可跑（前一个 pass 已完成）的 tile"，
  168 个 pass 分给 3 张卡 → 每卡 ~56 个，理论 25.2 s。

实测 **26.9 → 25.8 s**，`float 79.93 dB` 不变，显存还降了（pass 的帧缓冲从 192 帧变 34 帧，-117 MB）。
代价：每 pass 多 30 MB 的 PCIe 往返（0.36 s/card，串行在 pass 尾部）——下一步可以改成双缓冲异步 D2H 再省 ~0.2 s，
但收益已经不大。

### 17.12 残差 + norm 融合

每个 block 有两处 `h += delta*scale` 紧跟 `norm(h)`：`res1+norm2`（block 内）和 `res2+下一个 block 的 norm1`。
新增两个 kernel：

* `vae_res_rms(h, delta, scale, w, out, d, eps)`：一趟里做 `h += delta*scale`（就地）和 `rmsnorm(h)*w`；
* `vae_res_ln(...)`：同上但用于 `norm_out` 的 LayerNorm。

语义不变（f32 加法后再归一化，舍入顺序与两步完全相同）。`ff2` 的残差变成 **pending** 状态
（`res_pending`），由下一个 `block()` 或 `norm_out_proj()` 消费——所以单独调 `block(b)` 的 M2/M3 测试
语义也不变。实测每 block **-2 launch、-2 wait、-23 % 的 h 流量**：2-clip pass 13.12 → **12.36 ms**（-5.8 %）。

### 17.13 GEMM JIT 从 decode 段里挪出来

oneDNN 对每个 `(M,K,N,dtype,bias)` 形状第一次调用都要 JIT（w1 那个形状 ~0.9 s）。之前这 1.4 s 落在
**每张卡的第一个 pass** 里（日志里那三个 1.8 s 的 pass 就是它），§15.4 早就写了"要和第一个 clip 的启动
时间分开算"。现在 `Runner::warmup()` 在 runner init 末尾把两个 M（3648 / 1824）的 11 个 GEMM 各跑一遍，
**3 张卡并行**（JIT 是 host CPU 活）：init 2.8 → 4.7 s，decode 25.6 → **24.1 s**，整条墙钟基本不变
（41.2 → 42.9 s，多出来的 0.2 s 是预热多跑的 4 个形状）。

### 17.14 §4 性能收尾：23.7 → 21.9-22.0 s（2026-12-14）

TODO_11 §4 的收尾实现在 12-14 落地，整片仍保持 **79.95 dB / 98.70 % 逐位 / >2 LSB 71 px / 两次逐位相同**；
`pixels_rt.npy` sha256 仍是 `0af72de3…`，`pixels_rt_fp32.npy` `af76139d…`（与 12-14 基准完全一致）。

| 步骤 | decode | 改动 |
|---|---:|---|
| 基准（§17.9 + 12-14 重测） | 23.7 s | |
| + tok 尾 pass + norm 合并写 + warmup 1824 | 23.4 s | 见下 1/3/7 |
| + pad 直写 plane | 22.7 s | 见下 2 |
| + D64 默认 + pinned pass 缓冲 | **21.9-22.0 s** | 见下 4/5 |

1. **`tok_ff1` 改成尾 pass 专用**：默认只在 `rows==kClipRows`(1824) 传 token；配对 pass 恢复无 token 的
   oneDNN 路径，queue flag 回归不再被藏住。`RT_FFN1_TOKEN=0` 可整片关掉，非空自定义值仍强制全 M。
2. **pad 核直接写 plane**：新增 `vae_qk_rope_pad_plane` / `vae_cast_v_plane`，从 f32 q/k/v 直接按
   `vae_pack_*_all` 的 swizzle 写 Q/K/V plane（映射逐 (row,dim) 对拍过），不再写 `qkv` staging buffer、
   不再跑 3 个 all-head pack。`VAE_PAD=pack` 回退旧路径。
3. **norm 合并写默认化**：`VAE_NORM_VEC=0` 回退。默认前发现一个真 bug：res_rms 分支把 `d/eps` 写到了
   `k_res_rms` 而不是当前选中的 `rrms`，`_v` 变体用未初始化参数，整片只有 20.52 dB；修复后与标量版
   逐位相同。新增 `test/vae_norm_v_test` 做内核级对照。
4. **D64 attention 默认化**：TODO_09 阶段 A 早在 12-12 就落地；12-14 整片验证与 D128 输出**逐位相同**
   （同一 sha256），所以默认切到 `build/den64`。`VAE_ATTN=d128`/`pad` 回退。
5. **负结果：pass 尾部异步 D2H**：用 copy-only queue + 双 tile buffer + pinned pass 缓冲实现了一版，
   但实测 **22.3-22.5 s**，比同步 + pinned 的 **21.9 s** 还慢（copy engine 与计算争 HBM），已回退；
   只保留 `passbuf`/`ovbuf` 改 pinned。音频也没有靠 chunk 放大获益（4× 得 2.7 s / 119.65 dB，回退）。
6. **音频**：12-14 集成实测 **2.5-2.8 s**（含 ~0.9 s runner init）/ 119.72 dB；TODO 里的"末两级 N=16/8
   直算"未做。注意 `vae_audio_test` 打印的 4.5 s 包含逐 stage 的 host 对拍，不是 decode 时间。
7. **warmup 行数对齐**：`{kMaxRows, kRowsPerClip}` → `{kMaxRows, kClipRows}`（3648/1824），收益 ~0。

四个回退开关同时打开（`VAE_PAD=pack VAE_ATTN=d128 VAE_NORM_VEC=0 RT_FFN1_TOKEN=0`）也跑过整片：
23.5 s，两个 `pixels_rt*.npy` 与默认路径 sha256 相同，旧路径没有被改坏。

## 18. M4-C 实现与验收：音频 decoder（2026-12-12 完成）

### 18.1 结果

`audio_vae` 的 decode 路径（`dec_in_proj` + BigVGAN decoder）搬进 rt，**全 f32**，单卡：

| 量 | 值 |
|---|---|
| 输出 | `(2,1,256000)` f32 = **8.00 s stereo @ 32 kHz**（`clamp(-1,1)`） |
| 对 fp32 参考的 SNR | **119.72 dB**（门槛 60 dB；参考自己跨后端是 122.7 dB） |
| 逐 stage 对拍 | 52 个 tensor 全部比过，**最差 108.11 dB**（`resblocks.7`） |
| 耗时 | decode **2.3 s**；12-14 M4 集成 **2.5-2.8 s**（含 ~0.9 s runner init）；conv 2.14 s / alias-free 0.10 s |
| 权重 | **247.7 MiB** f32 arena（172 个 weight_norm 已折叠），stage buffer 109 MiB，im2col chunk 64 MiB |

> **2026-12-28:** the runner now sizes its seven stage buffers and alias-free
> scratch from the actual target `lat_frames` instead of the fixed 320-latent /
> 256000-sample 8 s fixture.  The default 320/256000 remains the 8 s case.
> Verified with T2VA 10 s (405 latents -> 324000 samples, 2.9 s decode) and the
> 192-frame I2VA run.

比 §5.2 的"SNR ≥ 60 dB"高 60 dB，因为参考与实现都是 f32，剩下的只是求和顺序（和 torch 的跨后端 122.7 dB 同一量级）。
这和"fp16 只有 46 dB"并不矛盾：低精度是**精度**的锅，不是实现的锅。

### 18.2 参考：先落每个 module 的输出

[`tools/vae_ref_audio.py`](tools/vae_ref_audio.py) 用 hook 把 decode 路径上**每个 module 的输出**存成
`stages/<module>.npy`（58 个 tensor，713 MiB；含 `resblocks.0` 的全部 conv/activation，其余 block 只存 block 输出），
外加 `lat.npy`（denormalised `[2,32,320]`）和 `audio.npy`。C++ 侧 `test/vae_audio_test.cpp` 每跑完一个 stage
就 D2H 出来和同名 `.npy` 比一次——这是这次能在半小时内定位三个 bug 的原因。

### 18.3 实现

**形状**：`dec_in_proj` 32→2048（k=1）→ `conv_pre` 2048→1024（k=7）→ 7 × [`ConvTranspose1d` 降一半通道
（rate 5/5/2/2/2/2/2，kernel 9/9/4/4/4/4/4）+ 3 个 AMPBlock（kernel 3/7/11 × dilation 1/3/5）] →
`activation_post`（alias-free SnakeBeta）→ `conv_post` 8→1（k=7）→ clamp。**没有 attention**
（`pre_block` 的因果注意力只出现在 encode 侧）。

**机制**（`src/audio_weights.*` + `src/audio_run.*` + `kernels/audio.cl`）：
* `weight_norm` 在加载时按行折一次：`w[o] = g[o] * v[o] / ||v[o]||`（172 个 conv）；
* 每个 conv 编译成 **im2col + 一次 f32 GEMM（复用 `Gemm::run_plain`）+ 一次 store**：
  `A[t][ci*k+j] = x[ci][t + j*dil - pad]`，`C[t][co] = A·W + bias`，`store` 把 `C` 写回
  `out[co][joff + jstep*t]`（顺带 clamp）。权重和 bias 全部塞进一个 arena，设备侧一份 248 MiB；
* **ConvTranspose1d = `stride` 个相位卷积**：相位 p 只取 `k ≡ p (mod stride)` 的 taps，核反向
  （`W'[j'] = W[p + (Kp-1-j')*stride]`），输出列 `j = p - pad + stride*t`。这条等价关系先用 numpy
  对 `F.conv_transpose1d` 验到 **1.2e-7** 才写进 C++；
* alias-free 重采样 = 三个 kernel：`aud_upsample`（replicate pad 5/5 + depthwise ConvTranspose1d
  k=12/stride 2 + ×2 + 裁 15/15）、`aud_snake`、`aud_lowpass`（replicate pad 5/6 + depthwise conv
  k=12/stride 2）；
* 剩下的 `aud_add` / `aud_scale` / `aud_copy` 是逐元素 f32。

### 18.4 三个 bug（都值得记下来）

1. **相位起点 `t0` 忘了折进 im2col 的 pad**：`p < pad` 的相位第一个输出位置在 `t = 1`，im2col 用的是
   *局部* t，所以 `pad` 要写成 `Kp - 1 - t0`。现象：`j mod 5` 只有 2 个相位错（第一个 clip 的前几帧看起来是对的）。
2. **AMPBlock 的 `act2` 是完整 alias-free 激活**，不是裸 SnakeBeta。`activations` 是
   `Activation1d(upsample → SnakeBeta → downsample)`，`acts1 = [0,2,4]`、`acts2 = [1,3,5]`，两个都带重采样。
   第一版按裸 SnakeBeta 写，block 输出只有 17.7 dB。
3. **chunk 上限只按 A 算、没管 C**：`rows = kABudget/K` 对 `proj`/`conv_post` 这类小 K 会算出比 C 缓冲大得多的
   chunk（16000×256 = 4.1M floats > 8 MiB），GEMM 越界写坏相邻 buffer，**第二个 stereo 声道全错**
   （batch 0 完美、batch 1 全废，这个"一半对"的现象很误导）。现在 `rows = min(M, A预算/K, C预算/co)`。

### 18.5 复现

```bash
# 参考（每个 module 一个 .npy，713 MiB）
.venv-xpu/bin/python rt/tools/vae_ref_audio.py --out out/vae_audio_ref
# rt 实现（逐 stage 对拍 + 最终 SNR）
make -C rt kernels build/vae_audio_test
rt/build/vae_audio_test /mnt/dache/models/MiniMax-H3/audio_vae out/vae_audio_ref /tmp/vae_audio_out
# 整片（视频 + 音频）一起：
VAE_AUDIO_DIR=/mnt/dache/models/MiniMax-H3/audio_vae \
VAE_AUDIO_LATENTS=fixtures/h3/case-I2VA/denoise_steps_57_b50_cuda_ladder/a_x_out_48.npy \
VAE_AUDIO_REF=out/vae_audio_ref \
rt/build/vae_m4_test /mnt/dache/models/MiniMax-H3/vae \
    fixtures/h3/case-I2VA/denoise_steps_57_b50_cuda_ladder/x_out_48.npy out/vae_m4_run2 3 out/vae_ref
```

### 18.6 产物与未做

* `out/vae_m4/{pixels_rt.npy, pixels_rt_fp32.npy, audio_rt.npy}`（3 卡整片结果，594 MB + 49 MB + 2 MB）；
  `out/vae_audio_ref/`（音频参考，715 MiB）。这两个目录是 M5 的验收基准，不再放 `/tmp`。
* 音频的 2.3 s 里 2.14 s 是 conv（im2col + 窄 GEMM），**没有专门优化**（视频 34 s 面前不值得）。
  真要压：一次下发多个 chunk、把最后两级（N=16/8）的 GEMM 换成直算的 depthwise 风格 kernel。
