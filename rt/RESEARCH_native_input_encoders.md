# RESEARCH — 原生 C++ 输入编码器：缺失算子与模型并行

> 日期：2026-12-25  
> 决策（用户）：**native C++ + `rt` 单可执行文件；默认精度 BF16；支持多图/多视频/参考音频；target 4–15s；P0 先做缺失算子与模型并行。**  
> 追加决策（2026-12-25）：接受 streaming；权重可用 **cinfba**；做 A/B 预算与容量报告（见
> [RESEARCH_native_encoder_budgets.md](RESEARCH_native_encoder_budgets.md)）；保留官方 FP32，
> **第一版 VAE encoder 全 FP32，video encoder 用 oneDNN 3D convolution 直接算**；A750 无 TF32 XMX，
> 不再做 TF32；多参考/参考音频 runtime layout 放 **P1**；不链接 FFmpeg，媒体由脚本调用
> ffmpeg 预处理。  
> **v1 并行决策（2026-12-25 最终）：所有 workload 使用 A+tDP = text A（Ulysses）+
> vision temporal DP（tDP）；P=2–8。** text A 的权重/embedding replicated，text
> QKV/O 走 host-staged A2A，**没有 text all-reduce**；vision 每卡完整 tower、按
> temporal patch 平面切、不 TP、无 vision A2A/all-reduce，最终 gather pooler +
> 3 deepstack。text A 的序列/head 切分以 Ulysses A2A 为准（历史 text B 的 text TP
> 映射见 §6.2/§6.5，仅作对照）。DiT 仍是 Ulysses/A2A；v1 不支持 15s target +
> 15s reference；未来加卡 + latent 常驻 cinfba 见
> [TODO_20_self_contained_inputs.md](TODO_20_self_contained_inputs.md) §12。
> **2026-12-25 最终决定所有 workload 使用 A+tDP；实现待接入。** vision B、text B
> 保留为历史/对照。  
> **Step-1 实测**：text A A2A W1/W2 225/1,182 ms，vision gather 22.7/131.6 ms；
> **A+tDP W1≈5.45 s、W2≈12.32 s**（按 270 TFLOPS、9 GB/s 权重、实测 A2A/gather）。
> 历史 tDP W1 3.81 s 更快，但最终统一 A+tDP；见预算报告 §4.13–§4.15。  
> 相关：[TODO_20_self_contained_inputs.md](TODO_20_self_contained_inputs.md)（去 fixture 的总体背景）、
> [TODO_18_ref2va.md](TODO_18_ref2va.md) §5.3/P2、[TODO_15_P_scaling.md](TODO_15_P_scaling.md)（现有 DiT 并行模型）、
> [RESEARCH_native_encoder_budgets.md](RESEARCH_native_encoder_budgets.md)（A/B 预算、4–15s 容量报告）、
> [RESEARCH_vision_temporal_dp.md](RESEARCH_vision_temporal_dp.md)（vision t-slice/算子分析）、
> [SPEC_gqa_attention.md](SPEC_gqa_attention.md)（text GQA attention 算子规格）、
> [GQA_ATTN.md](GQA_ATTN.md)（GQA 算子实现/验证状态）  
> 结论先行：**算子和并行都要做，但第一硬约束不是 kernel，而是内存：**  
> 1. Qwen3-VL 权重：BF16 约 **47.97 GiB**，cinfba 约 **35.98 GiB**（embedding + 50 层 + vision；2026-12-27 实测 v4 package **36.64 GiB**），
>    4×A750 只有 **30.16 GiB**；全部常驻不可能，必须 host/disk 逐层 streaming。  
>    （tDP 在 P=4 时 text 8.5 + embedding 1.09 + 完整 vision 0.83 约
>    **10.43 GiB/卡**；P=8 约 **6.18 GiB/卡**，权重可能常驻，但当前 4 卡必须
>    streaming，host package/phase 仍要处理。）  
> 2. 官方 **video VAE encoder 和 audio VAE 都是 FP32**；**v1 VAE encoder 全 FP32**，
>    video encoder 用 oneDNN 3D convolution 直接算；不再使用 TF32。audio VAE
>    decoder 官方 FP32（当前 runtime 也是 f32）；video VAE decoder 当前 runtime 仍
>    是 f16，不在这次“全 FP32”变更范围内。
>    （A750 的 Xe-HPG 本来也没有 TF32 XMX；oneDNN/gemmstone 的 TF32 DPAS 只对
>    Xe-HPC。）
> 3. 当前 4×A750 的 DiT 在 5s/3.75s 时 per-card 已接近 7.5GB。**15s target 单独已实测可跑**
>    （T2VA，26.69 GiB，90.5 s/step）；15s target + 15s reference 预计 S≈232k，4 卡很可能
>    放不下，**v1 不支持该组合**；未来加卡/ latent 常驻 cinfba 见 TODO §12。
>    开源模型只有 full attention，官方 sparse attention 未发布。  

## 1. 现有 C++ 运行时：已经有什么、缺什么

### 1.1 已有能力（可直接复用或改造）

`rt/src/` 当前是 DiT + VAE decode + LoRA/AdaLN 的纯 C++/Level Zero 实现：

- DiT 尺寸（`RealDims`）：d=5376、F=14336、H=56、head_dim=128、50 layers、
  patch=96、text_dim=5120、3-axis RoPE 96.
- DiT 并行：**权重 replicated**；序列按 64 行切到 P 卡；attention 是 Ulysses，
  QK/V/O 通过 host-staged A2A 按 head 重排；每个 card 每层从 host weight package
  fetch 权重。见 `TODO_15_P_scaling.md` 和 `src/rt.h` / `src/card.cpp`。
- GEMM：`Gemm::run_plain()` 已支持 plain BF16/FP16/FP32，带 bias、`wlayout=1`
  （checkpoint 的 [N,K] 布局）；`run_cinfba()` 是 DiT 的 12-bit cinfba 路径。
- 算子：RMSNorm（`kernels/pack.cl`）、residual、QK norm + 3-axis RoPE、
  SiLU-mul、full self-attention（head_dim 128）、A2A、AdaLN/LoRA、VAE decoder
  （f16）、audio decoder（f32，1D conv/im2col/oneDNN GEMM、SnakeBeta）、
  safetensors/npy/npz reader。
- 模型/权重量化：DiT 的 weight package 是 12-bit cinfba（当前 Ref2VA 包
  26.92 GiB），不是 BF16；VAE decoder 是 f16；audio decoder 是 f32。

### 1.2 缺口（本报告的主体）

- **没有 Qwen3-VL**（text/vision）C++ 实现；
- **没有 token embedding**、vision patch embed、通用 LayerNorm（只有 VAE decoder
  的 `vae_layer_norm` 可参考）、GELU、mrope、3D/atomic position、GQA/causal
  attention、deepstack、patch merger；
- **没有 conv3d / GroupNorm / tiled video VAE encoder**；
- **没有 audio encoder**（1D conv encoder block、Snake1d、pre_block causal
  attention、mean_proj；现有 audio.cl 只有 decoder 的 SnakeBeta/上采样）；
- **没有 all-reduce / tensor parallel**；现有只有 A2A 和 replicated weights；
- **没有 tokenizer / Qwen3-VL processor / H3 presentation / media decode /
  target geometry / scheduler 生成 / target noise RNG**；
- **没有多参考 layout**：`RealCase` 的 `tags` 只按 `[text | 连续 visual cond |
  target audio | target video]` 切，`video_runs` 只有两段，`t_cond` 只有一个；
  `rows_per_frame=1008` 写死；reference audio/多参考/不同分辨率 reference 不支持；
- **没有 phase/model manager**：当前只加载 DiT + VAE decode；要在一可执行文件里
  依次跑 Qwen3-VL、VAE encoder、DiT、VAE decode，必须管理 host/GPU 生命周期。

## 2. Qwen3-VL 文本（H3-Encoder）

### 2.1 配置与输出

从 `/mnt/dache/models/MiniMax-H3/text_encoder/config.json` 和当前
transformers/SGLang 实现：

| 项 | 值 |
|---|---|
| language layers | checkpoint 64 层；H3 只用前 **50** 层（`hidden_states[50]`） |
| hidden | 5120 |
| attention | 64 Q heads / 8 KV heads（GQA，8 Q per KV），head_dim 128 |
| MLP | gate/up 5120→25600，SiLU，down 25600→5120（SwiGLU） |
| vocab / embedding | 151936 × 5120 |
| RMSNorm eps | 1e-6（pre-attn / pre-MLP / q_norm / k_norm） |
| RoPE | mrope interleaved，sections [24,20,20]，head_dim 128 |
| attention bias | 无（text attention_bias=false）；MLP 无 bias |
| 输出 | 50 层后的 hidden state（H3 把 final norm 当 identity；不需要 lm_head） |
| context | 文本 + 所有 reference 的 vision tokens 在同一条因果序列里 |

**精密核对**：SGLang 的 `MINIMAX_H3_QWEN3VL_SELECTED_LM_LAYER=50`，把
language model 截到 50 层并把 `language_model.norm` 置为 identity；diffusers
的 `get_qwen3vl_prompt_embeds()` 为了避免把 final-norm 当 conditioning，
要求模型有 >50 层并取 `outputs.hidden_states[50]`。因此有效语言权重是
**50 层**，不是 64 层；diffusers fixture builder 为满足 helper 索引会加载
51 层，最后多出的那 1 层不应影响条件输出。做 native 对拍时要明确这一点。

从 safetensors 统计的 BF16 权重：

| 组件 | BF16 大小 |
|---|---:|
| token embedding（151936×5120） | **1.449 GiB** |
| 50 个 language layers | **45.41 GiB** |
| vision tower（含 3 个 deepstack merger） | **1.109 GiB** |
| **合计（不含 lm_head/final norm）** | **≈ 47.97 GiB** |

（如果按 51 层加载，约 48.88 GiB；config 中 51–63 层约 11.8 GiB、
lm_head 1.45 GiB，H3 不需要。）

**用户已确认权重可用 cinfba**：12-bit（1.5 B/value）时，50 层 34.06 GiB、
vision 0.832 GiB、embedding 1.087 GiB，合计 **35.98 GiB**；每层 text
0.681 GiB。内存/并行见 §6 和 [RESEARCH_native_encoder_budgets.md](RESEARCH_native_encoder_budgets.md)。

### 2.2 需要的 text 算子

| 算子/层 | 现有可复用 | 需要实现/核对 |
|---|---|---|
| token embedding gather | 无 | 151936×5120 的 cinfba v4 embedding stream；按 token ids decode 行；输出 BF16/f32 给 runtime 的 `prompt_embeds` |
| pre-attn RMSNorm | pack.cl 有 RMS 系列，但面向 DiT | 5120、eps=1e-6、f32 variance；输出 BF16 |
| q/k/v/o 线性 | `Gemm::run_plain` BF16 + bias 支持 | QKV 8192/1024/1024、o 8192→5120、MLP 25600；无 bias；权重流式加载 |
| q_norm / k_norm | pack.cl `qk_norm_rope` 有类似逻辑 | head_dim=128、eps=1e-6、GQA head 映射 |
| mRoPE | DiT 的 3-axis 96 维 cos/sin 表不适用 | interleaved [24,20,20]、128 维、3 个 axis 的 position_ids；cos/sin 生成/应用 |
| attention | DiT 的 full self-attention 内核 | **causal** 掩码、**GQA 64Q/8KV**、head_dim 128、序列并行/head 并行 |
| SwiGLU | pack.cl `silu_mul`（DiT 形状） | 5120→25600 gate/up，silu(gate)*up；无 bias |
| residual | 现有 | 直接复用 |
| deepstack | 无 | vision tower 的 3 个 deepstack 特征注入到 **language layer 0/1/2** 的视觉位置 |
| multimodal scatter | 无 | 把 vision pooler features 填入 prompt 的 vision placeholder 位置 |
| output | runtime 期望 f32 prompt_embeds | 50 层 hidden BF16 → f32；无 final norm/lm_head |

### 2.3 text 侧并行

- GQA 意味着 8 个 KV head 要在 4 卡之间正确分组（每卡 2 个 KV head、16 个
  Q head）；head 切分必须按 KV group 对齐，不能任意切 Q head。
- causal attention 需要 mask；但若沿用现有 Ulysses 的 head 重排，每卡拿到
  “自己 heads 的全部 token”，causal mask 很自然；不需要每卡持有全部 heads。
- text + vision 在同一个 sequence 里；text 的 token 分片和 vision token 的
  分片必须来自同一套序号；deepstack 的 scatter-add 也要落到正确 token。
- 输出 `prompt_embeds` 是 `[n_text,5120]` f32；native 要把它交给 DiT 的
  text stream。DiT 当前按 sequence 行切卡；两套 sequence 并行的行布局要能对齐
  （或做一次 gather/scatter）。
- 如果坚持 SGLang 风格的 **tensor parallel（TP）**，需要新写 TP linear、
  all-reduce、TP attention head 映射；这是另一套并行机制（见 §6）。

## 3. Qwen3-VL vision tower

### 3.1 配置/规模

`vision_config`：

- 27 layers；hidden 1152；16 heads；head_dim 72；intermediate 4304；
  LayerNorm eps 1e-6；GELU（MLP 是 `gelu_pytorch_tanh`；patch merger 的
  `nn.GELU()` 是默认 exact 版本）。
- patch：spatial 16×16、temporal 2；spatial merge 2×2；in_channels 3；
  patch embed 是 Conv3d(3→1152, kernel 2×16×16, stride same) + bias。
- 学习位置表：2304（48×48）个位置，按 grid 做 bilinear interpolation；
  再加 2D axial vision RoPE（head_dim 72）。
- deepstack：在 vision block 8/16/24 后经 3 个 `deepstack_merger_list`
  取特征；text 侧注入到 language layer **0/1/2**。
- attention：**每个 temporal patch 平面**（`grid_thw` 的 t 维；`temporal_patch_size=2`
  的 2 帧经 patchify 后）单独一个 `cu_seqlens` 段，段长 `h*w`，段内 spatial
  **full（非 causal）** attention；不同 t、不同 reference 之间都不互相 attention；
  16 heads；无 GQA。**不是整个 reference 一个 full attention。**
- merger：pooler merger（`use_postshuffle_norm=False`）和 3 个 deepstack
  merger（`use_postshuffle_norm=True`），hidden 1152→4608→5120；LayerNorm+
  GELU+linear。
- 视觉 token 数：当前 90 帧 LineartAnime fixture 的 video grid 为
  `[4,48,84]`，16,128 个 patch → **4,040** 个 vision token（log 里的 4040；
  4,032 patches + 8 label/special 相关 token）。15s reference 在 2fps 采样下
  约为 temporal grid 15，patches ≈ 15×48×84=**60,480**，vision token ≈
  **15,120**。9 张图约 9×4,032=36,288 patch → 9×1,008=9,072 token；
  多参考最大量级约 **24k**
  vision token（还需按 SGLang 的精确采样/merge 规则算最终 token 数）。
- vision tower 权重约 **1.109 GiB**（BF16，含 mergers）。

**现有 XPU I2VA 工具的 deepstack 注意点**：`fixtures/h3/tools/stream_vision_chunk.py`
把 deepstack 注入到 language layer `(8,16,24)`；但当前 HF transformers 和
SGLang 的 `Qwen3VLTextModel` 是在 `layer_idx in range(len(deepstack_visual_embeds))`
即 language layer **0/1/2** 注入（vision 的 8/16/24 是取特征的 vision 层）。
这两者不能同时正确；若 I2VA fixture 由该 XPU 工具产生，其 vision 条件可能
需要重生成/复核。**native 实现必须钉住这个语义，不能照抄该脚本。**
Ref2VA 的 CUDA builder 使用 diffusers 的 `Qwen3VLModel` forward（内部注入），
可作为另一个参考。

### 3.2 需要的 vision 算子

| 算子/层 | 现有可复用 | 需要实现/核对 |
|---|---|---|
| patchify + patch embed | `Gemm::run_plain`（把 Conv3d 展开成 1536→1152 矩阵）+ bias | patch 采样/reshape（temporal 2、16×16、merge 2）；patchify 与视频 processor 一致 |
| position embedding | 无 | 2304×1152 位置表 bilinear interpolation；按 `grid_thw` 生成 |
| vision RoPE | DiT 的 3-axis RoPE 不适用 | 2D axial，head_dim 72；cos/sin |
| LayerNorm | VAE decoder 有 `vae_layer_norm`（f32/f16，可参考），无 vision 版本 | 1152/4608、eps 1e-6、weight/bias；f32 统计 |
| vision attention | DiT full attention 的核心可参考 | head_dim 72、16 heads、每 temporal patch 平面一个 `h*w` 段、段内 full；跨 t 无 attention；scaling 1/sqrt(72)；无 causal |
| QKV/proj | BF16 GEMM + bias | fused qkv 1152→3456 + bias；proj 1152→1152 + bias |
| vision MLP | BF16 GEMM | fc1 1152→4304 + bias、GELU(tanh)、fc2 4304→1152 + bias |
| patch merger | BF16 GEMM | LayerNorm、2×2 merge 的 reshape、fc1 4608→4608、GELU、fc2 4608→5120；pooler/deepstack 两种 norm |
| deepstack extract/inject | 无 | vision block 8/16/24 特征、3 个 merger、注入 language 0/1/2；scatter-add |
| multimodal scatter | 无 | 把 pooler vision features 填入 text sequence；deepstack features 按视觉位置 |
| `cu_seqlens`/packing | 无 | 多图/视频打包、每个 temporal patch 平面一个 attention 段、reference 顺序 |
| 视觉 processor | 无 | Qwen3VLProcessor：图片 resize/规范、视频 2fps 采样/截断、temporal patch、`grid_thw`、`pixel_values` |

### 3.3 vision 侧并行

- **已决定 vision tDP**：每个 t 平面是原模型 attention 的完整段，跨 t 无
  attention，因此按 t 切**无损**；每卡完整 vision 权重、全部 heads，无 vision
  TP/A2A/all-reduce，仅一次 feature gather。W1 的 t=4 可 4 路；预算见预算报告
  §4.11。
- **历史 B（vision TP）**：vision blocks 分片、每层 2 次 vision all-reduce；
  用于对照，不再是当前方案。历史 A 按 sequence+head 切、Ulysses A2A；每个
  temporal patch 平面的 `h*w` 段在 sequence 切分后要保留。
- vision tower 权重 1.109 GiB BF16 / 0.832 GiB cinfba；tDP 每卡完整保留，
  显存主要矛盾在 60k patch 的 text full sequence/激活，而不在 vision 权重；
  W2 的 vision 激活按 t/P 分摊，最终 gather 后 output 仍回到 0.99 GB。
- SGLang 的 `vision_replicated=True` 是面向大显存 4 卡的实现（B-rep）；在
  4×8GB 上只作为备选，不是当前选择。
- text 侧 deepstack 注入和 text/vision 的 token 顺序需要和 layout 一致；
  vision 的输出 token 数会随 reference 视频时长/图数显著变化。

## 4. 视频 VAE encoder

### 4.1 结论/规模

- 官方 H3 的 video VAE 是 **3D causal CNN encoder + ViT decoder**；当前 C++
  只有 ViT decoder。
- encoder 权重约 **180M 参数（FP32 ≈ 0.67 GiB）**；decoder 约 2.4B（重）。
  新路线的权重不大，难的是 **FP32 Conv3d/GroupNorm 和 tiled/chunked 激活**。
- `AutoencoderKLMiniMaxH3` 明确把 `encoder`、`quant_conv` 等放进
  `_keep_in_fp32_modules`；fixture 里虽然 `torch_dtype=bfloat16`，encoder 实际
  按 FP32 跑。**“默认 BF16”不能直接套到 video VAE encoder。**
- 时间几何：17 pixel frames/chunk、token_drop 3 → `17n+5` frames 对应
  `5n+2` latent frames；`clip_length=17`。
- 空间：spatial downsample 2×2×2×2×1×1；encoder 默认 **tiling 开启**：
  tile 256×256、overlap 64；tiling/blending 是官方参考输出的一部分，不能省略。
- 后验：encoder→quant_conv 输出 48 通道 moments；参考编码用 **posterior
  sample（seed 42）**，然后 cast f16、按 latents_mean/std normalize。
- 参考图像是 1 frame 的 video encoder；参考视频最多 15s（约 362 frames）要
  走 temporal chunks + tiling。

### 4.2 需要的 VAE encoder 算子

| 层/算子 | 现有可复用 | 需要实现 |
|---|---|---|
| Causal Conv3d | 无（audio 有 Conv1d im2col） | 3D conv（kernel 3、stride、spatial reflect pad、temporal causal pad、bias）；可走 oneDNN conv3d 或 im2col+GEMM |
| GroupNorm | 无 | 32 groups、per-frame isolated、affine、eps 1e-6；FP32 |
| SiLU / residual | 现有 SiLU 是 BF16/DiT 版本 | FP32 3D conv 路径的 SiLU/residual |
| Downsample3d | 无 | spatial/temporal stride、spatial pad 1、temporal causal pad；ceil 输出尺寸 |
| tiling/blending | 当前 VAE decoder 有 tile 逻辑可参考 | encoder 的 256/64 tile、overlap 线性 blend、GPU/4-card tile 调度 |
| posterior/quant_conv | 无 | quant_conv 1×1×1；moments chunks；后验采样 seed 42；f16 cast + normalize |
| 参考图像/视频预处理 | 无 | ImageNet normalize、resize/24fps 对齐、reference frames 处理；与 Qwen vision 的采样不同（vision 2fps，VAE 用完整帧） |

### 4.3 并行

- encoder 权重小、没有 attention；官方 `_encode` 对每个 `clip_length=17`
  帧 chunk 调一次 `_encode_clip`，temporal chunk 之间没有依赖；`_encode_clip`
  在 tiling 开启时把空间切成 256×256 / overlap 64 的 tile，每个 tile 独立跑
  `quant_conv(encoder(tile))`，最后 `_stitch_tiles` 线性 blend。因此
  temporal chunk 和 spatial tile 都是独立任务，可按任意顺序分给 4 卡，
  不需要 all-reduce。
- 必须保留官方 `clip_length=17`、tile 256 / overlap 64、`_stitch_tiles`
  的 blend 和最后 `token_drop=3`；不能用不同 chunk/overlap 近似，否则
  reference latent 和 Python 结果对不上。"随便切"指调度这些 official units，
  不是改它们的几何。
- 15s reference 的激活较大；tiling 是官方默认，先按官方 tiling 实现，再决定
  是否需要更多并行。

## 5. 音频 VAE encoder

### 5.1 结论/规模

- audio VAE 是 **FP32**，`encoder` 约 73.7M + `pre_block` 约 12.7M 参数
  （≈0.32 GiB）；输出 posterior 只取 `mean`（`logs_proj` 不需要）。
- DAC-lineage Conv1d encoder + Snake1d + dilated residual + strided
  channel-doubling + `pre_block` causal attention/GeGLU；hop=800，32kHz，
  stereo 按两个 batch 处理；输入 pad 到 800 的倍数。
- 现有 C++ audio decoder 有 Conv1d im2col + oneDNN GEMM、SnakeBeta、
  anti-aliased 上采样；encoder 可以复用 Conv1d/部分激活基础，但不能直接复用
  整个 decoder。
- **audio reference 不进 Qwen3-VL**：H3 的架构中 audio 输入只经过 H3-AudioVAE；
  prompt 文本里的 `<Audio 1>` 标签仍由 tokenizer/text encoder 处理。视频自带的
  音轨按 reference audio 单独抽取/编码；它们影响的是 packed layout 和 runtime
  的 audio rows，不是 Qwen3-VL 的 vision tokens。

### 5.2 需要的 audio encoder 算子

| 层/算子 | 现有可复用 | 需要实现 |
|---|---|---|
| Conv1d 初始/残差/stride | `aud_im2col`/`aud_store` + GEMM | 支持 encoder dilation、stride、padding；weight_norm 折叠/加载 |
| Snake1d | `aud_snake` 是 SnakeBeta；把 beta 置 1 可等价 | encoder Snake1d 的权重加载（alpha）与调用约定 |
| LayerNorm | VAE 有 LayerNorm 可参考；audio pre_block 的 f32 形状/实现另需调用 | pre_block LayerNorm (2048/32) |
| causal attention pre_block | 无 | QKV 2048→6144、8 heads、causal、head mean-pool、adaptive avg pool 到 32、proj；FP32 |
| GeGLU MLP | 无 | LayerNorm、GELU tanh、w0/w1/w2 |
| mean_proj | 无 | Conv1d 32→32 k1；latent normalize；stereo batch |
| media/audio 输入 | 无 | 解码、重采样到 32kHz、stereo 拆 batch、pad |

### 5.3 并行

- 音频 encoder 很小，建议单卡（或 CPU）跑；不值得为它做多卡并行。
- 15s 音频 = 480k samples；FP32 1D conv 可能仍较大，需测量。

## 6. 模型并行与内存：P0 的硬约束

### 6.1 BF16 / cinfba 权重

> 追加决策：权重可用 cinfba；本表同时列 BF16 和 cinfba 12-bit（1.5 B/value）。
> A/B 预算详见 [RESEARCH_native_encoder_budgets.md](RESEARCH_native_encoder_budgets.md)。

| 对象 | BF16 | cinfba 12-bit |
|---|---:|---:|
| Qwen3-VL embedding | 1.449 GiB | 1.087 GiB |
| Qwen3-VL 50 language layers | 45.41 GiB | 34.06 GiB |
| Qwen3-VL vision tower | 1.109 GiB | 0.832 GiB |
| **Qwen3-VL 合计** | **47.97 GiB** | **35.98 GiB** |
| 4×A750 可用总显存（torch.xpu） | — | 4 × 7.54 = **30.16 GiB** |
| 当前 Ref2VA / T2VA device allocations | — | 28.15 / 29.25 GiB total（4 卡，3.75s/5s） |
| 当前 15s T2VA target device allocations | — | 26.69 GiB total（cache 0） |
| 当前 DiT weight package | — | 26.92 GiB（cinfba） |
| 主机 RAM | — | 62 GiB |

所以：

- **当前 A+tDP**：text 权重/embedding replicated，加完整 vision 0.83 ≈ **35.98 GiB/卡**
  > 7.54 GiB；4 卡和 8 卡都必须 **host/disk 逐层 streaming**。历史 text B+tDP 的
  10.43 GiB/卡（P=4）仅作对比；A+tDP 的 P=8 也不能把权重常驻。
- 当前 4 卡 DiT 在 3.75–5s 已使用 ~28–29 GiB；15s T2VA target 用 26.69 GiB
  （cache 0）。encoder 和 DiT **不能同时**在卡上。必须做 **phase**：
  media → text/vision encoder → VAE encoders → DiT → VAE decode。
- 主机 62 GiB 也放不下 text 的 35.98 GiB + DiT 的 26.92 GiB 的常驻 package
  （62.90 GiB）；host 侧也要 phase，或从 checkpoint/disk 逐层读。
- Qwen3-VL 每层 cinfba ~0.681 GiB；vision 0.832 GiB；embedding 1.087 GiB。
  **当前 A+tDP**：text A 权重/embedding replicated，text QKV/O 走 host-staged
  A2A、无 text all-reduce；vision 每卡完整 tower（0.832 GiB）、按 t 平面切、full
  16 heads。vision 无 TP/A2A/all-reduce，只有最终 feature gather。历史 text B 的
  Q/O/MLP shard + all-reduce 仅作对照。

### 6.2 当前选择：A+tDP（text A Ulysses + vision temporal DP）

> 2026-12-25 最终：**所有 workload 使用 A+tDP = text A（Ulysses）+ vision
> temporal DP**；P=2–8。text A 的权重/embedding replicated，text token 序列先按
> P 切分，QKV/O 通过 host-staged A2A 转换到“full sequence + local heads”；**没有
> text all-reduce**。vision 不 TP：每卡完整 vision tower，按 temporal patch 平面
> （`grid_thw` 的 t 维）切分，无每层 vision all-reduce/A2A/K/V exchange，最后把
> pooler + 3 个 deepstack gather 给 text。DiT 仍是 Ulysses/A2A。
> 预算见 [RESEARCH_native_encoder_budgets.md](RESEARCH_native_encoder_budgets.md) §4.15。

**Text A（Ulysses，当前）**

- **权重/显存**：text 50 层 + embedding 均 replicated（35.98 GiB/card，含 vision
  0.832）；4 卡必须 streaming（见 §6.1）。
- **并行**：token 序列按 P 切分；QKV 投影后做 host-staged A2A，attention 看到
  full sequence + 本卡 head 子集；O 投影前再做一次 A2A 回 sequence split。
  **没有 text all-reduce**；embedding 和 text 权重不分片。
- **文本 A2A 量级**：约每层 QKV/O 压缩后的 peer-send；W1/W2 实测宏基准为
  225/1,182 ms（P=4，50 层），详见预算报告 §4.14/§4.15。
- **GQA**：Q/KV head 分配和 A2A 前后 QKV/O 布局需要按 Ulysses 重新确认；历史
  text B 的 Q-head 平衡/KV group 复制规则保留在 §6.5 作对照，不能直接当成当前
  A2A 布局。
- **DiT** 仍 Ulysses/A2A；A+tDP 的 text A A2A 与 DiT A2A 是两套独立 phase。

**历史参考：text B（TP，不再当前）**

- **P=2–8**；text 的 packed sequence（text+vision tokens）**完整地存在于每张卡**，
  residual hidden 也是每卡一份（TP 下 all-reduce 后各卡相同）。不再按 64-row
  切 token；不再有 text A2A/O A2A。
- **Q heads / K/V groups**：Q heads 仍按 `ceil(64/P)` 平衡；每个 Q head 的
  `g=q/8`，每卡需要其 Q 区间覆盖到的 KV groups（边界 group 复制，规则见 §6.5）。
  **K/V 投影权重按本卡 local groups 分片**（边界 group 在多卡各有一份）。
- **Q/O/MLP 分片**：
  - Q 投影按 Q heads 列切（Qc 个 128 维 head）；
  - O 投影按 Q heads 行切（本卡 Qc*128 → 5120 的部分和）；
  - MLP gate/up 按中间维列切，down 按中间维行切；
  - attention 之后 O 投影输出 local hidden 部分和，随后 **all-reduce**；
    MLP down 之后再来一次 **all-reduce**；即每层 2 次 text all-reduce。
- **Attention**：直接使用 GQA attention operator；本卡 Q/KV groups、full sequence；
  K/V 权重本地、K/V 不需要 A2A；输出 O 是本卡 Q heads 的 local planes。
- **Embedding**：v4 package 内的 cinfba token embedding（1.109 GiB，H=56）；
  `build_text_embeds` 在 host 上按 token id decode 行，不再读 checkpoint 的
  1.449 GiB BF16 表。没有 vocab-shard lookup/all-reduce。
- **Q/K norm + mRoPE**：每卡对 full sequence 做；输出 BF16；无 A2A。
- **S_pad**：text 不再需要按 P*64 做 token 切分；但当前 GQA wrapper 的
  `gqa_validate_group` 仍要求 `S_pad % (P*64)==0`。v1 先沿用这个 padding
  （full sequence，不切分），后续可把 wrapper 校验放宽到 64 的倍数。T2VA 26
  tokens 在 P=8 时会 pad 到 512，但 TP 后每卡权重 fetch/计算仍远小于权重流；
  可在集成后实测再决定是否放宽。
- **Weight/phase**：text 每卡权重是 Q/O/MLP 的 1/P + K/V local groups，再加
  replicated embedding；host text package 仍 35.98 GiB，仍必须 phase streaming。
  当前 4 卡只硬件验证 P=2/4；P=5/6/7/8 路径要支持。
- **Output**：text 输出 `[n_text,5120]` f32 在每卡相同；不需要所有卡再 gather；
  直接给 DiT 的 text stream。

**Vision tower temporal DP（tDP）**

- **P=2–8**；每卡持有**完整 vision tower**（0.832 GiB cinfba）、全部 16 heads；不做
  vision QKV/MLP/head 分片，因此**没有 vision all-reduce、没有 vision A2A、也没有
  每层 K/V exchange**。任务单元是一个 reference 的一个 temporal patch 平面
  （`grid_thw` 的 t 维；`temporal_patch_size=2` 的 2 帧经 patchify 后）；
  attention 仍是每个 `h*w` 段的段内 full、非 causal（不是整 reference 一段）。
- **切分**：W1 的 `t=4`、P=4 分 1/1/1/1 各一张卡；15s@2fps 的 `t=15`、P=4 分 4/4/4/3；
  W2 的 15s 视频 + 9 图共 24 个 t 平面，P=4 每卡 6 个任务。按 t 平面调度，不按
  reference 数量。
- **Patch/position/mergers**：patch embed、position embedding、pooler merger、
  3 个 deepstack merger 都是完整权重；tDP 每卡持完整 vision tower，因此无需
  patch/merger 的 TP 分片。保持全局 h,w、t 顺序和 text 的原始 `grid_thw`/M-RoPE。
- **输出 gather**：每卡完成自己的 t 平面后，把 pooler + 3 个 deepstack
  （SGLang 形态 `[N,4*5120]`）按 t 顺序拼接，再一次 all-gather 到所有卡；因为
  text A 在 A2A 后也需要 full sequence 上的所有 vision tokens。**这是 tDP 唯一的
  vision collective**。
- **Weight/phase**：当前 A+tDP 的 text 权重/embedding replicated，加完整 vision
  0.832 ≈ **35.98 GiB/card**；host text package 仍 35.98 GiB，必须 phase streaming。
  当前只有 4 卡，P=2/4 可实测；P=5/6/7/8 路径要支持但未硬件验证。
- **Memory**：W1 每卡 4,032 patch（hidden ~9 MB），W2 P=4 每卡 24,192 patch
  （hidden ~56 MB）；最终 gather 后每卡仍有完整 output（W2 ~0.99 GB）。历史
  vision B 每卡 full 96,768 patch（hidden ~223 MB），仅作对照。
- **P=8**：单个 `t=4` reference 只有 4 个 vision 任务活跃，但 vision 总 FLOPs
  只有 21.35T，text A 仍用 8 卡；不必为此退回 K/V exchange。
- **历史 vision B**：head/MLP 分片、每层 2 次 vision all-reduce、每卡 full
  sequence；不再作为 v1 方案，保留作对照。预算见 §4.9。

**GQA operator（已写）**：[GQA_ATTN.md](GQA_ATTN.md) 中已实现
`GqaCardMap`/`GqaGroupDesc`/`GqaAttn`；本算子按 full sequence 设计。text A 的
A2A 之后同样是 full sequence + local heads，所以 attention 层可复用它，但
**QKV/O 的 Ulysses A2A 布局、head/KV 映射和 padding 需要按 A+tDP 重新接入**；
历史 text B 的 Q-head 平衡/KV local groups/all-reduce 外层不再是当前做法。
当前验证：P=2–8 map、descriptor fail-fast、partial/full groups、26-token padding、
causal、4×A750 bit-identical 通过；`--large` 的 4113-token Ref2VA 与 24k sampled
rows 也通过。**尚未接入 QKV/qk-norm/mRoPE/out_proj/CardRun，且 `GqaAttn::run`
是同步/per-group H2D，不能算生产实现**。

**A（全部 Ulysses）与 hybrid（text B + vision A）**：均为历史路线；A/hybrid 的预算见
[RESEARCH_native_encoder_budgets.md](RESEARCH_native_encoder_budgets.md) §4，
hybrid 见 §4.8。**v1 现在是 A+tDP（text A+vision tDP）**；text 走 A2A、无
all-reduce；vision 只在最终 gather；DiT 仍是 Ulysses/A2A。

### 6.3 vision 的并行选择

- **tDP（已选）**：每卡完整 vision tower（0.832 GiB、full 16 heads），按 temporal
  patch 平面把任务分到各卡；无 vision TP/A2A/all-reduce、无每层 K/V exchange；
  最终 gather pooler + 3 deepstack 给 text A。W1 的 `t=4` 四路、W2 的 24 个 t
  平面都可均衡。预算见 [RESEARCH_native_encoder_budgets.md](RESEARCH_native_encoder_budgets.md) §4.11。
- **B（历史）**：vision block QKV/attention/proj/MLP 分片；patch/position/
  embedding 和 4 个 merger replicated；full sequence；每层 2 次 all-reduce；
  无 A2A/gather。预算见预算报告 §4.9；仅作对照。
- **A（历史）**：sequence/head split；96,768/P patch/卡；QKV/O A2A + 输出 gather；
  权重 replicated。
- **replicated vision（B-rep，SGLang 默认，未选）**：每卡完整 96,768 patch/full
  16 heads；无 vision allreduce/gather，但 vision 计算变成 P×；270 TFLOPS 下
  W1 3.06 s / W2 13.31 s，仍慢于 tDP 2.84/12.00；150 TFLOPS 下更差。
- tDP 的选择来自：vision attention 本来就是每 t 平面一个 `h*w` 段、跨 t 无
  attention，所以 t 方向切**精确**且无需 K/V exchange；W1 的单 reference 也
  不再限制并行度。vision B/A 保留为历史/对照。

### 6.4 4–15s / multi-reference 的规模风险（独立于 encoder P0）

用当前 H3 几何：

| 项 | 4s | 15s |
|---|---:|---:|
| target frames（17n+5） | 107 | 362 |
| target latent frames | 32 | 107 |
| target video rows | 32,256 | 107,856 |
| target audio rows（约） | 356 | 1,206 |
| target 总 S（不含 reference） | ~33k | ~109k |
| 15s reference 的 vision token | — | 15,120（约） |
| 15s reference 的 VAE video rows | — | 107,856 |
| target+ref 的 S（Ref2VA 最大档） | — | **~232k** |

当前实测：Ref2VA 3.75s target+ref 的 S=58,845，20-step 总 823.7s（38.6s/step）；
T2VA 5s S=37,760，4 卡 device allocations 29.25 GiB total；Ref2VA 3.75s
device allocations 28.15 GiB total。4 卡总可用 30.16 GiB，折算 per card 只有
7.04–7.31 GiB，离 7.54 GiB 仅剩 **0.2–0.5 GiB/card**。  
**更新**：15s T2VA target 单独已实测跑通（S=109,599，device 26.69 GiB，
cache 0，step 90.5s）；15s target+ref 的序列约 3.9×，full attention 计算约
15×，4 卡预计放不下。完整表格/估算见
[RESEARCH_native_encoder_budgets.md](RESEARCH_native_encoder_budgets.md) §5。
4×8GB 上能否放下/跑完是**独立于 encoder 的 P0/P1 规模问题**，不能假设
“把 encoder 做完就能支持 15s”。官方 sparse attention 尚未发布；当前
runtime 是 full attention。

可选方向（需要单独决策）：

- 增加卡（如 P=8）做更大 sequence/head parallel；
- 实现/接入 sparse attention（模型训练支持，但开源 release 未提供）；
- 降低 target 分辨率/时长上限（与“4–15s”冲突，不能默认做）；
- 更激进地 host/disk offload/分块（代价是速度和复杂度）。

**P0 的 encoder 算子和模型并行不应被 15s 端阻塞**，但必须单独记录这个
瓶颈，避免完成后误以为是 encoder 问题。

### 6.5 P=2–8 的 head/token 映射（A+tDP）

> Attention 算子接口/精度/测试见 [SPEC_gqa_attention.md](SPEC_gqa_attention.md)；
> operator 验证见 [GQA_ATTN.md](GQA_ATTN.md)。text GQA 算子不受 vision tDP 影响。

用户最终决定 **A+tDP（text A Ulysses + vision temporal DP）**，支持 P=2–8。
**当前 text A 是 sequence/head 切分 + QKV/O A2A；vision 不切 heads、按 t 平面
调度。** 当前 text head 分配可先沿用 Q-head 平衡候选（下表），但 QKV/O A2A 后
K/V group 的复制/路由需要按 Ulysses 重新确认；历史 text B 的 full-sequence/
no-A2A/KV-local 语义已不是当前方案。

- **text A（Ulysses；64 Q heads / 8 KV groups）**：token 序列先按 P 切分，QKV 投影后
  通过 host-staged A2A 转为 full sequence + local heads；O 投影前再 A2A 回
  sequence split。**没有 text all-reduce**；text 权重/embedding replicated。
  下表 Q-head/KV-group 分配是 head 候选；K/V 投影是否仍按 local group 分片、
  A2A 如何路由 Q/K/V group，需要按 Ulysses 布局最终确认。
- **vision tDP**：每卡完整 vision tower、全部 16 heads；任务单元是一个 reference
  的一个 temporal patch 平面（`h*w` patch）。**没有 vision head 分片、没有
  vision all-reduce/A2A、没有每层 K/V exchange**；只把 pooler + 3 个 deepstack
  最终 gather 给 text A。W1 的 `t=4` 可分 4 路；15s 的 `t=15`、P=4 分 4/4/4/3；
  W2 的 15s 视频 + 9 图共 24 个 t 平面，按 FLOPs 均衡。
- **current DiT（56 heads，无 GQA）**：沿用现有 round-robin/ceil 行为，
  P=2–8；不需要改 head 规则。

| P | text Q heads/card（候选） | text KV groups/card（历史 text B 规则，待确认） | vision tDP 任务/card（W2 24 个 t 平面） |
|---:|---|---|---|
| 2 | 32, 32 | 4, 4 | 12, 12 |
| 3 | 22, 21, 21 | 3, 4, 3 | 8, 8, 8 |
| 4 | 16, 16, 16, 16 | 2, 2, 2, 2 | 6, 6, 6, 6 |
| 5 | 13, 13, 13, 13, 12 | 2, 3, 2, 3, 2 | 5, 5, 5, 5, 4 |
| 6 | 11, 11, 11, 11, 10, 10 | 2, 2, 3, 2, 2, 2 | 4, 4, 4, 4, 4, 4 |
| 7 | 10, 9, 9, 9, 9, 9, 9 | 2, 2, 2, 2, 2, 2, 2 | 4, 4, 4, 3, 3, 3, 3 |
| 8 | 8, 8, 8, 8, 8, 8, 8, 8 | 1, 1, 1, 1, 1, 1, 1, 1 | 3, 3, 3, 3, 3, 3, 3, 3 |

- **历史 text B 的 KV 规则**：Q head 平衡分配时 P=3/5/6/7 会有 KV group 复制
  （总 group 实例：10/12/13/14 vs 8），text B 下代价是 K/V 投影权重多一份；
  **text A 的 A2A 后 K/V 路由需要重新确认，不能直接套用该复制规则。**
- **vision 任务**：W1 `t=4` 时 P=2/4/8 的任务分配为 2/2、1 each、4 个活跃
  （P=8 其余 4 卡 text 仍在工作）；W2 24 个 t 平面按上表。任务数少于 P 时是
  正常的，不要退回 head TP 或 K/V exchange。
- **token 切分（当前 text A）**：text 序列按 P 切分后走 QKV/O A2A；vision tDP
  每卡只做分到的 t 平面，最终 gather 成完整 features。text A 的 `S_pad`/A2A
  padding 需要按 Ulysses 布局确认；历史 text B 的 full-sequence `S_pad % (P×64)`
  仅作对照。vision attention 按每个 temporal patch 平面的 `h*w` 段。padding/
  无效行必须 mask，输出只取有效行。**vision 没有 full-sequence/head-shard 路径。**
- **权重（当前 A+tDP）**：text A 权重/embedding replicated + vision tDP 完整
  0.832 GiB；P=4/P=8 都是 **35.98 GiB/card**，必须 phase streaming。历史
  text B+tDP 的 10.43 GiB/card（P=4）、6.18 GiB/card（P=8）仅作对比。
- **P=5/6/7/8** 的 text A sequence/head/A2A 路径要支持但当前只有 4 卡，不能声称
  已硬件验证；vision tDP 的 t 平面调度不依赖 head ceil 路径。vision head_dim 72
  的段内 full attention 另有算子（[GQA_ATTN.md](GQA_ATTN.md) 只覆盖 text GQA）。

## 7. 非算子但必须实现的单可执行部分

这些不是 GPU 算子，但“原生 C++ + rt 单可执行 + 无 fixture”都需要：

1. **Tokenizer / processor / presentation**
   - Qwen2 BPE tokenizer（151936 vocab、H3 special tokens）；
   - Qwen3VLProcessor：图片 resize/normalize/patchify、视频 2fps 采样/
     temporal patch、`grid_thw`、`pixel_values`；
   - H3 presentation：`<Picture i>: `、`<Video i>: `、`<Audio i>: `、
     视频 timestamps、prompt blocks；`mm_token_type_ids`；token tags；
   - multi-reference 的顺序/长度限制（官方：images ≤9、videos ≤3、audio ≤3、
     总文件 ≤12；视频每段 2–15s、总 ≤15s；audio 同理）。
2. **Media front-end**
   - 图片/视频解码、帧率/resize、24fps 对齐、temporal sampling；
   - 音频抽取/重采样到 32kHz stereo、pad 到 800；
   - **FFmpeg 不链接**：媒体解码/重采样由外部脚本调用 `ffmpeg` 预处理；
     native `rt` 接收预处理后的 frames/audio（或文件路径）。
3. **H3 layout / target geometry / schedule / RNG**
   - target 4–15s、17n+5、24fps、32 对齐；target latent 几何；
   - `[text | references (含 reference audio/video) | target audio | target video]`
     的多参考 packed sequence；position_ids、token_tags、reference 顺序；
   - video/audio flow shift 12/3、sigmas/timesteps；target noise 顺序；
   - posterior sampling seed、condition noise aug（0.999/1.0）、reference
     audio 1.0、update mask；
   - VAE decode 的 `skip_first`/`gen_latents` 不能再用
     `n_cond / rows_per_frame` 推断，必须用显式 target start/geometry。
4. **多参考 runtime 布局**
   - 当前 `RealCase` 只支持连续 visual cond + target audio + target video；
     `video_runs` 两段、`t_cond` 一个、`rows_per_frame=1008` 写死；
   - reference audio 行、reference 自带 audio、interleaved video/audio、
     不同 reference 分辨率、多 target 4–15s 都需要改；
   - 该部分应在 encoder 之后/与 layout 一起设计，不应被 P0 算子清单遗漏。
   - **已确认：该 runtime 布局改造放 P1；P0 只做 encoder 算子/并行。**

## 8. 建议的 P0 顺序（算子 + 模型并行）

> 目标：同一 `rt` 可执行文件里，用 4 张 A750（当前）在 BF16 下计算 Qwen3-VL
> text/vision 与 VAE encoder 的条件；先不要求完整 raw media → 最终视频，但要用
> 固定测试 tensor 与 Python/SGLang 参考逐层对拍。前端 media/tokenizer/layout 可作为
> 紧随其后的 P1，或在 P0 后期并行推进。**v1：所有 workload 使用 A+tDP（text A
> Ulysses + vision temporal DP）；P=2–8；text QKV/O host A2A、无 text all-reduce；
> vision tDP 无 TP/A2A/all-reduce、只有最终 feature gather；DiT 仍 Ulysses/A2A；
> 15s target + 15s reference 不支持。**

1. **P0-0：模型/内存管理原型**
   - cinfba text 权重 host/disk 逐层 loader（50 层 + vision + embedding）；
   - **A+tDP（text A Ulysses + vision tDP，已定）；P=2–8**；text 权重/embedding
     replicated；text token 序列切分 + QKV/O host A2A；vision 不切 heads、按 t 平面
     调度；vision 每卡只做分到的 t 平面；参考 §6.5；
   - text A 无 text all-reduce；vision 每卡完整 tower（0.832 GiB）、full 16 heads，
     无 vision QKV/MLP 分片；**vision 无 all-reduce/A2A/K-V exchange，只有最终
     feature gather**；
   - 每层 fetch、phase 切换、权重释放；估算 35.98 GiB host text package、26.92 GiB
     DiT package 的 phase 内存；
   - 当前 4 卡实测 P=2/4；P=5/6/7/8 代码路径要支持但未验证。
2. **P0-1：text encoder**
   - embedding / RMSNorm / QKV/O / qk-norm / mrope / causal GQA / SwiGLU /
     deepstack / multimodal scatter / f32 output；
   - **A（Ulysses）**：text 权重/embedding replicated；token 序列切分；QKV/O
     host-staged A2A；attention 看到 full sequence + local heads；**无 text all-reduce**；
   - 直接使用 GQA attention operator（[GQA_ATTN.md](GQA_ATTN.md)）；先完成
     QKV/qk-norm/mRoPE/out_proj/CardRun 与 A2A 布局集成和 P=2/4 验证；GQA wrapper
     目前要求 S_pad/P padding、同步/per-group，集成时处理；历史 text B 的
     Q/O/MLP shard+all-reduce 不再当前；
   - 验收：T2VA 26-token、Ref2VA 4113-token（BF16 参考）逐层/最终对拍；
     可先用 2 层、再用 50 层。
3. **P0-2：vision tower**
   - patch embed/position interpolation/LayerNorm/GELU/vision RoPE/段内 full
     attention（head_dim 72）/MLP/patch merger/deepstack；
   - **tDP（已选）**：每卡完整 vision tower、full 16 heads；每 temporal patch 平面
     `cu_seqlens`（`h*w` 段）；不切 QKV/attention/proj/MLP，无 vision all-reduce；
     patch/position/embedding + pooler/3 deepstack mergers 完整保留；deepstack 语义
     核对（language 0/1/2，不是 8/16/24）；
   - 最终把 pooler + 3 deepstack 按 t 顺序 gather 给 text A；**没有 vision A2A、
     没有每层 vision all-reduce、没有 K/V exchange**；
   - **调度**：W1 `t=4` 四路；W2 15s 视频 + 9 图 24 个 t 平面，按 FLOPs 均衡；
     P=8 单 `t=4` reference 只有 4 个 vision 任务活跃（text 仍 8 卡）；
   - 验收：I2VA 单图 1008 image token、Ref2VA 90-frame video 16128 patch；
     全量 vs t-split 的 pooler/deepstack 对拍；15s 60k video + 9 图压力测试；
     保持全局 h,w、t 顺序和 text 原始 grid/M-RoPE。
4. **P0-3：VAE encoder**
   - video encoder **全 FP32**；causal conv3d 直接用 **oneDNN 3D convolution**
     算（不做 TF32/FP16）；GroupNorm/downsample/posterior；官方 tiling 仅作显存
     fallback；
   - audio encoder 全 FP32：Conv1d/Snake1d/pre_block attention/mean；
   - **已确认：video VAE decoder 保持现状（当前 runtime f16）；audio decoder f32；
     本次不改。**
   - 验收：image/video reference latent、audio reference mean 与 diffusers
     FP32 参考对齐；tiling 一致。
5. **P0-4：集成/规模**
   - 把 text A/vision tDP/VAE encoder 接进 `rt` 的 phase 流程；
   - 暂时用预处理的 token/patch/audio 测试输入（不要求 raw media）；
   - 验证 P 卡 vs 1 卡数值一致（并行正确性）、text A A2A + vision feature gather、
     tDP 调度/顺序、显存/时间；
   - 用 4–15s target、15s reference 做容量测试；记录是否 OOM/耗时。
     **15s target + 15s reference v1 不支持；未来见 TODO §12。**
6. **P1（前端/集成，紧随 P0）**
   - tokenizer/processor/presentation/media；
   - multi-reference/audio 的 layout、timestep、update mask、VAE decode
     几何；raw request → phase → DiT → decode。
   - 15s target + 15s reference 的加卡/latent cinfba 方案见 TODO §12。

### 8.1 P0 验收要点

- text/vision/VAE encoder 的数值与 BF16/FP32 参考在容差内；不接受“形状
  对了但语义不对”。
- **deepstack 注入层**、GQA head 分组、causal mask、vision `cu_seqlens`、
  position/RoPE 是重点对照项。
- P 卡并行结果与单卡/CPU 参考一致；text A A2A、vision feature gather、tDP 的
  t 平面顺序和 output 恢复验证。
- **tDP 语义**：全量 `[t,h,w]` 与按 t 平面切再拼接的 pooler/deepstack 对拍；
  允许浮点结合差异，不允许 t 平面之间的结果互相污染。
- **vision attention 微基准（2026-12-25）**：S=4032、16 heads、D72→128 pad 下
  16 heads ~2.3 ms/层、96 head-segments ~12.58 ms/层；effective 32–36 TF/s/card，
  见预算报告 §4.12 / `RESEARCH_vision_temporal_dp.md` §5.4。
- **collectives 微基准（2026-12-25）**：vision gather W1/W2 22.7/131.6 ms；text A
  A2A 225/1,182 ms；历史 text B allreduce W2 8.46 s。**当前 A+tDP W1≈5.45 s、
  W2≈12.32 s**（vision gather 代替 vision A2A）；最终决定所有 workload A+tDP。
- 4×A750 上能跑 90-frame reference text/vision/VAE；
- 15s target 的容量报告（v1 不支持 15s target+15s reference；未来见 TODO §12）。
- 不依赖 Python/CUDA；同一可执行文件内完成 phase。

## 9. 决策状态（2026-12-25）

1. **streaming / 权重格式**：**已确认接受 streaming；text/vision 权重可用
   cinfba**。P0 按“cinfba 权重 + BF16 compute + host/disk 逐层 streaming”设计；
   4 张 A750 无法常驻 35.98 GiB；**当前 A+tDP 每卡 text A 权重/embedding replicated
   + 完整 vision ≈35.98 GiB**，仍需 streaming（历史 text B+tDP 约10.43 GiB/卡
   仅作对比）。DiT 保持当前 cinfba package（26.92 GiB）；本次 P0 不改 DiT 权重格式。
2. **A+tDP（text A + vision tDP）**：**最终决定所有 workload 使用 A+tDP；支持
   P=2–8**。text A（Ulysses）：text 权重/embedding replicated、token 序列切分、
   QKV/O host-staged A2A、**无 text all-reduce**；vision 每卡完整 tower、full 16
   heads，按 temporal patch 平面调度；no vision TP/A2A/all-reduce、no 每层
   K/V exchange；最终 gather pooler + 3 deepstack；当前 4 卡只实测 P=2/4，P=5–8
   路径要支持但未硬件验证。vision B/text B 保留为历史/对照。**A+tDP W1≈5.45 s、
   W2≈12.32 s**（实测 A2A/gather + 270 TFLOPS/9 GB/s 权重）；W1 比历史 tDP 慢约
   1.6 s，但 W2 快约4.2 s，统一 text 模式。**
3. **VAE 精度**：**v1 VAE encoder 全 FP32**；video encoder 用 oneDNN 3D
   convolution 直接算；audio VAE encoder/decoder FP32。**video decoder 已确认
   保持现状 f16，不在本次变更范围内。** A750 没有 TF32 XMX，但 v1 不使用 TF32，因此不需要
   fallback。Qwen3-VL 仍是 BF16 compute + cinfba weight；DiT 不变。
4. **4–15s target 容量**：15s T2VA target 单独已实测可跑（26.69 GiB，
   90.5 s/step）。**v1 不支持 15s target + 15s reference**；未来 TODO：加卡、
   latent 常驻 cinfba（[TODO_20](TODO_20_self_contained_inputs.md) §12）。
5. **multi-reference/audio runtime 布局**：**已确认放 P1**；P0 只做 encoder
   算子/并行。P1 再改 `RealCase`/layout/VAE decode。
6. **FFmpeg/媒体**：**不链接 FFmpeg**；脚本调用 `ffmpeg` 预处理，native `rt`
   接收预处理后的 frames/audio。BPE tokenizer 仍按 native 实现。
7. **对拍参考**：当前 Ref2VA prompt fixture 是 NF4，T2VA/I2VA 是 BF16；
   native BF16 需要新的 BF16 reference（可用 SGLang/4070Ti 生成）。
   I2VA XPU fixture 的 deepstack 注入层需先核实/必要时重生成。**仍未解决**。
8. **deepstack 注入**：HF/SGLang 是 language 0/1/2；现有 XPU I2VA 工具是
   8/16/24。native 按 0/1/2 实现；旧 fixture 若不正确需重生成。**待复核**。
9. **v1 的 GQA 头分配**：text A 的 Q-head 平衡可先按 ceil 候选；K/V group 的
   A2A 路由/复制需按 Ulysses 重新确认。历史 text B 的“K/V local groups + 无
   K/V A2A”规则不再当前；P=3/5/6/7 的 group 复制代价需在新布局下重算。
10. **GQA operator 验证**：`./build/gqa_attn_test` 与
    `cheapattention-intel-xe_hpg/release/tools/verify_gqa.py --large` 通过：
    P=2–8 map、descriptor fail-fast、partial/full groups、26-token padding、
    causal、4×A750 bit-identical、4113-token Ref2VA、24k sampled rows。未接入 QKV/qk-norm/mRoPE/out_proj/CardRun；
    `GqaAttn` 同步/per-group，`S_pad%P*64` 是历史遗留。**可用作 text A A2A 后
    的 attention core，但不是端到端可用；A2A 前后 QKV/O 布局仍需集成。**
11. **Vision tDP（当前 A+tDP 的 vision 部分）**：每卡完整 vision tower、full 16
    heads；按 temporal patch 平面调度；**无 vision TP/A2A/all-reduce、无每层
    K/V exchange**；最终 gather pooler + 3 deepstack 给 text A。当前 A+tDP 权重
    约35.98 GiB/card（text A replicated + vision）；历史 text B+tDP 的 10.43 GiB
    （P=4）/6.18 GiB（P=8）仅作对比。当前 4 卡可测 P=2/4，P=8 无硬件验证。

## 10. 关键文件/参考

- 当前 runtime：
  - `src/real.cpp`（`RealCase`，`rows_per_frame=1008`、单 condition block）
  - `src/real.h`（`RealDims`：d=5376、H=56、dh=128、text_dim=5120）
  - `src/real_card.cpp`（`video_runs` 两段、A2A/attention）
  - `src/real_main.cpp`（VAE decode geometry）
  - `src/gemm.cpp/.h`（`run_plain` BF16/f32/f16 + bias）
  - `src/h3_lora.cpp` / `src/real_pkg.cpp`（LoRA/package；无需为 encoder 改）
  - `kernels/pack.cl`、`kernels/vae.cl`、`kernels/audio.cl`
- Qwen3-VL 参考实现：
  - `/mnt/dache/models/MiniMax-H3/text_encoder/config.json`
  - `/mnt/dache/models/MiniMax-H3/README.md`（官方模型结构、Ref2VA limits、
    BF16、Qwen3-VL hidden_states[50]）
  - `../sglang/python/sglang/multimodal_gen/runtime/models/encoders/minimax_h3_qwen3vl.py`
  - `../sglang/python/sglang/multimodal_gen/configs/models/encoders/minimax_h3_qwen3vl.py`
  - `../sglang/python/sglang/multimodal_gen/runtime/models/encoders/qwen3vl.py`
    （vision tower / text model / deepstack / RoPE 的参考实现）
  - `.venv-cuda/lib/python3.12/site-packages/transformers/models/qwen3_vl/modeling_qwen3_vl.py`
- VAE 参考：
  - `../.venv-cuda/lib/python3.12/site-packages/diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py`
    （causal 3D CNN encoder + ViT decoder；FP32 encoder；tiling）
  - `../.venv-cuda/lib/python3.12/site-packages/diffusers/models/autoencoders/autoencoder_kl_minimax_h3_audio.py`
    （DAC encoder + pre_block + BigVGAN decoder；FP32）
  - `../.venv-cuda/lib/python3.12/site-packages/diffusers/modular_pipelines/minimax_h3/encoders.py`
    （`get_qwen3vl_prompt_embeds`、`encode_vae_condition`）
- 现有 fixture/编码器工具：
  - `../fixtures/h3/tools/stream_text_encoder.py`、`stream_resume.py`
  - `../fixtures/h3/tools/stream_vision_chunk.py`（deepstack 注入位置需核对）
  - `../fixtures/h3/build_ref2va_prompt.py`、`build_ref2va_case.py`
  - `../out/case-Ref2VA-lineart/README.md`
- 现有并行/内存证据：
  - `TODO_15_P_scaling.md`（weights replicated + Ulysses head split）
  - `.tmp/ref2va_cardstats_recovered.log` / `../.tmp/t2va_cardstats_recovered.log`
    （4 卡 device allocations）
