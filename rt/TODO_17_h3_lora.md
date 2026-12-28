# TODO 17 — MiniMax-H3 LoRA 兼容方案

> 日期：2026-12-21  
> 目标：在 `rt/` 的 `--real` 推理路径上接入社区 H3 LoRA，支持 ComfyUI/ai-toolkit、
> Musubi/Kohya、DiffSynth、Diffusers/PEFT 四类文件。  
> 结论先行：**能做，v1 应采用 C++ host 解析 + canonical IR + runtime side branch，
> 不默认做权重 merge。** 下面的方案基于本仓库现有代码和 A750 实测；四类真实文件
> 的 key/alpha/dtype 需要下载后按 §7 的 manifest 流程确认。

> **已决策（2026-12-21）**
>
> 1. **QKV layout 解析规则**：提供 `--lora-qkv-layout` 时以它为准；如果它与
>    envelope 能唯一推断出的 layout 冲突，直接报错，不静默覆盖。未提供该参数时
>    按 envelope 推断；推断不出唯一结论时报错，要求显式指定。§2.10 以此为准。
> 2. **AdaLN LoRA**：v1 **不生成 per-LoRA AdaLN pkg**。有 base `--adaln-pkg`
>    就保留它；`BlockAdaLN` 的 delta 从 AdaLN LoRA 因子在运行时计算（在进程内按
>    本次 run 实际用到的 timestep 算一次、不落盘），在 assembly 时叠加到 base
>    pre-fold 上。
>    缓存/merge AdaLN pkg 留到后续版本（P2）。§3.6 / §5 以此为准。

> **v1 实现状态（2026-12-21，已落地 `rt/`）**
>
> - `src/h3_lora.{h,cpp}`：安全张量 metadata、前缀/component 归一化、四类 dialect
>   检测、A/B 配对、per-module/metadata alpha、QKV per-head de-interleave、
>   fc1 B swap、Diffusers Q/K/V slice、canonical IR、coverage/strict/partial、
>   `--lora-inspect`。当前 T1 ComfyUI 文件识别为 H3_NATIVE（624 keys、208 modules、
>   一域融合 rank-384 block-diagonal QKV），因子 1.865 GiB、最大 slot 35.9 MiB。
> - Runtime：block/refiner 的 QKV/out/fc1/fc2 side branch；pinned slot staging；
>   8-wide epilogue（bf16/f32 base）；BF16/F32 compute；strength=0 跳过 upload 和
>   A/B GEMM；LoRA plain-GEMM 形状加入 step prewarm。block-diagonal 的 T1 QKV
>   仍按一个 rank-384 group 计算，未做三分片优化。
> - AdaLN：base `--adaln-pkg` 原样保留；`BlockAdaLN`/`FinalAdaLN` 从因子按本次
>   run 的 unique timesteps 在 host 现算 delta；block 按 `RealAdaLN::tab` 的
>   `[p][m][j]` 顺序在 pre-fold 叠加，final 在 bias/bf16 之前叠加；v1 不生成
>   per-LoRA AdaLN pkg。BlockAdaLN delta 会退回
>   host assembly（GPU decode overlay 留 P1）。
> - CLI：`--lora path[:strength]`、`--lora-strength`、`--lora-qkv-layout`、
>   `--lora-compute`、`--lora-strict`、`--lora-no-partial`、`--lora-delta-dtype`、
>   `--lora-inspect`。v1 只接受一个 adapter；`--lora-delta-dtype bf16` 明确拒绝；
>   standalone 的 patch/context/time/head target 解析后会报错而不是静默跳过；
>   manifest/canonical bundle 仍为 P1。
> - 验证：T1 strength=0 的 4 个输出 npy 与 base 逐位相同；T1 strength=1 的
>   50-block/1-step 输出有限且与最终二进制前一轮逐位一致，step 21.6 s，层耗时
>   359.7 ms/layer（base 49-step 参考 321.5 ms/layer，约 +12%），overall 32.8 s。四类 dialect 的同 rank-1 LoRA
>   在 block QKV/out/fc1/fc2 上得到逐位相同的 `x_out`；QKV flag 冲突/ Diffusers
>   split 拒绝均按决策报错。合成 BlockAdaLN/FinalAdaLN 文件跑通了 base cinfba
>   package + host delta、bf16 precompute + host delta、以及 CPU
>   `real_build_tables` + delta 三条路径；block delta 与 Python 参考在首层逐值
>   一致（maxabs 8.7e-11，final 2.0e-10）。修复了 host cinfba AdaLN decode 的
>   strict-aliasing UB（改 `memcpy` 读取 `adaln_decode8` 的结果），此前
>   `RT_ADALN_GPU_DECODE=0` 在 `-O2` 下会偶发 NaN。尚未做 diffusers/SGLang
>   端到端数值参考，见 §7.3。
>
> **T3/T4 真实文件（2026-12-22）**
>
> - T3 `MiniMax-H3-LoRA-LineartAnime/model.safetensors`：`DIFFSYNTH_PEFT`，
>   per-head QKV，F32，259 modules / 518 tensors，无 alpha（v1 fallback
>   `alpha=rank=32`），含 50 个 BlockAdaLN + FinalAdaLN。strength=0 与 base
>   逐位一致；50-block 1-step、1-block 2-step（T=3）均有限，host AdaLN 生效。
>   该 LoRA 的 README 指向 Ref2VA + 参考线稿视频；当前 runtime 是 FL2VA、
>   没有 Ref2VA reference conditioning，因此只能做加载/数值兼容测试，不能当作
>   真正的 lineart 生成。
> - T4 `MiniMax-H3-Turbo-Lora-Diffusers`：ckpt500/EMA 两个文件均
>   `DIFFUSERS_PEFT`/split，BF16，363 modules / 726 tensors，metadata 明确
>   `alpha == rank`，含 BlockAdaLN + FinalAdaLN；`convert.py` 确认 qkv split 和
>   fc1 swap。按 49-step fixture 验证过的 shift 公式生成 N=4、shift 12/3 的
>   4-step T2VA case，跑 50 block/4 step + VAE decode：ckpt500 145.9 s、EMA
>   142.6 s，输出 124 帧 1344x768 24 fps 视频；ckpt500 帧观感更清晰，EMA 更暗
>   （README 也提示 early EMA ghosting）。4-step case 在
>   `out/case-T2VA-sglang-5s-turbo4`，视频在 `out/t2va_turbo4_ckpt500/` 与
>   `out/t2va_turbo4_ema_ckpt500/`。
>
---

## 0. 结论摘要

1. **canonical 布局必须用本 runtime 的布局，不是 raw H3 布局**：base checkpoint 是
   Diffusers 格式，runtime 的 QKV stream 已按 `[Q;K;V]` 拼接，`fc1` 是 `[up;gate]`。
   附件设计中的“H3 native canonical”需要按这一点改写。
2. **DiffSynth 的 `.lora_A/B.default.weight` 是 per-head 交错 QKV；社区
   `.lora_A/B.weight` 是连续 `[Q;K;V]`**。两者 `B` 的形状完全一样，不能靠 shape
   自动判断；按 envelope 判定。`--lora-qkv-layout` 可显式指定，但与 envelope 的
   唯一推断冲突时报错；没有 flag 且 envelope 推不出唯一结果时也报错。系统化方案是
   envelope + layout 分离（manifest / canonical bundle 为 P1 扩展，§2.10）。
3. **AdaLN 是 P0，不是可选项**。diffusers 0.43.0 的 H3 loader 明确说明已发布 H3 LoRA
   有 attention/FFN rank 64、AdaLN rank 16 的混合 rank 文件，且可能没有 per-module
   alpha、只在 `__metadata__` 里记录全局 alpha。本 runtime 的 AdaLN 是预计算表，不是
   per-layer GEMM（`s.w_adaln = 0`），所以它要接在 `real_precompute_adaln` /
   `real_build_tables`，不是接在 block loop 上。
4. **DiffSynth 的因子是 fp32**。为了贴近 diffusers 的 unfused LoRA 语义，loader 应保留
   F32 因子并提供 F32 side branch；同时保留 BF16 快速路径。
5. **不建议默认 merge**：base 是 bf16 → cinfba-12，merge 会再引入一次量化；Turbo
   类 distilled LoRA 的更新本来就落在 BF16 ulp 量级，diffusers/SGLang 已有
   “merge 会丢掉大部分更新”的处理。runtime attach 还能复用现有 26.92 GiB weight
   package，不需要为每个 adapter 重建包。
6. **runtime 里只有一块 `transformer`**（本地 `transformer_ref/` 只有 index/config，
   没有权重），所以 `transformer_ref.` 组件、Ref2VA、pruned H3、VDN/H3-World action
   conditioning、text encoder LoRA、VAE LoRA 都不在 v1 范围；它们应进入 diagnostics。
7. **性能不是零成本**。5 s T2VA P=4（约 9,434 行/卡）的实测 layer 是 321.5 ms，
   base QKV/out/FF GEMM 分别约 28.4/9.7/61.2 ms。rank-64 的 side GEMM 只有约
   14.8 ms/layer（bf16 因子）或 32.5 ms/layer（fp32 因子），但 epilogue 还要读/写
   `[tokens, out]` 的 delta，不能忽略。v1 必须用 pinned staging 做每层因子上传，
   不能走 pageable H2D。
8. **weight package 不用改**；`--adaln-pkg` 只存 base 表。v1 **不生成 per-LoRA
   AdaLN pkg**：`BlockAdaLN` 的 delta 用 LoRA 因子在运行时按本次 run 需要的
   timestep 现算到内存，在 assembly 叠加；base pkg 原样复用。缓存/merge AdaLN pkg 留到 P2
   （§3.6 / §5）。

---

## 1. 本框架的事实（从代码核实）

### 1.1 base checkpoint 与 tensor 布局

本仓库的 `RealWeights::load` 读 `diffusion_pytorch_model.safetensors.index.json`，
tensor 名是 `transformer_blocks.N.attn.to_q / to_k / to_v`、`ff.net.0.proj`、
`token_refiner.refiner_blocks.N.*`，即 **Diffusers 分区**（fixture 的语义/参考实现是
diffusers 0.43.0）。

`real_encode_block` 把三个 tensor 按下面的顺序拼进一个 cinfba stream：

```text
QKV:  Q at 0, K at di, V at 2*di      -> [Q | K | V]
FFN:  ff.net.0.proj 原样编码           -> [up | gate]  (runtime 的 SwiGLU 顺序)
```

`rt/kernels/pack.cl` 的 `silu_mul` 注释写得很清楚：

```text
out[m][j] = up * silu(gate), up = in[m][j], gate = in[m][F + j]
```

所以：

* **canonical QKV layout = `[Q;K;V]`**，与 Diffusers 的 `chunk(3)` 顺序、runtime 的
  QKV stream 一致。
* **canonical `mlp.fc1` layout = `[up;gate]`**，与 Diffusers 的 SwiGLU 输出一致。
* raw H3 的 `qkv_proj` 是 per-head `[heads, 3, head_dim]`，`mlp.fc1` 是 `[gate;up]`。
  因此 raw H3 文件要做 **B 的行重排**，不能只改名字。

### 1.2 执行路径与边界

* 50 层 block：`CardRun::real_layer` → `gemm_qkv` → A2A/attention → `out_proj` →
  `real_res_gate` → `real_norm_ada` → `ffn` → `real_res_gate`。
* `token_refiner`：仅在 card 0 的 `real_text_emb` / `real_refiner_block` 中执行；
  base 权重每次运行现场编码进 `w_scratch_`。
* 每层 AdaLN 投影：`s.w_adaln = 0`，**不在 cinfba weight stream 里**；
  `RealWeights` 从 checkpoint 读 `adaln_proj.linear`，在 card 0 上通过
  `real_precompute_adaln` 一次性生成全 schedule 的表。`--adaln-pkg` 就是这张表。
* final AdaLN（`norm_out.linear`）：host 侧每步在 `real_ntab_tables` 里算。
* `proj_in` / `audio_proj_in` / `proj_out` / `audio_proj_out`：host 侧 f32 权重，
  plain GEMM。
* `context_embedder`：card 0 上现场编码为 cinfba stream。
* Ulysses 的 A2A / attention 与 LoRA 正交：LoRA 是 QKV GEMM 之前/之后的逐行线性，
  不需要跨卡通信。

### 1.3 与附件设计的主要差异

| 附件假设 | 本框架实际 | 方案结论 |
|---|---|---|
| canonical 用 raw H3 native 布局 | base 是 Diffusers；runtime QKV `[Q;K;V]`、fc1 `[up;gate]` | canonical 用 runtime 布局；DiffSynth 的 QKV、native 系的 fc1 等按需做 B row transform |
| QKV 只需 fused ↔ split | DiffSynth 是 per-head 交错，社区文件是连续 thirds | 三套：连续 thirds、per-head、Diffusers split |
| `alpha` 缺省 fallback rank | 已发布 H3 LoRA 可能只在 `__metadata__` 写全局 alpha | 读 metadata；per-module alpha 优先 |
| AdaLN 只是普通 target | 本 runtime AdaLN 是预计算表 | v1 用 base pkg + runtime 现算 delta（不生成 per-LoRA pkg）；后续再加缓存/merge pkg |
| A/B 默认 bf16 | DiffSynth 因子是 fp32 | 保留 F32 compute 路径 |
| runtime attach 和 merge 二选一 | base 是 cinfba-12 + 已有 package | 默认 side branch；merge 仅作离线工具 |
| 只提 `transformer.` wrapper | H3 有 `transformer` / `transformer_ref` 两个组件 | `transformer_ref.` 在 v1 报 unsupported |
| 合并进 weight 包也可接受 | Turbo LoRA 更新在 bf16 ulp 量级 | merge 不默认；要提示精度损失 |

---

## 2. 格式与解析

### 2.1 四类输入

| ID | 识别特征 | QKV source layout | QKV → canonical | fc1 → canonical | 因子/alpha |
|---|---|---|---|---|---|
| `H3_NATIVE` | native H3 路径 + `.lora_A/B.weight`（或无 infix）或 `.lora_down/up.weight` | 连续 `[Q;K;V]`（ComfyUI/ai-toolkit repack） | 无需重排 | `[gate;up]` → `[up;gate]`，交换 B 两半 | per-module `.alpha`；缺失用 metadata；缺省 scale 1 |
| `MUSUBI_KOHYA` | 任意 `lora_unet_*` | 连续 `[Q;K;V]` | 无需重排 | 交换 B 两半 | `.alpha` |
| `DIFFSYNTH_PEFT` | native H3 路径 + `.lora_A/B.default.weight` | per-head `[heads, 3, head_dim]` | B 行去交错到 `[Q;K;V]` | 交换 B 两半 | `.alpha`/metadata；常见 fp32 因子 |
| `DIFFUSERS_PEFT` | `transformer_blocks.*` / `token_refiner.refiner_blocks.*` 等 Diffusers 路径 | 分开的 `to_q` / `to_k` / `to_v` | 三个 output slice；不重排 | 原生就是 `[up;gate]` | `.default` 或无 infix；metadata/config alpha |

说明：

* `H3_NATIVE` 的“连续 QKV”是社区 repack 的约定；raw H3 本身的 `qkv_proj` 是
  per-head。逐字节判定两个 layout 不可行（都是 `[3*H*dh, r]`），所以必须依赖格式
  或显式覆盖。附件 §9.3 的 `deinterleave_qkv_B` 只用于 DiffSynth/raw 这一类。
* `fc1` 的交换只作用于 **B 的输出行**。`A` 的输入维不受影响。
* 对 `H3_NATIVE`、`MUSUBI_KOHYA`、`DIFFSYNTH_PEFT`，`mlp.fc1` 的 B 是
  `[gate; up]`，runtime 需要 `[up; gate]`；对 `DIFFUSERS_PEFT`，B 已经是
  `[up; gate]`，不要再交换。
* `token_refiner.blocks.N.*` 的四个线性层同样处理；refiner 没有 AdaLN。

### 2.2 检测顺序

先做 wrapper/component prefix 规范化，再检测：

```text
1. 若 key 里有 DoRA/LoHa/LoKr 特征（lora_magnitude_vector / dora_scale /
   hada_* / lokr_* / lora_mid / .diff / .set_weight）：
   -> UNSUPPORTED_ADAPTER_TYPE，整文件拒绝
2. 任意 lora_unet_* -> MUSUBI_KOHYA
3. 任意 native H3 module + (.lora_A.default.weight | .lora_B.default.weight)
   -> DIFFSYNTH_PEFT
4. 任意 Diffusers module（transformer_blocks.、token_refiner.refiner_blocks.、
   norm_out.linear、proj_in、context_embedder 等）
   -> DIFFUSERS_PEFT
5. 任意 native H3 module + LoRA factor 后缀（lora_A/lora_B/lora_down/lora_up）
   -> H3_NATIVE
6. 否则 UNKNOWN
```

同时命中多个 dialect，或同时出现两个组件（`transformer.` + `transformer_ref.`），
不要静默选一个，直接报 ambiguous。`text_encoder.*` / `lora_te_*` 是 unknown，
不能因为 DiT 部分能解析就悄悄忽略。

> 注意：`.default.` 本身不等于 DiffSynth。Diffusers PEFT dump 也可以是
> `transformer_blocks...lora_A.default.weight`；关键是 module vocabulary。

### 2.3 prefix 与组件

支持的 wrapper，最长匹配、只剥一层：

```text
model.diffusion_model.
diffusion_model.
base_model.model.
```

组件前缀单独处理，不要当作普通 wrapper：

```text
transformer.            -> 当前 DiT，可接受
transformer_ref.        -> 另一分区，v1 报 unsupported（本地也没有它的权重）
```

`transformer.` 与 `transformer_blocks.` 必须分开判断；不能把
`transformer_blocks.` 当成 `transformer.` 的前缀剥掉。剥 prefix 之后再做
`is_native_h3_path` / `is_diffusers_path`。

### 2.4 Musubi 的词表

不能用全局 `_ -> .`。用显式整名匹配，至少覆盖：

```text
lora_unet_blocks_(\d+)_attn_(qkv|out)_proj
lora_unet_blocks_(\d+)_mlp_fc([12])
lora_unet_blocks_(\d+)_adaln_proj_linear
lora_unet_token_refiner_blocks_(\d+)_attn_(qkv|out)_proj
lora_unet_token_refiner_blocks_(\d+)_mlp_fc([12])
lora_unet_video_patch_proj
lora_unet_audio_patch_proj
lora_unet_condition_proj
lora_unet_time_embedder_proj_(in|out)
lora_unet_final_layer_adaln_proj_linear
lora_unet_final_layer_(video|audio)_out
```

`qkv_proj`、`out_proj`、`token_refiner`、`final_layer` 本身就含下划线，所以
逐段 split `_` 必然出错。附件 §8.3 的正则少了 standalone 和一些变体，按上表补全。

### 2.5 后缀与 pairing

统一处理以下 factor 形式：

```text
.lora_A.weight / .lora_B.weight
.lora_A.<adapter>.weight / .lora_B.<adapter>.weight
.lora_down.weight / .lora_up.weight
.alpha / .lora_alpha
```

* v1 只接受无 infix 或 `.default`。“单文件多 adapter-name”暂不支持；如果出现多个
  不同 adapter name，报 `multiple adapter slots`。
* 按 module stem 建 map，先扫完所有 key，再校验 pairing；不依赖 state_dict 顺序。
* `A.shape == [rank, in]`，`B.shape == [out, rank]`，`A.shape[0] == B.shape[1]`。
  不自动 transpose；shape 不行就报 `shape_mismatch`。
* `alpha` 可能是 0-D 或 `[1]` 的标量。注意 `StTensor::rows()` 对 `shape=[]`
  返回 0，不能拿它判断；直接看 `shape.empty()` / 总元素数。
* orphan A 或 B 都是错误；只有 alpha 没有 A/B 的话记 warning，不参与加载。

### 2.6 alpha 解析链

建议的优先级（与 diffusers H3 loader 的语义保持一致）：

1. 每个 module 自己的 `.alpha` / `.lora_alpha`；
2. 如果**整个文件没有任何 per-module alpha**，用全局 alpha：
   * safetensors `__metadata__` 里的 `alpha` / `network_alpha`（H3 的
     `MiniMaxH3LoraLoaderMixin` 明确支持 `__metadata__` 的 `alpha`）；
   * diffusers 的 `lora_adapter_metadata`（JSON 里的 `transformer.lora_alpha`）；
   * 同目录 `adapter_config.json` 的 `lora_alpha`（PEFT）；
3. 仍然没有则 `alpha = rank`，即 scale = 1。

如果出现 per-module alpha tensor，就按 per-module 处理，缺失的 module 用 1.0，
不要拿全局 metadata 去补——这与 diffusers H3 loader 的 `has_alpha_tensors` 行为
一致。全局来源之间冲突时报错。`use_rslora=true` 时 scale 用
`alpha / sqrt(rank)`，需要在 `adapter_config.json` 或 metadata 里读到。

`SafeTensors` 现在的 `open()` 直接跳过 `__metadata__`，需要改成保存
`std::vector<std::pair<std::string,std::string>> metadata`；这是 P0 项，否则
lightx2v 这类只在 metadata 记录 alpha 的文件会按 scale=1 静默算错。

### 2.7 因子 dtype

`--lora-compute auto|bf16|f32`：

* `auto`：F32 因子 → F32 compute；BF16 → BF16；F16 → BF16（沿用
  SGLang 对 fp16 adapter 在 bf16 activation 上的防溢出处理）；混合 dtype 取 F32。
* `f32`：把 A/B 读成 F32，A GEMM 前把 bf16 activation cast 成 f32；diffusers 对
  DiffSynth 的 unfused LoRA 默认就是 f32 计算。
* `bf16`：A/B 都转成 bf16，不保留因子里的超出 bf16 的精度。

这是独立于“delta 存储 dtype”的开关；见 §3.2。

### 2.8 诊断与 coverage

输出建议：

```text
[LoRA] file: foo.safetensors
[LoRA] format: DIFFSYNTH_PEFT  component: transformer
[LoRA] compute: f32  qkv_layout: per-head -> stacked [Q;K;V]
[LoRA] fc1: [gate;up] -> [up;gate] (B row swap)
[LoRA] tensors=400 modules=200 mapped=196 unsupported=0
       missing=4 shape_mismatch=0 unknown=0
[LoRA] alpha: per-module / metadata / fallback  rank range 16..64
[LoRA] coverage: 98.0%  (loaded with warning)
```

coverage 的分母是 adapter 自己声明的 module target 数（映射前的主 module，不按
slices 重复计），不是整个模型的 50×4 个 module；否则“只训练 attention 的 LoRA”
会被误判成低覆盖。建议沿用附件的阈值：

* `>=95%`：加载；有 skip 就 warning；
* `50%..95%`：只有 `allow_partial` 才加载，并强 warning；
* `<50%`：默认拒绝；
* `--lora-strict`：任何 missing/unknown/unsupported 都失败。

### 2.9 行变换伪代码

DiffSynth / raw H3 的 per-head QKV（`H=56, dh=128`）：

```python
assert B.shape[0] == H * 3 * dh
x = B.reshape(H, 3 * dh, rank)
q = x[:, 0:dh].reshape(H * dh, rank)
k = x[:, dh:2 * dh].reshape(H * dh, rank)
v = x[:, 2 * dh:3 * dh].reshape(H * dh, rank)
B_canon = concat([q, k, v], dim=0)     # [3*di, rank]，顺序 [Q;K;V]
```

A 不动；只对 B 的 output 行做置换。失败的 shape guard 要报 `shape_mismatch`，不要
静默截断。

native / Musubi / DiffSynth 的 `fc1`：

```python
assert B.shape[0] % 2 == 0
half = B.shape[0] // 2
B_canon = concat([B[half:], B[:half]], dim=0)   # [gate;up] -> [up;gate]
```

Diffusers 的 Q/K/V 不做行变换，只建三个 output slice；`ff.net.0.proj` 已经是
`[up;gate]`，不做 fc1 swap。所有 transform 都作用在 loader 的 host 因子副本上，
不要修改 safetensors 的 mmap，也不要修改 base 权重。

### 2.10 格式消歧的系统化：envelope + layout + manifest

四个 `H3_*` 标签不是互相正交的属性。实现上要把**序列化 envelope**和**行布局
layout profile**分开：

```text
Envelope（由 key 语法决定）
  namespace       native | diffusers | musubi_flat
  factor_scheme   peft_ab | kohya_down_up
  adapter_slot    none | default | <name>
  component       transformer | transformer_ref

LayoutProfile（由 provenance/配置决定）
  qkv             contiguous | per_head | split | none
  fc1             up_gate | gate_up
  compute         bf16 | f32
  delta           f32 | bf16
```

v1 的 QKV layout 决策规则（以此为准）：

1. 提供 `--lora-qkv-layout`：采用它；如果 envelope 能唯一推断出不同的 layout，
   直接报 `layout conflict`，不静默覆盖。
2. 未提供该参数：按 envelope 推断；module namespace / factor suffix / adapter
   slot / component 必须给出一致结论。
3. envelope 无法给出唯一结论（namespace 混合、slot 混合、`to_qkv` 等未映射写法、
   显式 metadata 与 envelope 直接矛盾）：报错并要求显式指定。

解析器按下面的优先级取证：

| 证据 | 强度 | 用途 |
|---|---|---|
| CLI `--lora-qkv-layout`（v1）/ P1 manifest | 显式声明 | 提供时采用；与 envelope 唯一推断冲突则报错 |
| module namespace | 强 | native/diffusers/musubi、split/fused |
| factor suffix、adapter slot、component | 强（`.default` 是 convention） | factor scheme、组件、DiffSynth 默认 |
| `adapter_config.json` / `__metadata__` | 中 | PEFT 类型、alpha、工具；只做 corroboration |
| dtype、文件名、repo 名 | 弱 | 只做提示，不参与决策 |
| shape | 只做 guard | 永远不用于选择 layout |

当前生态下对应的判定表：

| namespace | factor/slot | QKV layout | fc1 |
|---|---|---|---|
| native | peft_ab + `.default` | per_head（DiffSynth 约定） | gate_up |
| native | peft_ab（无 slot）/ kohya_down_up | contiguous | gate_up |
| musubi_flat | kohya_down_up | contiguous | gate_up |
| diffusers | peft_ab（default/无）或 kohya_down_up | split（`to_q/k/v`） | up_gate |
| diffusers | 出现 fused `to_qkv` | 未知，必须显式（H3 loader 未列为 target） | up_gate |

几点约束：

* `.default` 说明这是 PEFT 导出；在 H3 已知生态里，native module + `.default` 对应
  DiffSynth 的 raw-DiT per-head 布局。这是 **convention**，不是数学证明；diffusers
  0.43.0 的 H3 loader 也用它作为 `is_diffsynth` 的判据。
* 如果 native fused QKV 的文件被重新导出、丢掉了 `.default` / adapter slot，
  **无法从 shape 或数值可靠恢复真实 layout**。这是信息缺失，不是 parser 不够聪明。
  这时 envelope 会按“native + 无 slot”的唯一结论推断成 contiguous。按已决策的
  冲突规则，`--lora-qkv-layout=per-head` 会直接报 `layout conflict`，**因此 v1
  不能用 flag 纠正这种丢失 provenance 的文件**；必须先修复文件或采用带完整
  envelope 的重新导出。默认只报 `layout_inferred`，不报 conflict，因为 envelope
  本身没有歧义；这属于约定推断的边界。
* 同一文件出现 native/diffusers 两种 namespace、同时出现 `transformer.` 与
  `transformer_ref.`、或多个 adapter slot：报 ambiguous/multi-component/multi-slot，
  不做“先命中哪个算哪个”。
* dtype 只能作为提示（DiffSynth 常见 f32，社区 repack 常见 bf16），不能覆盖
  namespace/convention；shape 更不能。

**显式声明是补全歧义的手段，不是无条件覆盖。** v1 只支持
`--lora-qkv-layout`；P1 再考虑与 LoRA 同名的 sidecar manifest（或
`--lora-manifest`），它和 CLI flag 遵循同样的冲突检查：

```json
{
  "schema": 1,
  "source_sha256": "...",
  "component": "transformer",
  "namespace": "native",
  "factor_scheme": "peft_ab",
  "adapter_slot": "default",
  "layout": {"qkv": "per_head", "fc1": "gate_up"},
  "compute": "f32",
  "alpha": {"mode": "metadata", "global": 16},
  "verified_by": "header-inspect"
}
```

* manifest 绑定源码 SHA；hash mismatch 拒绝加载。manifest 中声明的 layout 如果
  与 envelope 的唯一推断冲突，同样报错；它不能静默覆盖 convention。
  `--lora-inspect --emit-manifest` 可生成 manifest，由人工确认后保存。
* 对已知的 T1–T4，CI 和本地缓存都可以在 P1 之后直接用 manifest，不再反复猜。
* 再进一步，可以把 factors 直接写成 **canonical adapter bundle**（已变换到
  runtime layout、带 manifest 与源码 hash 的 safetensors/自定义容器）。runtime
  加载 bundle 时完全跳过 format/layout 推断。这个 bundle 是 P1 的缓存单元；
  v1 只做 CLI flag + envelope 推断。

这样“按格式区分”就变成：**envelope 由 key 语法判定，layout 由 envelope 的唯一
推断或显式 flag 判定，shape 只做校验**；两者冲突或没有唯一推断时明确报错，而不是
静默跑错布局。

---

## 3. Canonical IR 与 runtime attach

### 3.1 IR

v1 的 IR 只是 host 内存里的因子 + 元数据，不做 torch 对象：

```cpp
enum class H3LoraFormat {
    H3_NATIVE, MUSUBI_KOHYA, DIFFSYNTH_PEFT, DIFFUSERS_PEFT, UNKNOWN,
};
enum class H3LoraTargetKind {
    BlockQKV, BlockAttnOut, BlockMLPFC1, BlockMLPFC2, BlockAdaLN,
    RefinerQKV, RefinerAttnOut, RefinerMLPFC1, RefinerMLPFC2,
    FinalAdaLN,
    VideoPatchProj, AudioPatchProj, ConditionProj,
    TimeEmbedIn, TimeEmbedOut, VideoOut, AudioOut,
};
enum class H3LoraCompute { AUTO, BF16, F32 };
enum class H3LoraQkvLayout { AUTO, CONTIGUOUS, PER_HEAD };
enum class H3LoraDeltaDtype { F32, BF16 };

struct H3LoraBSlice {
    int out_begin;       // target 输出行起点
    int out_rows;        // 本 slice 的行数
    size_t b_off;        // 在 factor blob 里的字节偏移，[out_rows][rank]
    float alpha;         // 本 slice 的 alpha
};

struct H3LoraFactorGroup {
    size_t a_off;        // [rank][in] 的字节偏移
    int in, rank;
    H3LoraCompute dtype;
    std::vector<H3LoraBSlice> b;   // 共享 A 的若干输出 slice
};

struct H3LoraTarget {
    H3LoraTargetKind kind;
    int layer = -1;
    std::string path;                 // 诊断用 canonical path
    std::vector<H3LoraFactorGroup> groups;
};

struct H3LoraAdapter {
    std::string path;
    float strength = 1.0f;
    H3LoraFormat format;              // H3LoraFormat::UNKNOWN 时拒绝
    H3LoraCompute compute;
    H3LoraReport report;
    std::vector<uint8_t> factors;      // 规范化后的 A/B，按 target 连续存放
    std::vector<H3LoraTarget> targets;
};
```

关键点是 **FactorGroup**：

* fused QKV 的 A 可以共享：一个 group，一个 `A`，一个 B slice 覆盖
  `[0, 3*di)`。原生 `.lora_A/B`、Musubi、DiffSynth 都是这种。
* Diffusers 的 `to_q/k/v` 各有自己的 A，three groups / three slices，输出区间
  `[0,di) / [di,2di) / [2di,3di)`。
* 即使文件里给的是 fused QKV，也不要求 runtime 重新 factorize；直接把 B 作为
  full-output slice 即可。
* 一个 layer 的 factor blob 可以按 target 顺序排列；`a_off`/`b_off` 是 blob 内
  偏移，不是 host/device 指针。host 与 device plan 共用同一套偏移。

### 3.2 数学与舍入契约

对每个 adapter、每个 slice：

```text
h = A @ x                          // A: [rank, in], x: [M, in]
d = B @ h                          // B: [out_rows, rank]
Y = Y_base + strength * (alpha / rank) * d
```

* `strength` 不写回因子；`alpha` 与 `rank` 也不折进 B（f32 因子下折进去也可以，
  但 v1 保持独立，和附件 §18 一致）。
* `A`/`B` 行主序，直接按 safetensors 的 `[rank,in]` / `[out,rank]` 存；plain
  oneDNN GEMM 用 `wlayout=1`（weights 为 `[N,K]`）即可，不需要 transpose。
* `A` 的输出 `h` 按 `compute_dtype` 存；`B` 的输出是 f32 累加。
* 默认建议 delta 写 f32，epilogue 在 f32 里做
  `Y = cast_bf16(f32(Y_base) + Σ scale * delta)`，最后只舍入一次。
  增加 `--lora-delta-dtype bf16` 快速路径（半带宽），但要注意这与
  torch 的 `out + delta.to(out.dtype)` 的舍入顺序不同；两种模式都应有
  与自身契约一致的 CPU reference。
* 当 `RT_GEMM_DST=f32`（A/B 调试路径）时，base 输出是 f32，epilogue 保持在
  f32，最后由现有 cast 落到 bf16；不要在这条路径上提前 bf16 舍入。
* `strength == 0` 时整个 side branch 跳过（不 upload、不发 GEMM），输出必须与
  base 逐位相同。`alpha == 0` 的 slice 同理跳过。
* 多个 adapter 按文件/参数给定的固定顺序累加；不要用无序并行归约，保证可重复。
* f32 因子的 A GEMM 需要把 bf16 activation cast 成 f32。不要在 oneDNN 里做
  bf16×f32 混合 matmul：实测该组合会退到很慢的路径（A750，M=2048,K=5376,N=64：
  bf16×bf16 0.13 ms，f32×f32 0.81 ms，bf16×f32 约 13.7 ms）。

### 3.3 target 与 runtime 接入点

| canonical target | 文件来源 | runtime 接入点 | 阶段 |
|---|---|---|---|
| `blocks.N.attn.qkv_proj` | Diffusers `to_q/k/v`；native/Musubi/DiffSynth `qkv_proj` | `CardRun::gemm_qkv` 的 base GEMM 之后、`pack_a2a` 之前 | P0 |
| `blocks.N.attn.out_proj` | Diffusers `to_out.0`；native/Musubi/DiffSynth `out_proj` | `out_proj` 之后 | P0 |
| `blocks.N.mlp.fc1` | Diffusers `ff.net.0.proj`；native/Musubi/DiffSynth `fc1` | `ffn` 中 base gate/up GEMM 之后、`silu_mul` 之前 | P0 |
| `blocks.N.mlp.fc2` | Diffusers `ff.net.2`；native/Musubi/DiffSynth `fc2` | `ffn` 中 base down GEMM 之后 | P0 |
| `blocks.N.adaln_proj.linear` | 同上 | card 0 `real_precompute_adaln` 的 C 上；fallback `real_build_tables` | P0 |
| `token_refiner.blocks.N.attn.*` / `mlp.*` | `token_refiner.refiner_blocks.*`；`token_refiner.blocks.*`；Musubi `token_refiner_blocks_*` | `real_refiner_block` 内对应 GEMM | P0 |
| `final_layer.adaln_proj.linear` | Diffusers `norm_out.linear`；native `final_layer.adaln_proj.linear` | host `real_ntab_tables` / `real_build_tables` 的 `lin` | P0 |
| `video_patch_proj` / `audio_patch_proj` | Diffusers `proj_in` / `audio_proj_in`；native 同名 | `real_pack_inputs` 的 plain GEMM | P1 |
| `condition_proj` | Diffusers `context_embedder`；native 同名 | `real_text_emb` 的 cinfba GEMM、bias 之前 | P1 |
| `time_embedder.proj_in/out` | Diffusers `time_embedder.linear_1/2`；native 同名 | host `real_time_embedding` | P1 |
| `final_layer.video_out` / `audio_out` | Diffusers `proj_out` / `audio_proj_out`；native 同名 | `real_heads` 的 plain GEMM | P1 |

表中没有的（`norm1/norm2`、`q_norm/k_norm`、`final_norm`、token refiner 的
`final_norm`）是 RMSNorm，不是 LoRA-able Linear，按 unknown 处理。

### 3.4 AdaLN 的特殊路径

本 runtime 的 AdaLN 只在两处：

1. **每层 projection**：base 表由 `real_precompute_adaln` 对 schedule 的全部去重
   timestep 生成（`C[adaln_n][slots] = W[adaln_n][temb_dim] · silu(temb)^T`，
   加 bias、做一次 bf16 RNE），或者从 `--adaln-pkg` 载入。v1 的 `BlockAdaLN`
   走 **runtime attach**：base 表保持 base-only；按本次 run 需要的 timestep 从 LoRA 因子现算
   delta：

   ```text
   δ[l][s] = Σ_g (alpha_g / rank_g) * B_g (A_g silu(temb_s))
   ```

   然后在 `real_adaln_assemble` 中把 `strength * δ` 加到 base 的 pre-fold 值上，
   再做 p=1/4 norm fold。delta 在 pre-fold 空间里，不能把 norm 权重折进 delta。
   `A`/`B` 的 shape 是 `[rank, temb_dim]` / `[adaln_n, rank]`，只需要在算 delta
   时使用，不进 per-step 的 block 因子上传 blob；算出的 delta 只放内存，不落盘。
2. **final AdaLN**：`real_ntab_tables` / `real_build_tables` 在 host 上算
   `lin[T][2d]`；LoRA 加在 `lin` 上。`T ≤ 3`，纯 host 计算即可。

与 package 的关系见 §3.6 / §5。v1 **不生成 per-LoRA AdaLN pkg**：有 base
`--adaln-pkg` 就保留它，delta 按当前 schedule 从因子现算；没有 base pkg 就按现有
逻辑算 base 表，delta 同样在 assembly 叠加。缓存/merge AdaLN pkg 作为后续 P2
功能，届时单独定义签名的语义。

### 3.5 side branch 的具体执行

以 block QKV 为例（QKV 有 base 输出 `qkv_`，target out width `N=3*di`）：

1. base 的 `gemm_qkv` 按 `cfg.chunk` 算出 `qkv_` 的 bf16 行；
2. 对每个 target/group/slice，在 base chunk 内按 `lora_chunk`（建议 512）切子块：
   * 若 `compute=f32`，把 `x` 子块 cast 成 f32；
   * `A` GEMM：`run_plain(x, A, h, M, in, rank, adt, wdt, cdt)`；
   * `B` GEMM：`run_plain(h, B, delta, M, rank, out_rows, ...)`；
   * epilogue：`base[row, out_begin:out_begin+out_rows] += scale * delta`；
3. 所有 target 处理完后再走 `real_zero_pad` / `pack_a2a` / attention。

对 `fc1` 同理，但 epilogue 必须发生在 `silu_mul` 之前；对 `fc2` / `out_proj`，
epilogue 发生在 `res_gate` 之前。不要在 `pack_a2a` 或 attention 之后补，否则
Ulysses 已经把行切走了。

base GEMM 的 `dst` 默认是 bf16；side branch 的 `delta` 建议保持 f32，epilogue
读 base bf16、读 delta f32、写 base bf16。若使用 f32 base（`RT_GEMM_DST=f32`），
epilogue 是 f32 + f32，最后由原来的 cast 处理。

`Gemm::run_plain` 当前每个 GEMM 内部会 `st.wait()`；v1 可以按这个简单方式先做，
后续再把 A/B/epilogue 串到同一张 immediate command list 上。注意框架已经在
`Gemm::ensure_plain` 里加了 `attr.set_deterministic(true)`，但 plain GEMM 的
kernel 选择可能随 buffer alignment 变化；LoRA 的 A/B/epilogue 必须做两次运行
逐位一致的测试（见 §7）。

### 3.6 AdaLN 的缓存/包策略（v1 决策）

先厘清语义。`RealAdaLN` 存的是 `[layers][slots][18][d]` 的 **pre-fold** 表：
每个 slot 里是 base AdaLN linear 的输出（已加 bias、已做一次 bf16 RNE），
`real_adaln_assemble` 之后才对 p=1/4 乘 norm 权重。LoRA 的增量必须在 pre-fold
空间相加：

```text
δ_g[l][s] = (alpha_g / rank_g) * B_g (A_g silu(temb_s))     # 文件自身 scale
ΔC[l][s]  = Σ_g strength_g * δ_g[l][s]                     # user strength 在此应用
table     = fold(base_pre + ΔC)
```

* **不要把 norm 权重折进 delta**。p=1/4 的 norm fold 是对整个 `base + ΔC` 做的，
  delta 只是线性投影输出的增量。
* **runtime attach 语义**：base 表里的 bf16 值就是 base linear 的输出；delta 在
  assembly 时以 f32 加到它上面，再 fold。这与 block side branch 完全一致
  （base GEMM 的 bf16 输出 + LoRA 的 f32 delta），也保证 `strength=0` 时逐位等于
  没有 LoRA 的 base。
* **merged/fused 语义**（先算 base+delta 的 f32，再舍入成 bf16 表）与上面的
  attach 语义不同。v1 走 attach；后续如果做 merged AdaLN pkg，它属于 fused 语义，
  不能和 v1 的“无 pkg”路径混着比逐位。

**v1 的决策**：

* **不生成 per-LoRA AdaLN pkg**，也不把 LoRA delta 写进 base `--adaln-pkg`。
* base `--adaln-pkg` 继续作为 **base-only** 表使用；`BlockAdaLN` 的 delta 从
  AdaLN LoRA 因子按本次 run 需要的 timestep 在运行时现算到内存，在 assembly 时加到 base
  pre-fold 上。
* 没有 base pkg 时，按现有 `real_precompute_adaln` 路径从 checkpoint 算 base；
  delta 仍按 runtime attach 方式在 assembly 叠加，不改变 base 表的生成逻辑。
* **“现算”的 v1 实现口径**：按本次 run 实际用到的 unique timestep 集合
  （`real_adaln_timesteps(...)` 的结果，通常就是各 step 的 `unique_ts` 并集）
  一次算出 delta 表（只放内存，不落盘），不是每个 denoise step 重读因子。
  base pkg 如果覆盖更宽的 97-slot schedule，2-step run 仍只算自己需要的 3 个
  slot，不要求重算全部 97 个。若后续内存/启动实测有压力，再考虑只对 active T
  计算的版本。
* **后续 P2**：增加缓存/merge AdaLN pkg 功能（按当前决策走 merged 表方向）。
  到时需要定义 base signature、adapter canonical hash、schedule、strength 和
  compute dtype 的签名/校验；merged 表会把 strength 和 schedule 烘焙进去。
  如果未来需要动态 strength/多 adapter，再考虑 delta 形式的扩展。

尺寸参考（用于判断 v1 内存和 P2 包大小，rank 不改变表大小）：

| 对象 | 大小 |
|---|---|
| base/delta 表，97 slots（49-step） | 895.2 MiB bf16 / 671.4 MiB cinfba-12 / 1.75 GiB f32 |
| base/delta 表，3 slots（2-step） | 27.7 MiB bf16 / 20.8 MiB cinfba-12 / 55.4 MiB f32 |
| AdaLN 因子，rank16，50 层 | 约 152 MiB bf16 / 304 MiB f32 |
| AdaLN 因子，rank64，50 层 | 约 607 MiB bf16 / 1.19 GiB f32 |

因此 v1 的 base pkg + 内存 delta 是“零额外磁盘、保留 strength/多 adapter”的方案；
后续缓存/merge pkg 的主要收益是省掉每次 run 的 delta 现算（以及可能的 base 组合
时间），代价是 schedule/strength 绑定和每 adapter 约 0.66 GiB（97 slots）。

**实现顺序**：

* 先做 host 侧 `real_adaln_assemble` 的 delta 输入（它已经支持 bf16 和 cinfba
  两种 base 表，加一个 delta 表最直接）；v1 的 `BlockAdaLN` 都走这条。
* GPU decode 路径可以暂时让 AdaLN LoRA 退回 host assembly，等 overlay 稳定后再
  扩展；不要为了省一个函数就生成 merged 表。
* 缓存/merge pkg 的接口、签名和 dump/load 放到 P2。
* **final AdaLN**（`norm_out.linear`）是 host 每步算的 `[T][2d]`，T≤3；直接加
  因子 delta 即可，不值得为它做任何 pkg/cache。

---

## 4. 内存与性能

### 4.1 base 实测

用当前的 5 s T2VA P=4 case（`S_real=37,736`，约 9,434 行/卡）的日志：

```text
step 1: card0 321.5 ms/layer
  qkv   28.4 ms
  out    9.7 ms
  ffn   61.2 ms
  attention 148.9 ms
  fetch/d2h/h2d 等剩余项
```

这是 `out/t2va_rt_sglang_cuda_embed_s49_gpu/run.log` 的 49-step 基线；30/49-step
的整体数字在 README。注意 base 的 `fetch` 是后台线程，不能和“每层关键路径”
简单相加。

### 4.2 side GEMM 实测

`gemm_f16_bench`（plain oneDNN，A750，wlayout=1，M=2048 的 chunk；out 是整行
M=9,434）在 5 s case 上按 4.6 个 chunk 折算，**只算 side GEMM，不含 epilogue、
cast 和 upload**：

| 因子 | QKV | FF up | FF down | out | 合计/layer |
|---|---:|---:|---:|---:|---:|
| bf16, r32 | 4.3 | 4.7 | 2.9 | 1.3 | **13.1 ms** |
| bf16, r64 | 3.6 | 5.1 | 4.5 | 1.6 | **14.8 ms** |
| bf16, r128 | 4.9 | 6.2 | 7.7 | 1.3 | **20.1 ms** |
| f32, r64 | 9.9 | 11.8 | 8.6 | 2.2 | **32.5 ms** |

`out` 这里是整行 M=9,434 的测量；v1 实际按 `lora_chunk` 切分会有更多小 GEMM，
表里的数字只作量级参考。

对照 base QKV/out/FF 共约 99.3 ms、整个 layer 321.5 ms：

* bf16 r64 的 side GEMM 约 +4.6% layer（+15% 于三组 GEMM）；
* f32 r64 约 +10% layer（+33% 于三组 GEMM）；
* 这还没算 epilogue。base 的 QKV/FFN 输出已经是 bf16；低秩 GEMM 的 FLOPs 很小，
  **`[tokens, out]` delta 的写/读才是主要成本**。

### 4.3 epilogue 与 upload 的成本

以 5 s case 每卡约 9,434 行计，四个 target 的输出元素合计约 5.75×10⁸：

* delta f32：B GEMM 写 4 B + epilogue 读 4 B + 读 base 2 B + 写 base 2 B
  ≈ 12 B/elem → 约 6.9 GB/layer；
* delta bf16：约 8 B/elem → 约 4.6 GB/layer；
* 按有效带宽 350 GB/s 粗估，分别约 20 / 13 ms/layer。真实值要以实测为准，
  但量级足够说明：**不要只按低秩 GEMM 的 FLOPs 估开销**。

因子大小（每层，block 四个 target，published 的 attention/FFN 64）：

```text
bf16 r64:  QKV 3.4 + out 1.6 + fc1 4.4 + fc2 2.5 ≈ 11.9 MB/层
f32  r64:  约 23.8 MB/层
AdaLN r16: 仅 precompute 用，f32 约 6.4 MB/层
```

4 卡、50 层、每 step 上传 bf16 因子约 2.4 GB，f32 约 4.8 GB。TODO_16 的日志显示
pageable H2D 的 4 卡 aggregate 只有 ~1.2 GB/s；这种情况下 f32 因子上传会吃掉
数秒/step。**v1 必须把 LoRA factor 放进 pinned 双缓冲，和 base 的 fetch 一样
预取**：

* 默认路径：扩展 `PinnedStage` 的 ring，在 base 的 miss window 后追加
  `lora_factor_bytes` 的段；producer 线程在填 layer l+1 时一起复制。
* `--overlap-fetch` 路径：在 `prefetch_into` 的 `copy2_*` 队列里追加 factor
  H2D，设备上使用独立的 `lora_factors_` buffer（因为 `w_scratch2` 是双缓冲的）。
* ring 关闭或分配失败时退回 pageable，但要打 warning；这与 base 的
  `PinnedStage` 失败语义一致。

`per-layer` 因子 blob 不要每次做 `std::vector` 重排：在 loader 结束时就把同一
套 `a_off`/`b_off` 固化，host/device 用同一个 offset。

### 4.4 设备内存与 cache budget

`run_real` 现在的 `fixed` 由 `fixed_device_bytes + real_dev_bytes` 算出，再由
`vram - fixed - margin` 给 cinfba cache。LoRA 要把它新增的固定 buffer 算进去，
否则会在运行时 OOM 或把 cache 挤到失败：

* per-layer factor blob（bf16 rank64 约 12 MB；f32 约 24 MB；H3 rank128 约 23/46 MB）；
* `lora_delta` f32 scratch：建议 `lora_chunk=512`，最大 N=2F=28,672 →
  512×28,672×4 ≈ 58.7 MB（复用给 out/fc2/adaln；AdaLN 预计算是
  `[slots][adaln_n]` ≈ 38 MB，能放进同一块）；
* f32 compute 的 `lora_x_f32`：最大 K=14,336 → 512×14,336×4 ≈ 29.4 MB；
* hidden：`[lora_chunk][max_rank]`，rank≤512 时不到 1 MB。

合计约 85 MB/卡（bf16、factor 双缓冲）到 140 MB/卡（f32、含 x_f32），要在
`fixed_device_bytes` / `real_dev_bytes` 里显式计账，并打印新的 cache budget。
不要把 factor 全部常驻 VRAM：rank64 bf16 的全 50 层因子已经约 0.6 GB，f32 约
1.2 GB；在 8 GB 卡上应优先留给 base cinfba cache，v1 走 per-layer 流式。
后续可以用 `--lora-cache-gib` 做“装得下才常驻”的加法，不属于 P0。

### 4.5 为什么不默认 merge

* base bf16 权重 merge 后再 bf16 舍入，会丢掉 Turbo 类小于 BF16 ulp 的更新；
  SGLang 的 `merge_mode=auto` 专门测“merge 丢了多少 update”，MiniMax-H3 Turbo
  被点名。diffusers 的 H3 loader 文档也说明 DiffSynth 的 fp32 因子默认走 fp32
  unfused 路径。
* base 在 runtime 里是 cinfba-12；如果从 package 里 dequant → add → requant，
  是第二轮有损量化。若从 checkpoint 重新编码（推荐的单次编码路径），也仍要
  为每个 adapter 生成 26.92 GiB 的包，49-step 的启动成本不可接受。
* merge 还会永久失去 strength 动态调整、多 LoRA 和多 adapter 能力。
* 因此：**runtime attach 是默认路径；离线 merge 只作为后续工具**，并且必须
  打上“bf16/cinfba 合并会丢精度”的 warning。附件中的 merge 公式保留在
  §3.2 的数学参考里即可，不需要 v1 实现。

### 4.6 预热的 GEMM primitive

`warm_step_gemms()` 目前只预热 base 的 QKV/out/FF 和 prelude shapes。LoRA 增加了
大量小 shape（A：`M=lora_chunk, K=in, N=rank`；B：`M=lora_chunk, K=rank, N=out`；
f32/bf16 各一套），第一次 step0 的 oneDNN JIT 可能落在关键路径上。应在
`warm_step_gemms` 里按实际 adapter 的 rank、target、`lora_chunk` 调
`prepare_plain`；AdaLN 预计算和 refiner 的 shape 也要覆盖。预热是 host-side，
不启动 GEMM。

---

## 5. package 与 dump 行为

* `--weight-pkg`：**可以继续用**。base cinfba 包不需要因为 LoRA 改变；LoRA 的
  side branch 在运行时叠加。`model_signature()` 仍只描述 base，这与“包 = base
  权重”的语义一致。
* `--adaln-pkg`：**v1 可以继续用**，但它是 base-only 表。命中 `BlockAdaLN` 时，
  runtime 从 LoRA 因子按本次 run 需要的 timestep 现算 delta 并在 assembly 叠加；不会生成
  或改写 per-LoRA AdaLN pkg。没有 base pkg 时，base 表按现有
  `real_precompute_adaln` 生成，delta 仍按同一规则叠加。只命中 final AdaLN 时
  不受影响（final 是 host 每步算的）。详见 §3.6。
* **v1 不提供 per-LoRA AdaLN pkg**。`--dump-adaln-pkg` 与 `--lora` 同时出现时，
  dump 出来的仍然是 **base 包**，不包含 LoRA；日志要明确
  `[LoRA] package output is base-only`。
* **后续 P2**：增加“缓存/merge AdaLN pkg”功能，使用独立开关（例如
  `--dump-adaln-lora-pkg` / `--lora-adaln-pkg`），不要复用或覆盖 base
  `--adaln-pkg`。到时要定义：
  * 按当前决策存 merged base+LoRA 表，它属于 fused 语义，和 v1 的 attach 路径
    不会逐位一致；
  * 签名至少包含 base signature、adapter canonical hash、schedule（time slot
    集合）、compute/delta dtype、user strength 和 adapter stack；
  * 多 adapter/动态 strength 的扩展（delta 形式）留到以后，不在 v1/P2 首版里
    自动做。
* 多 adapter、strength 变化都不改 base 签名；以后如果做 merged package，签名必须
  包含 LoRA 文件 hash、格式、transform 和 strength，否则会把错配的包加载进来。
* **2026-12-25（TODO_19）**：base package 现在已带 variant/composition/model_tag/
  generation_tag 和 manifest；`composition=base` 仍是唯一被 runtime 接受的包类型。
  merged/mixed package 的 ordered adapter recipe、`transform_digest` 和 runtime
  拒绝策略见 [`TODO_19_package_generation_tags.md`](TODO_19_package_generation_tags.md) §7。

`run_t2va_sglang.sh` 默认会传 `ADALN_PKG`；v1 可以继续保留它，runtime 会用它做
base 表并额外叠加 AdaLN LoRA 的现算 delta。建议脚本加 `LORA` / `LORA_STRENGTH`
变量，但保持“脚本只传参数、runtime 做解析/校验”，避免脚本自行解析用户 LoRA。

---

## 6. 代码改动点

### 6.1 新模块

建议按附件的“detect / parse / transform 分离”拆成三个逻辑模块；落地可以合并为
下面两组文件（`h3_lora.h/.cpp` + `h3_lora_runtime.h/.cpp`）：

```text
rt/src/h3_lora.h/.cpp
    - IR / report / options / target 枚举
    - SafeTensors 的 key 规范化、format detection、prefix/component
    - Musubi unflatten、alpha 解析、pairing、shape guard
    - QKV per-head / fc1 swap transform
    - host factor blob 构建（layer 顺序、对齐）
    - `--lora-inspect` 的入口
rt/src/h3_lora_runtime.h/.cpp
    - per-card factor upload / pinned stage
    - side branch GEMM + epilogue 的封装
    - layer/target 查找接口
```

如果想更贴近附件的表述，也可以拆成 `h3_lora_detect.*` / `h3_lora_parse.*` /
`h3_lora_transform.*`；关键是 runtime 只认 canonical IR，不认训练器品牌。

### 6.2 现有文件的接线

* `rt/src/rt.h`：`Config` 增加一个 adapter 路径/strength、`LoraQkvLayout`、
  `LoraCompute`、`strict/allow_partial`、`lora_inspect`（实现上用 int 枚举值避免
  `real.h` 的包含环）。v1 只接受一个 `--lora path[:strength]`，重复会报错；多
  adapter 留 P1。`--lora-qkv-layout` 是显式声明（有冲突检查，不是无条件
  override）；`--lora-compute` 是 dtype override。
* `rt/src/main.cpp`：解析上述参数；`--lora-inspect` 可以在真正加载 66 GB 权重前
  退出（只需要 config 的 dims 时更简单；至少要在 mmap 后、Reservoir 前）。
* `rt/src/real_io.h/.cpp`：`SafeTensors` 增加 `metadata`；标量读取辅助；
  如有 sibling `adapter_config.json`，读 JSON（复用现有最小 JSON parser，或在
  h3_lora 内做）。
* `rt/src/real_main.cpp`：`run_real` 在 `w.load` / `rc.load` 后、Reservoir 分配前
  加载 LoRA；把 host 因子字节加进 `MemAvailable` 检查；把 plan 挂到 `Shared`；
  校验 layout 声明与 envelope 冲突；`--adaln-pkg` 仍按 base-only 使用，BlockAdaLN
  的 delta 在运行时装；v1 不生成 per-LoRA AdaLN pkg；把 `cfg.lora` 传下去。
* `rt/src/real.h` / `real.cpp`：`RealDims` 是校验 shape 的唯一来源；
  `real_build_tables` / `real_ntab_tables` 加 final AdaLN / AdaLN fallback 的
  LoRA overlay；`real_encode_refiner` 不需要改 base 编码，只在 refiner block
  的 GEMM 后叠加。
* `rt/src/card.h` / `real_card.cpp`：
  * `Shared` 增加 `const H3LoraPlan* lora`；
  * `RealDev` 增加 `lora_factors`（当前层）、`lora_delta`、`lora_x_f32`、
    `lora_hidden`、`lora_upload_stage`；
  * `real_run` 在 `fetch_weights(l)` 之后、`real_layer(l)` 之前做 factor 预取/上传；
  * `real_layer` / `real_refiner_block` 在对应 GEMM 后调用 side branch；
  * `BlockAdaLN`：base 表保持 base-only（来自 precompute 或 base pkg）；增加一个
    从 AdaLN 因子算 `δ` 的进程内表（v1 一次算本次 run 需要的 timesteps），在
    `real_adaln_assemble` 中按 strength 叠加；`real_precompute_adaln` 不把 LoRA
    烘进 base 表；
  * `warm_step_gemms` 增加 LoRA 形状；AdaLN delta 的 (N, rank, slots) 形状也要
    预热。
* `rt/src/card.h` 的 `fixed_device_bytes` 和 `real_main.cpp` 的 `real_dev_bytes`：
  把 §4.4 的固定 buffer 加进去；`run_real` 的 cache budget 自然变小。
* `rt/src/card.cpp` 的 `gemm_qkv` / `out_proj` / `ffn`：加 target 参数或通过
  `CardRun` 的当前 target 上下文；synthetic 路径没有 plan 时必须是 no-op，不能
  改变现有输出。
* `rt/src/gemm.cpp`：先直接复用 `run_plain`；后续若需要，再增加一个
  “run without wait” 接口，把 A/B/epilogue 串到同一张 command list。
* `rt/kernels/pack.cl`：新增 epilogue kernel（`lora_add_bf16_f32`、
  `lora_add_bf16_bf16`、`lora_add_f32_f32`，带 `row_stride`/`col_offset`），以及
  AdaLN 的 f32 add；编译进 `build/kernels`。
* `rt/Makefile`：`SRC` 加新文件；host-only 的 `h3_lora_test` 不链接 oneDNN/ZE
  或只链接 l0，按现有 `real_io_test` 的构建方式。
* `run_t2va_sglang.sh`、`rt/README.md`、`rt/REAL_INPUT.md`：文档和 env。
* `release_git/` 是另一份快照；本次已在 `rt/` 验证后同步 LoRA 源文件（保留 release 的
  `build/den` / `third_party` 构建默认值），`release_git/rt` 已重新构建 binaries。

### 6.3 API 形态

```cpp
struct H3LoraOptions {
    float strength = 1.0f;
    bool strict = false;
    bool allow_partial = true;
    H3LoraQkvLayout qkv_layout = H3LoraQkvLayout::AUTO;  // auto/contiguous/per-head
    H3LoraCompute compute = H3LoraCompute::AUTO;         // auto/bf16/f32
    H3LoraDeltaDtype delta = H3LoraDeltaDtype::F32;      // f32/bf16
    std::string component = "transformer";               // 只接受 transformer
};

struct H3LoraReport {
    H3LoraFormat format = H3LoraFormat::UNKNOWN;
    int total_tensor_keys = 0;
    int adapter_modules = 0;
    int mapped_modules = 0;
    int missing_modules = 0;
    int unsupported_modules = 0;
    int shape_mismatches = 0;
    int unknown_keys = 0;
    float coverage = 0.0f;
    std::string alpha_source;
};

bool h3_lora_load(const std::string &path, const RealDims &dims,
        const H3LoraOptions &opt, H3LoraAdapter &out, std::string &err);
```

runtime attach 不需要 `H3Model` 类；本 runtime 的“model”是 `RealWeights` +
`Shapes` + 每张卡的 `CardRun`。因此：

```cpp
// 在启动卡片前构造，只读共享
std::vector<H3LoraAdapter> loras;
// Shared 里挂 H3LoraPlan*
// 每张卡在 real_init 时分配 lora_factors/lora_delta/lora_x_f32
```

这样不引入 torch，不改变现有 `RealWeights` / `Reservoir` 生命周期。

---

## 7. 测试与验收

### 7.1 单元测试（无 GPU）

* **detector**：四类 dialect；ambiguous；unknown；DoRA/LoHa/LoKr；
  `transformer_ref.`；`transformer.` vs `transformer_blocks.`。
* **parser**：A/B pairing；down/up；per-module alpha；缺 alpha；metadata alpha；
  `lora_alpha`；多 adapter-name（应拒绝）；orphan；shape mismatch；scalar shape。
* **transform**：
  * DiffSynth per-head B → `[Q;K;V]` 的逐行映射（用 `H=2,dh=4` 之类的小维度，
    比较 ΔY 而不是只比 shape）；
  * fc1 `[gate;up]` → `[up;gate]` 的 B 半段交换；
  * Diffusers Q/K/V 三个 slice 与 fused canonical 的 ΔY 等价；
  * 共享 A 时 A 不变、B 不重复；
  * `swap(swap(B)) == B`。
  这些 transform 已经能用 diffusers 的
  `_convert_non_diffusers_minimax_h3_lora_to_diffusers` 做交叉验证：本机
  diffusers 0.43.0 的 synthetic key 测试确认了 `.default` 走 per-head、
  非 `.default` 走连续 thirds、fc1 只交换 B。
* **IR**：layer 顺序、offset 对齐（256 B）、target slice 不重叠、rank/alpha。
* **CLI/report**：`--lora-inspect` 输出、coverage 阈值、strict/partial。

### 7.2 真实文件的 manifest（不提交 GB 文件）

按附件 §20 的四个文件生成：

```text
T1  Comfy-Org/MiniMax-H3 ... comfyui_bf16.safetensors  (H3_NATIVE, ~1.96 GB)
T2  OxBee/MiniMax-H3-ORB360-CardSpin ... step1500       (MUSUBI_KOHYA, ~596 MB)
T3  DiffSynth-Studio/MiniMax-H3-LoRA-LineartAnime/model.safetensors
                                                         (DIFFSYNTH_PEFT, ~1.26 GB)
T4  InstantX/MiniMax-H3-Turbo-Lora-Diffusers ...         (DIFFUSERS_PEFT, ~851 MB)
```

CI 只存 JSON manifest：

```json
{
  "format": "DIFFSYNTH_PEFT",
  "metadata": {"alpha": "16"},
  "keys": [
    {"key": "blocks.0.attn.qkv_proj.lora_A.default.weight",
     "shape": [64, 5376], "dtype": "F32"},
    {"key": "blocks.0.attn.qkv_proj.lora_B.default.weight",
     "shape": [21504, 64], "dtype": "F32"}
  ]
}
```

manifest 还要带 `alpha`、`dtype`、模块数和预期 target 数，直接喂给 host-only 的
parser test。真实权重只做 manual/integration；如果本机没有 Hugging Face 网络，
可以用用户侧下载后放进 `inputs/` 的方式，manifest 仍然是 CI 的稳定基线。

### 7.3 端到端参考

* reference 以 diffusers 0.43.0 为准（fixture 的 `spec.json` 已经这么定）。
  用 `MiniMaxH3ModularPipeline` + `load_lora_weights` 的 H3 loader 生成带 LoRA 的
  `denoise_steps_*` 或至少带 LoRA 的 stage dumps。
* 用 SGLang 的 H3 LoRA 加载器做第二实现交叉验证；它支持四类格式，适合发现
  “diffusers 能加载但本框架 mapping 不同”的问题。
* 验收分两层：
  1. **transform 层**：小矩阵的 ΔY 与 CPU reference 相同（f32 容差、bf16 记录
     误差）；QKV/fc1 的行重排必须精确等于 permute。
  2. **step 层**：至少 T3（DiffSynth f32/per-head）和 T4（Diffusers split）各跑
     一次 1-step/2-step 参考；T1/T2 的 parser/manifest 必过，数值至少抽一个。
     对比 `x_out` 的相对误差/cos，不要求与 diffusers 逐位（base 本身已是
     cinfba/bf16 路径）。
* **strength=0**：四类 dialect 分别跑一次，`x_out_*.npy` 与 base run 逐位相同。
* **可重复性**：同一 LoRA 两次运行（含 f32 compute）逐位一致；plain GEMM 的
  kernel 选择不能用 alignment 敏感的路径。
* **package 组合**：有/无 `WEIGHT_PKG`；有/无 `ADALN_PKG`；命中 `BlockAdaLN` 时，
  v1 应验证 base pkg + 现算 delta 与“重算 base + delta”逐位/数值一致，且
  strength=0 等于 base。v1 不应生成 per-LoRA AdaLN pkg。
* **coverage/诊断**：只训练 subset 的 adapter 不应因“模型只加载了部分 target”
  被误判；带未知 standalone 的 adapter 按阈值 warning；strict 必须失败。
* **性能**：在 5 s T2VA P=4 的同一 case 上记录 layer 时间、upload 时间、
  epilogue 时间、`step` 总时间；分别测 rank 16/64/128、bf16/f32、单/多 adapter。
  预期在 bf16 r64 上每层增加约 10–15%，f32 约 15–25%；如果实际超出，优先做
  §8 P2 的融合优化，不要先动 base 的数学路径。

### 7.4 最小验证命令形态

```bash
source /opt/intel/oneapi/setvars.sh
cd rt
./build/rt --real --cards 4 \
  --case ../fixtures/h3/case-T2VA-sglang-5s \
  --steps-dir ../fixtures/h3/case-T2VA-sglang-5s/denoise_steps_37_b50 \
  --resident 50 --blocks 50 --nsteps 2 --step 0 --rollout \
  --lora /path/to/lora.safetensors:1.0 \
  --real-out /path/to/out_lora
```

`--lora-inspect`、`--lora-strict`、`--lora-qkv-layout` 用于排错。v1 中如果 LoRA
命中 AdaLN，`ADALN_PKG` 仍然可以保留：runtime 用它做 base 表，再叠加从 AdaLN
因子现算的 delta；v1 不生成 per-LoRA AdaLN pkg。`--lora-qkv-layout` 与 envelope
唯一推断冲突时，命令应直接报错。

---

## 8. 分阶段

### P0（v1，建议一次覆盖四类 dialect）

- [x] `SafeTensors` metadata；key prefix/component；detect/parse alpha/pairing。
- [x] 四类 dialect 的 parser：H3_NATIVE / MUSUBI_KOHYA / DIFFSYNTH_PEFT /
      DIFFUSERS_PEFT。
- [x] QKV per-head de-interleave、fc1 B swap、Diffusers Q/K/V slice；fused QKV
      共享 A group。Diffusers 的 q/k/v A 仍逐 target 存储（正确但未做共享优化）。
- [x] block QKV/out/fc1/fc2 + refiner 四层的 side branch。
- [x] `BlockAdaLN`：base 表（base pkg 或 precompute）+ 从因子现算的内存 delta，
      在 `real_adaln_assemble` 叠加；**不生成 per-LoRA AdaLN pkg**。`FinalAdaLN`
      （host）同 P0。
- [x] `--lora-qkv-layout` 与 envelope 的冲突检查；无 flag 时 envelope 推断、
      无唯一结论报错；`--lora-inspect` / report。
- [x] per-layer factor blob + pinned staging；BF16/F32 compute；strength=0 短路。
- [x] 单 adapter 的全部 above；多 adapter 先留接口，不阻塞 P0。

### P1

- [ ] GPU decode 路径支持 AdaLN delta overlay；v1 已按计划退回 host assembly。
- [ ] manifest / canonical adapter bundle；CI manifest 接入（layout 声明仍遵守
      envelope-conflict 规则）。
- [ ] standalone target：`context_embedder`、`proj_in` / `audio_proj_in`、
      `time_embedder.linear_1/2`、`proj_out` / `audio_proj_out`。
- [ ] 多 adapter（重复 `--lora`）；per-adapter strength。
- [ ] 可选 `--lora-cache-gib`，在 VRAM 允许时常驻全部因子。
- [ ] `--lora-inspect` 输出 coverage 的机器可读 JSON。
- [x] `run_t2va_sglang.sh` 的 `LORA` / `LORA_STRENGTH`（可选
      `LORA_QKV_LAYOUT` / `LORA_COMPUTE` 透传）。v1 单 adapter。

### P2

- [ ] 缓存/merge AdaLN pkg 功能（独立开关，例如 `--dump-adaln-lora-pkg` /
      `--lora-adaln-pkg`）；定义 merged 表语义、签名（base/adapter/schedule/
      strength）和与 v1 attach 路径的语义差异。
- [ ] 把 LoRA side branch 融进 base GEMM / consumer（`pack_a2a`、`silu_mul`、
      `res_gate`），或扩 gemmstone 的 epilogue；降低 delta 的往返流量。
- [ ] 多 adapter 的累加优化、factor 热替换/服务化；请求级 strength。
- [ ] 离线 merge 工具（明确标注 bf16/cinfba 精度损失），以及带 adapter 签名的
      package。
- [ ] block-diagonal fused QKV 的三分片优化（当前 T1 按一个 rank-384 group 计算）；
      Diffusers q/k/v 共享 A group 的存储/计算优化。
- [ ] pruned H3 / VDN-H3 / H3-World action-conditioning / `to_qkv` fused
      diffusers / ref2va（`transformer_ref`）——先作为 unsupported 报出来，
      不要静默映射。

---

## 9. 开放问题与风险

1. **真实文件的 alpha/dtype 需要用 T1–T4 manifest 确认**。本方案根据 diffusers
   0.43.0 的 H3 loader、其 conversion utils 和 SGLang 的 loader 做了推断，但
   具体某个文件是否只有 metadata alpha、是否含 standalone target，仍以实际
   header 为准。
2. **`transformer_ref`**：diffusers 有第二分区（Ref2VA），本仓库没有它的权重
   也没有 Ref2VA 推理路径；v1 不能把 `transformer_ref.` 的 adapter 加载到
   `transformer` 上，否则会静默出错。Ref2VA 权重、fixture 和 runtime 计划见
   [`TODO_18_ref2va.md`](TODO_18_ref2va.md)；在 Ref2VA 模式下应允许
   `transformer_ref.` component，但必须绑定 Ref2VA base，不能落到 FL2VA
   `transformer`。LineartAnime 的 native DIFFSYNTH_PEFT 文件没有 component，
   P0 可直接验证。
3. **pruned H3 的 AdaLN**：pruned checkpoint 会把 AdaLN 投影压到另一宽度，
   diffusers 需要用 basis/mean 投影 LoRA。本 runtime 没有 pruned 支持，shape
   guard 应该直接报错。
4. **PEFT config 的完整语义**：`alpha_pattern` / `rank_pattern` / `use_rslora` /
   `modules_to_save` / `bias` / `fan_in_fan_out` 等字段需要明确支持或拒绝；
   建议 v1 只支持 `lora_alpha` / `use_rslora`，其余有值就报 unsupported，不能
   静默忽略。
5. **f32 compute 的默认值**：DiffSynth 需要 f32 才能贴近 diffusers，但会显著
   增加 side GEMM 和 factor 上传/显存；建议保留 `auto`，并在日志中打印实际
   compute dtype 和预计/实测开销，由使用者选 `--lora-compute bf16` 换速度。
6. **epilogue 成本**：v1 的 f32 delta 可能让每层增加 10% 以上。先按
   `run_t2va_sglang` 工作流实测；若超出预算，P2 的融合/kernel 扩展是主要手段。
7. **pinned 预算**：现有 base ring 是 4 卡 × 2 × 约 483 MB；LoRA 的双缓冲每卡
   只增加几十 MB，但要和 A2A pinned staging 一起过 memlock 预算。ring 失败时
   的 pageable fallback 会让 f32 factor 上传变慢，需要明确 warning。
8. **plain GEMM 可重复性**：现有 `run_plain` 设了 deterministic，但 LoRA 的
   小 M 形状和不同 alignment 会走不同 kernel。需要按 `gemm_det_test` 的方式
   逐个 shape 做两次运行对比；若不稳，给 LoRA shapes 加固定 kernel override
   token。
9. **`to_qkv` fused diffusers LoRA**：diffusers H3 的 `attn.to_qkv` 只在
   `fuse_projections()` 之后存在，H3 loader 没有把它列为可加载 target；v1 按
   unknown 处理即可，后续若出现真实文件再补。
10. **`model.diffusion_model.` / `base_model.model.` 等 prefix 的具体组合**：
    需要 manifest 覆盖；不要做无限制递归 strip，避免把 `transformer_blocks.`
    或 module 名里的 `model.` 吃掉。
11. **丢失 provenance 的文件**：native fused QKV 若被重新导出、丢失 `.default` /
    adapter slot，shape 和数值都无法恢复原 layout；envelope 会按“native + 无
    slot”唯一推断为 contiguous。按冲突规则，此时显式声明 per-head 也会报
    `layout conflict`，不能纠正；v1 只能拒绝这类信息缺失的文件（P1 manifest 同样
    做冲突检查，不能无条件覆盖）。只有在 envelope 本身不唯一时，flag 才能作为
    消歧输入。
12. **P2 缓存/merge AdaLN pkg 的语义**：v1 的现算 delta 是 runtime attach；后续
    merged pkg 是 fused 语义，二者不会逐位相同。P2 按 merged 表方向实现，需要
    确定 signature（base/adapter/schedule/strength）和多 adapter 策略；如果未来
    需要动态 strength，再考虑 delta 形式的扩展。

---

## 10. 参考

* 附件设计：`h3_lora.md`（本次输入）
* diffusers 0.43.0 H3 LoRA loader：
  `MiniMaxH3LoraLoaderMixin`、`_convert_non_diffusers_minimax_h3_lora_to_diffusers`：
  <https://github.com/huggingface/diffusers/blob/main/src/diffusers/loaders/lora_conversion_utils.py>
  <https://github.com/huggingface/diffusers/blob/main/src/diffusers/loaders/lora_pipeline.py>
* DiffSynth per-head QKV / `.default` 的社区约定验证：
  <https://github.com/unslothai/unsloth/pull/19934>
* SGLang H3 LoRA 格式适配与 PEFT alpha/runtime：
  `sglang/python/sglang/multimodal_gen/runtime/pipelines_core/lora/format_adapter.py`、
  `.../peft_adapter.py`、`.../models/dits/minimax_h3.py`
* FastVideo 社区 H3 LoRA 说明（fused QKV、SwiGLU swap、源码 target 范围）：
  <https://haoailab.com/FastVideo/inference/h3_community_lora>
* 四个公开样例：
  * Comfy-Org: <https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/loras>
  * OxBee: <https://huggingface.co/OxBee/MiniMax-H3-ORB360-CardSpin>
  * DiffSynth: <https://huggingface.co/DiffSynth-Studio/MiniMax-H3-LoRA-LineartAnime>
  * InstantX: <https://huggingface.co/InstantX/MiniMax-H3-Turbo-Lora-Diffusers>
