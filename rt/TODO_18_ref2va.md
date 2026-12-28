# TODO 18 — Ref2VA 支持（reference -> audio-video）

> 日期：2026-12-22（2026-12-25 更新）  
> 状态：**P0 fixture 已生成；runtime 已加载 Ref2VA + LineartAnime LoRA，**
> 1-block/1-step smoke 已通过；package format v2 + variant tag 已实现，
> Ref2VA weight/AdaLN packages 已生成；带 packages 的 1-block/1-step 与
> 50-block/1-step smoke 通过；2026-12-25 04:07 修复 card3 的 PCIe x1 链路后，
> 4-card Ref2VA 1-step 为 38.6 s（旧 140.1 s 是 x1 链路限制）。**full 20-step
> 已完成**：prelude + 20 steps + VAE/audio decode = 823.7 s，20 步每步
> 38.1-38.3 s，输出 `out/ref2va_lineart/` 与 MP4。详见
> [`RESEARCH_a2a_wait.md`](RESEARCH_a2a_wait.md)。  
> 下一步（2026-12-25）：去 fixture 的输入自包含；用户已选 native C++/BF16/
> 多参考/4–15s，P0 为缺失算子+模型并行。见
> [`TODO_20_self_contained_inputs.md`](TODO_20_self_contained_inputs.md)、
> [`RESEARCH_native_input_encoders.md`](RESEARCH_native_input_encoders.md) 与
> [`RESEARCH_native_encoder_budgets.md`](RESEARCH_native_encoder_budgets.md)。  
> 目标：在 `rt/` 的 `--real` 路径上支持 MiniMax-H3 的 Ref2VA 任务，最终能跑
> `MiniMax-H3-LoRA-LineartAnime` + `assets/video_input.mp4` 的线稿上色例子。  
> 首个验收：BF16 Ref2VA transformer + 一个参考视频（无音频参考）+ prompt，
> 90 帧 / 1344x768 / 24 fps / 20 steps，输出视频和音频；LoRA strength=0 与 base
> 逐位一致，strength=1 数值有限并能做 VAE decode。

## 0. 结论先行

0. **进展（2026-12-25）**：
   - 顶层 Diffusers 的 `transformer_ref` 已下载完成：14 shards，约 62 GB，
     638 keys（`transformer`/`transformer_ref` 同构）。原版
     `Ref2VA/transformer` 仍是只有 535-key index（未下载原版），当前走顶层
     Diffusers。
   - 本机 NVIDIA CUDA 可用：RTX 4070 Ti Super 16 GB；另有 4x Arc A750。
   - 已用 diffusers 0.43 的 released Ref2VA blocks 生成
     `out/case-Ref2VA-lineart`：
     - prompt = Qwen3-VL 51 层、NF4 4-bit、`hidden_states[50]`；text_len 4113
       （73 text / 4040 vision），video grid `[4,48,84]`；未启用
       `cap_pixels_per_frame`；
     - reference video = 90 帧 / 1344x768 / 24 fps / 无音频，VAE posterior
       sample seed 42，latent `(1,24,27,48,84)`；
     - target 90 帧 / 20 steps / seed 42；target audio 150 latent；
     - packed：text 4113 + ref visual 27216 + target audio 300 + target video
       27216；`S_real=58845`，runtime pad 到 `S=58880`；
     - `n_cond=27216`、`n_audio=300`、`n_video=54432`；
     - noise 顺序 = reference visual → target video → target audio（diffusers
       released order）；reference noise aug 0.999；
     - 90 帧低于 diffusers 0.43 setup 的 5 s 守卫；LineartAnime README 的
       90 帧/3.75 s 例子优先，已绕过该守卫。
   - runtime 已实际加载 `--model transformer_ref` 的 50 blocks / 638 tensors，
     并加载 LineartAnime LoRA：DIFFSYNTH_PEFT、per-head、f32、259 modules /
     518 tensors、mapped 259、coverage 100%、alpha=fallback。日志确认 case
     `S_real=58845 -> S=58880`，`text 4113 + cond 27216 + audio 300 + video
     54432`；1-block/1-step smoke 已通过（exit 0，step 4.6 s、video VAE 17.7 s、
     audio decode 2.9 s、总计 133.9 s）。
   - full 20-step/50-block 无 package 尝试：prelude 94.1 s 后，step 0 超过 4 min
     仍未完成，已停止（不是 crash）。1-block 的 4.6 s 说明主开销是 50 层每步
     从 host 取数；需要 Ref2VA weight/AdaLN package（并先补 variant tag），
     才能实用。该项已由 TODO_19 完成（见下）。
   - TODO_19 package format v2 / variant tag 已实现；Ref2VA packages 已生成：
     `out/pkg_ref2va_w.cinfba`（26.92 GiB，50 layers / resident 50，payload SHA-256 已记录）
     + `out/pkg_ref2va_a20.cinfba`（0.26 GiB，39 slots × 50 layers）；
     共享 `model_tag=f9c6ccb69583bc6bcfaf53b6136f8f1f`。v1 兼容已删除，旧 v1
     包会被明确拒绝；FL2VA 的 active 包已按 v2 重新生成（TODO_14/TODO_19）。
     带两个 packages + LineartAnime strength=1 的
     1-block/1-step smoke exit 0（prelude 38.9 s、step 3.5 s、总 71.3 s）；
     50-block/1-step 也通过（prelude 29.4 s、step 140.1 s、总计 170.5 s，
     `|v|=1.0281`、`|a_v|=0.8178`）。该 140.1 s 受 card3 的 PCIe x1 Gen3 链路限制；
     2026-12-25 04:07 修复链路后 4-card 1-step 为 **38.6 s**。**full 20-step
     已完成**：20 步每步 38.1-38.3 s，prelude 28.9 s、video decode 17.1 s、
     audio decode 2.8 s，prelude+steps+decode = 823.7 s；输出
     `out/ref2va_lineart/`，MP4
     `out/ref2va_lineart/ref2va_lineart_full20.mp4`，contact sheet
     `out/ref2va_lineart/ref2va_full20_contact.png`，日志
     `out/ref2va_lineart/ref2va_full20.log`。全部 20 步数组与 decode 通过
     shape/dtype/finite 检查，`anchors moved by 0`。详见
     [`RESEARCH_a2a_wait.md`](RESEARCH_a2a_wait.md) 与 TODO_19 §8。
   - 两个 precision caveat：prompt conditioner 是 NF4，不是 BF16；reference
     VAE 是 BF16，不是作者 NF4 管线。本 fixture 是 pre-DiT，尚未与
     DiffSynth/LineartAnime 的最终输出对照。

1. **Ref2VA 是另一个 task-specific checkpoint，不是 FL2VA 的一个开关。** 模型卡明确
   写了 FL2VA 和 Ref2VA 是两个 33B Omni-Transformer checkpoint。顶层
   `/mnt/dache/models/MiniMax-H3/transformer_ref` 已下载 14 shards（约 62 GB）；
   原版 `Ref2VA/transformer` 仍只有 535-key index。当前 runtime 能跑的 `transformer`
   是 FL2VA 权重，**不能直接拿来做 Ref2VA**；Ref2VA 必须用 `transformer_ref`
   （或原版 Ref2VA 权重）。
2. **第一版先做“单个参考视频、无参考音频”的 spike，不要先重写全部 packed layout。**
   对 LineartAnime，packed 顺序是 `text -> reference video rows -> target audio ->
   target video`；当前 runtime 的 `RealCase` 已经支持
   `text -> condition visual rows -> audio -> target video` 这一形状，`n_cond`
   正好可以表示参考视频行，`t_cond=max(t_video, 0.999)` 也和 Ref2VA 视觉条件的
   timestep 一致。先用一个外部生成的 fixture 验证，可能只需很小的 runtime 改动；
   图像/音频/多参考再按 P1 泛化。
3. **P0 的 prompt embeddings 和参考行由外部生成，不在 C++ runtime 里重跑
   Qwen3-VL / VAE encoder。** Qwen3-VL-32B + 两个 VAE encoder 的 C++ 移植不是
   第一版目标。当前用 diffusers 0.43 的 released Ref2VA blocks 生成了
   `out/case-Ref2VA-lineart` fixture；runtime 只消费 prompt embeddings、参考行、
   positions/tags 和目标初始噪声。
4. **LoRA 侧，LineartAnime 是 native DIFFSYNTH_PEFT（rank 32、无 alpha、含
   BlockAdaLN/FinalAdaLN）。** 现有 `h3_lora` 已能解析这种文件；它需要加载到
   Ref2VA base 上。注意 SGLang H3 明确拒绝 AdaLN LoRA（`_reject_adaln_lora`），
   所以 LoRA 的参考实现要用 DiffSynth，不能用 SGLang；本 runtime 的 host AdaLN
   delta 路径反而是优势。
5. **模型变体/package 安全必须先补。** 当前 `RealWeights::model_signature()` 只
   混入 shape/name/shard basename，不混入权重内容；FL2VA 和 Ref2VA 的 config、
   key 集合、shard 名、shape 完全相同，**FL2VA 的 weight package 和 AdaLN
   package 会通过 Ref2VA 的 signature 检查**。Ref2VA 必须显式标注 variant，并让
   package header 记录/校验它。
6. **P1 才做完整的图像/音频/多参考、`n_audio_ref`、0.999/1.0 condition timestep、
   update_mask、`transformer_ref.` LoRA component 和任意用户素材。** P2 再做
   C++/本地 media 与 Qwen3-VL/VAE encoder（或正式的 Python 预处理服务）。

---

## 1. Ref2VA 到底做什么

### 1.1 模型与输入

模型卡：
[`MiniMax-H3/README.md`](../../models/MiniMax-H3/README.md)

- 两个 task-specific checkpoint：`FL2VA`（T2VA/FL2VA/I2VA 等）和 `Ref2VA`。
  Ref2VA 支持 text + reference images/videos/audio；参考输入上限（模型卡）：
  images ≤ 9，videos ≤ 3（每条 2–15 s，总长 ≤ 15 s），audio ≤ 3（2–15 s），
  总数 ≤ 12。
- 模型仍是 33B single-stream Omni-Transformer：50 layers、56 heads、128 head
  dim、hidden 5376、FFN 14336、2 个 token-refiner layer、AdaLN 18*5376。
  Ref2VA 的 transformer 与 FL2VA 同构，但权重是另一份。
- 输入编码分工：
  - 文本 + 参考图像/视频的**语义**由 Qwen3-VL（text_encoder，本地已有 63 GB
    BF16 权重）编码；参考音频在 prompt 里只作为 `<Audio i>` 标签，不进入
    Qwen3-VL 的视觉 token。
  - 参考图像/视频/音频的**生成 token**由 VAE encoder 编码，送入 DiT。
  - DiT 把 text、参考视觉/音频、目标音频、目标视频拼进一个 packed 序列。
- H3 是 CFG-distilled；没有 negative branch。当前 runtime 的 `real` 路径也是
  单分支。
- 官方开源版本使用 full attention；稀疏注意力（VSA-H3）尚未在 runtime 实现。
  `cu_seqlens` 目前只用于 padding/调度；Ref2VA 的多个 reference blocks 如果
  将来走 sparse/cluster，顺序和 stream_layout 会变得重要。

### 1.2 Packed sequence（SGLang 是本仓库的参考实现）

本地 SGLang 源码：
[`packed_sequence.py`](../sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/packed_sequence.py)、
[`packed_tokens.py`](../sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/packed_tokens.py)

`minimax_h3_packed_sequence_ref2va_blocks` 的字段：

| 字段 | 含义 |
|---|---|
| `ref_blocks` | 按请求顺序的 `image` / `audio` / `video` / `video_audio` block；每个带 `latent_t/h/w`、`ref_audio_t` |
| `token_tags` | 1 = text，0 = visual，2 = audio，-1 = padding |
| `img_pos` / `audio_pos` / `text_pos` | 该模态 token 在 packed 序列中的全局行号 |
| `img_position_ids` | 每行的 3D RoPE 坐标 `(t,h,w)`；text 行 `(row_idx,0,0)`，视觉/音频按参考和目标各自的 grid |
| `update_mask` | 视觉行是否被更新；参考视觉行为 false，目标视频行为 true |
| `audio_update_mask` | 音频行是否被更新；参考音频行为 false，目标音频行为 true |
| `cu_seqlens` / `stream_layout` / `video_spans` | padding / sparse / 分块信息；P0 full attention 先只用于校验 |

SGLang 的典型顺序是：

```text
text
[optional keyframes]
for each reference in request order:
    image:   visual rows
    audio:   audio rows
    video:   visual rows
    video_audio: audio rows, then visual rows
target audio rows
target video rows
padding to 128
```

对单个参考视频（无音频）就是：

```text
text -> reference video visual rows -> target audio -> target video
```

这正是当前 runtime 的 `text -> n_cond visual -> n_audio audio -> target video`。

### 1.3 Per-row timestep、condition noise 与 update

SGLang：
[`denoise_loop.py`](../sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py)、
[`condition_noise.py`](../sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/condition_noise.py)、
[`image_noise.py`](../sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/image_noise.py)

| 行 | timestep | 是否更新 |
|---|---|---|
| text / padding / target video | `t_video` | 否 / 否 / 是 |
| visual condition（keyframe、reference image/video） | `max(t_video, 0.999)` | 否 |
| target audio | `t_audio` | 是 |
| reference audio | `max(t_audio, 1.0)` = 1.0 | 否 |

- `MINIMAX_H3_IMGVID_COND_TIMESTEP = 0.999`，`MINIMAX_H3_AUDIO_REF_COND_TIMESTEP = 1.0`。
- **视觉 condition 还有 noise augmentation**：默认 `noise_aug=0.999`，即
  `0.999 * clean + 0.001 * noise`，noise 用请求 seed / SGLang 的固定 RNG 模板。
  参考音频默认 `noise_aug=1.0`，即不混噪声。
- 去噪循环每步把 condition rows 重新固定（`cond_rows`/`audio_ref_rows`），只更新
  target rows；模型输出也会用 `update_mask` / `update_audio_mask` 把 condition
  rows 置零。
- condition rows 的 timestep 不是目标 `t_video`/`t_audio`，所以 AdaLN 的
  `unique_timesteps` 集合最多有 4 个：`t_video`、`t_audio`、`max(t_video,0.999)`、
  1.0（后两者是否有取决于 condition 类型）。
- 参考视觉 rows 是**被 pin 住的 clean/noise-aug 行**；目标行从 seed 噪声开始。
  当前 runtime 已有 `n_cond` pin 视觉行、`t_cond` 可设为
  `max(t_video,anchor_t)` 的机制；`dims.anchor_t` 默认正是 0.999。

### 1.4 Prompt embedding / 参考编码

[`text_encoding.py`](../sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/text_encoding.py) 的 `_encode_ref2va`：

- 按请求顺序给每个 condition 生成 `<Picture i>: ` / `<Audio i>: ` /
  `<Video i>: ` 标签，插入对应视觉 token，再拼用户 prompt；
- 参考图像/视频会真正进入 Qwen3-VL 的 vision encoder（pixel_values /
  pixel_values_videos），因此 **prompt embeddings 取决于参考素材内容**；
- 输出 `positive.hidden_states`、`text_len`、`text_token_tags`；运行时需要的是
  `[text_len, 5120]` 的 bf16 prompt embeddings，`text_len` 包含 Qwen 的视觉 token；
- SGLang 目前只有 text-only 路径的 `MINIMAX_H3_DUMP_PROMPT_EMBEDS` /
  `MINIMAX_H3_PROMPT_EMBEDS_NPZ` 钩子；Ref2VA 的 `_encode_ref2va` 没有对应
  dump 钩子，fixture 生成需要加一个小 hook 或从 `batch.extra` 取。

参考 VAE 编码：
[`reference_encoding.py`](../sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/reference_encoding.py)

- 图像：resize（短边规则、32 对齐）+ VAE encode + normalize + `[1,2,2]` patchify；
- 视频：按 17 帧组、target frame count、VAE encode + normalize + patchify；
- 音频：解码/重采样到 32 kHz stereo，音频 VAE posterior mean encode，normalize，
  channel-major rows；
- 最终都变成 DiT 的视觉/音频行，位置由 packed layout 决定。

### 1.5 LoRA 与 Ref2VA 的关系

- `MiniMax-H3-LoRA-LineartAnime/model.safetensors` 是 Ref2VA 训练出的 LoRA；
  README 使用 `MiniMax-H3-NF4` 的 `minimax-h3-ref2va-nf4.safetensors` 作为 DiT。
- 该文件：DIFFSYNTH_PEFT，per-head QKV，F32，259 modules/518 tensors，全部 rank 32，
  无 per-module alpha、无 metadata；含 50 个 BlockAdaLN + FinalAdaLN。当前
  `h3_lora` 的 fallback 是 `alpha=rank=32`，strength=1 时 scale=1；需要确认作者
  训练是否也按这个约定。
- SGLang H3 有 `_reject_adaln_lora`（[`minimax_h3.py`](../sglang/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py)），
  **不能作为带 AdaLN 的 LineartAnime LoRA 的运行参考**；DiffSynth 可以。SGLang
  只能生成不带 LoRA 的 Ref2VA base fixture。运行时自身的 AdaLN host delta 已支持，
  这一部分和 TODO_17 相同。

---

## 2. 本地现状与阻塞

| 对象 | 状态 |
|---|---|
| `/mnt/dache/models/MiniMax-H3/transformer` | FL2VA 的 Diffusers 权重，14 shards，当前 runtime 可用 |
| `/mnt/dache/models/MiniMax-H3/transformer_ref` | 已下载：14 shards，约 62 GB，638 tensors；当前 runtime 用 `--model` 加载 |
| `/mnt/dache/models/MiniMax-H3/Ref2VA/transformer` | 只有原版 535-key index + config，**没有 shard** |
| `/mnt/dache/models/MiniMax-H3/Ref2VA/model_index.json` | `_minimax_h3.partition=ref2va`，`.tasks=["ref2va"]`，shifts 12/3 |
| `/mnt/dache/models/MiniMax-H3/text_encoder` | 有 63 GB BF16 权重；本 fixture 用 51 层 NF4 量化跑 prompt conditioner |
| `/mnt/dache/models/MiniMax-H3/Ref2VA/video_vae` / `audio_vae` | 只有配置/代码，没有权重；顶层有对应权重 |
| 本机 CUDA | RTX 4070 Ti Super 16 GB，CUDA 可用；另有 4x A750 |
| 参考素材 | `MiniMax-H3-loras/MiniMax-H3-LoRA-LineartAnime/assets/video_input.mp4`：90 帧 / 1344x768 / 24 fps / 3.75 s，无音轨 |
| 当前 runtime | `--model transformer_ref` + LineartAnime LoRA 可加载（50 blocks / 638 tensors，LoRA 259 modules/518 tensors）；Ref2VA fixture 可消费；带 tag 的 Ref2VA weight/AdaLN package 已生成并用于 1-block/1-step smoke；full 20-step/50-block 待跑 |
| 当前 LoRA | `h3_lora` 支持 LineartAnime 的 DIFFSYNTH_PEFT + AdaLN/final；`transformer_ref.` 组件仍拒绝 |

### 2.1 模型变体/package 碰撞

`RealWeights::model_signature()` 原来只混入 dims、shard basename、tensor name /
dtype / shape / nbytes；FL2VA 和 Ref2VA 的 config、key 集、shard 名、shape
完全相同。后果：

- FL2VA 的 26.92 GiB weight package 会通过 Ref2VA 的签名检查，但权重完全错；
- FL2VA 的 49/97-slot AdaLN package 同样会通过，但 AdaLN 表是 FL2VA 的；
- 原来没有 `--model-variant` 或 package 里的 partition 字段。

**2026-12-25 已修复（TODO_19）**：

- `--model-variant auto|fl2va|ref2va`；auto 从 `h3_variant.json` / 父目录
  `model_index.json` 的 `_minimax_h3.partition` / 顶层 Diffusers entry 推断，
  冲突或无法推断时报错；
- `model_signature()` v2 混入 variant；v1 兼容路径已删除；
- package format v2 header 记录 variant、composition、共享 `model_tag` 和每包
  `generation_tag`；sidecar manifest 记录完整来源/recipe；
- v1 包不再解析，load / `--pkg-info` 会报错要求重新生成；FL2VA 的
  `out/pkg_t2va_*` active 包已按 v2 重建。

### 2.2 本机完成/不能完成的部分

- 已完成：本机 CUDA（RTX 4070 Ti Super 16 GB）上用 diffusers 0.43 跑
  Qwen3-VL prompt conditioner、video VAE reference encode、target noise/layout，
  生成 `out/case-Ref2VA-lineart`（版本、shape、顺序见 `reference.json` /
  `README.md`）。
- 已完成：在 A750 runtime 上加载 `transformer_ref` 与 LineartAnime LoRA、
  `S_real=58845` 的 Ref2VA case；生成 v2 Ref2VA weight/AdaLN packages 并完成
  带 packages 的 1-block/1-step 与 50-block/1-step smoke（exit 0）；full 20-step
  仍待跑。
- 未完成：原版 `Ref2VA/transformer` 535-key 权重未下载；C++ Qwen3-VL/VAE
  encoder 仍未实现；prompt conditioner 是 NF4，reference VAE 是 BF16；
  尚未与 DiffSynth 的 NF4 参考输出做最终对照。
- 本机没有 SGLang CUDA 服务；prompt/reference fixture 用 diffusers 0.43，
  不是 SGLang。

---

## 3. 关键判断：单视频参考的 spike

### 3.1 现有 runtime 的机会

当前 `RealCase::load` 从 `token_tags.npy` 推导：

```text
text:   length n_text
cond:   n_cond = audio_start - n_text     // 连续的 visual condition rows
audio:  n_audio = video_start - audio_start
video:  n_video = n_cond + (S_real - video_start)
```

当前 `real_begin_step` / `real_schedule_step` / `real_heads` / `real_main`：

- `n_cond` 行视觉 condition 用 `t_cond=max(t_video,0.999)`；
- condition 视觉行在 scheduler 中被 pin 住，只更新 `[n_cond, n_video)`；
- 音频行目前全部更新；`n_audio` 就是目标音频；
- 目标视频 decode 使用 `n_video-n_cond` 行；
- positions 来自 fixture 的 `position_ids`，`token_tags` 决定 AdaLN tag。

对 **单个参考视频、无参考音频** 的 Ref2VA：

```text
text (tag 1)
reference video visual rows (tag 0, n_cond)
target audio rows (tag 2, n_audio)
target video rows (tag 0, n_video-n_cond)
```

这与当前 runtime 的字段形状、pin 逻辑、`t_cond` 完全对应。`n_cond` 的“条件视觉”
语义从 keyframe 扩展到 reference video 不需要新的 mask；参考行没有音频参考，
`n_audio_ref=0`。因此 P0 的 DiT 侧可能不需要重写 layout。

需要补齐/验证的只有：

1. Ref2VA 权重路径/变体（下面 5.1）；
2. 外部 fixture（prompt embeddings + 参考视频 VAE rows + positions/tags +
   参考行的 noise augmentation + 目标初始噪声）；
3. 参考视频行是否真的被当前 `real_heads`/`real_main` 正确 skip，只输出目标；
4. LineartAnime LoRA 在这个 base 上是否按预期生效；
5. 模型/package 的变体安全；
6. 90 帧 / 参考视频的序列长度、attention/内存/时间。

**结论：先做这个 spike。不要在没有验证前把 packed layout 改成通用 n_audio_ref /
多 block / update_mask 结构。** 如果 spike 失败，先定位是 prompt/reference fixture
的字段问题还是 runtime 的 assumption；不要先重写 attention。

### 3.2 需要 P1 的一般化（不在 P0）

- `n_audio_ref`：参考音频行、target audio 后缀、audio pin、audio ref timestep 1.0；
- `audio_update_mask` / `update_mask` 的完整读取与校验；
- 参考图像、独立音频、`video_audio`（参考视频自带音轨）、多参考、keyframes+refs；
- 多个 reference block 的 packed 顺序和 canonical reorder；
- `position_ids`/`img_pos`/`audio_pos` 的通用映射和 stream_layout；
- 参考视觉/音频 noise augmentation 的精确 RNG（若 fixture 不预混）；
- `transformer_ref.` LoRA component；
- Ref2VA 的 weight/AdaLN package 变体；
- sequence/memory 上限与拒绝策略。

---

## 4. P0 fixture：`case-Ref2VA-lineart`

### 4.1 目标参数

- 参考视频：`assets/video_input.mp4`，90 帧，1344x768，24 fps，3.75 s，无音轨；
- 目标：90 帧，1344x768，24 fps，3.75 s；目标音频生成（32 kHz stereo）；
- 20 steps（使用 shift 12/3 的 Ref2VA schedule；`num_inference_steps=20`）；
- seed 42；prompt 采用 LineartAnime README 的一个示例（例如第一个蓝发女孩的
  详细 prompt；或 “Generate anime videos from line art outlines.”，先固定一个）；
- 无参考图像、无参考音频；即 `ref_blocks = [{"kind":"video", ...}]`，无
  `video_audio`。这样 `n_audio_ref=0`，与当前 runtime 的音频路径一致。
- 目标帧数/参考帧数相同，避免先引入“参考视频帧数 != 目标帧数”的采样差异；
  后续再测不同时长。

### 4.2 建议的 case 文件

```text
case-Ref2VA-lineart/
  spec.json                  # task=ref2va, prompt, target geometry, ref materials, seed, 20 steps
  schedule.npz               # N=20, shifts 12/3; 由 scheduler 生成
  prompt_embeds_bfloat16.npz # [text_len, 5120] bf16; text_len 含 Qwen 的视觉 token
  reference.json             # 请求中的 material list、hash、参考 block 的 latent_t/h/w、n_cond、n_audio_ref
  denoise_steps_.../
    token_tags.npy           # [S_real] int64; 1=text, 0=visual, 2=audio; 不含 padding
    position_ids.npy         # [S_real,3] float64; canonical order
    x_in_0.npy               # [n_video,96] float32; 参考视觉行（post-noise-aug）+ 目标噪声
    a_x_in_0.npy             # [n_audio,32] float32; 目标音频噪声（本 case 无参考音频）
    old_outputs/             # 可选：v/x_out 的参考 dump，用于对比
  README.md
```

字段要求：

- `S_real = n_text + n_cond + n_audio + (n_video - n_cond)`；
- `token_tags` 必须按 canonical order 排列（text、全部 visual condition、全部
  audio、target video）；参考视频行全部在 `n_cond` 的视觉块里；
- `position_ids` 用 SGLang 的 `img_position_ids` 对应行；参考视频的位置不是目标
  视频的位置，需要保留 SGLang 的 t_cursor / 自己的 grid；
- `x_in_0` 的参考视觉行是 **0.999 clean + 0.001 noise** 后的值（或明确标注为
  clean 并要求 runtime 生成噪声），目标视觉行是 seed 的初始噪声；
- `reference.json` 至少记录 `n_cond`、`n_audio_ref`（0）、参考视频
  `latent_t/h/w`、目标 `latent_t/h/w`、参考视频原始帧数/采样方式、RNG/seed；
- prompt embeddings 需要从 Qwen3-VL 的 `_encode_ref2va` 路径导出；当前 SGLang
  只有 text-only 的 dump 钩子，需要为 ref2va 加一个同类 hook，或在 fixture
  generator 中直接调用 `_encode_ref2va` 并保存 `positive`。

### 4.3 参考行与目标行

- 参考视频 VAE rows：SGLang `minimax_h3_encode_reference_video_rows` 的结果；
  90 帧、1344x768、无音频。参考视频的 audio block `ref_audio_t=0`。
- 参考视觉行 timestep 0.999（上表），pin 住；目标行初始噪声。
- 参考视频的行数和位置必须与 `token_tags`/`position_ids` 一致；`n_cond` 就是
  参考视频视觉行数。
- 目标音频行：无参考音频，`n_audio_ref=0`；目标音频 t_audio；当前 runtime 的
  `n_audio` 直接是目标行数。
- 目标视频行：`n_video-n_cond`，在 audio 块之后。
- 第一轮先不做参考图像/参考音频/混合参考；这些在 P1 用单独 case 验证。

### 4.4 怎样生成

推荐两种外部路径，二选一（取决于下载到的 Ref2VA 权重/工具）：

1. **SGLang Ref2VA（原版 `Ref2VA` 权重）**：在 CUDA 机器上跑
   `MiniMaxH3Pipeline`，按 `_encode_ref2va` 得到 prompt embeddings，按
   `minimax_h3_packed_sequence_ref2va_blocks` 得到 tags/positions，按
   `reference_encoding` 得到参考 VAE rows；在 denoise 前/step0 导出
   `x_in_0`/`a_x_in_0`/`prompt_embeds`/tags/positions/masks。需要给 SGLang 加一个
   Ref2VA dump hook（当前 `MINIMAX_H3_DUMP_PROMPT_EMBEDS` 只覆盖 text-only）。
2. **DiffSynth（README 的 `MiniMax-H3-NF4` ref2va-nf4）**：能得到 LineartAnime
   的参考 output；但 LoRA 加载路径在 DiffSynth，且 base 是 NF4。prompt/reference
   fixture 与 runtime 的 BF16 base 可能要在数值上对齐，需要单独确认。

P0 先选一条路径，固定版本/检查点，再把 fixture 冻在 `fixtures/h3/`；不要同时用
SGLang 和 DiffSynth 的 prompt/reference 混合。当前本机没有 CUDA，必须在外部生成。

### 4.5 本地结构 fixture

在本机没有 CUDA 的情况下，可以先用 **随机/占位的 prompt embeddings + 正确
shape/positions/tags/x_in** 做结构测试：用 Ref2VA 权重跑一步，检查
`n_cond`/target mask/AdaLN/attention/输出 shape/LoRA，不要求生成质量。该 fixture
必须标注“synthetic，不是 model reference”，不能用来判断线稿上色效果。

---

## 5. Runtime / CLI 变更

### 5.1 P0（单视频参考 spike + LineartAnime）

#### a) Ref2VA 权重与变体

- 获取 `ref2va` 的 Diffusers transformer（顶层 `transformer_ref`，14 shards，
  与 `transformer` 同构）或原版 `Ref2VA/transformer`（535-key），二选一；当前
  runtime 的 `RealWeights` 走 Diffusers，优先顶层 `transformer_ref`。
- 已实现显式变体：`--model-variant auto|fl2va|ref2va`。auto 从
  `h3_variant.json`、父目录 `model_index.json` 的 `_minimax_h3.partition`、或
  顶层 Diffusers entry（`transformer_ref` / `transformer`）推断；冲突或无法
  推断时报错。默认 `--model /mnt/dache/models/MiniMax-H3/transformer_ref`
  可推断为 ref2va。
- package format v2 已实现（TODO_19）：header 带 variant、composition、
  `model_tag`、`generation_tag`；`model_signature()` 混入 variant；v1 包不再
  读取。FL2VA package 在 Ref2VA 下、Ref2VA package 在 FL2VA 下都会被拒绝。
- `run_ref2va_lineart.sh` 默认 `MODEL_VARIANT=ref2va`；找到
  `out/pkg_ref2va_w.cinfba` / `out/pkg_ref2va_a20.cinfba` 时默认使用，且
  weight/AdaLN 会检查共享 `model_tag`。不再复用 `run_t2va_sglang.sh` 的 FL2VA
  package 路径。

#### b) Case / layout

- **先不改 `RealCase` 的通用字段**。P0 fixture 直接按当前 canonical layout 写：
  text、参考视频视觉行、目标音频、目标视频；`n_cond` 由 token_tags 推导，
  `n_audio_ref=0`。
- `reference.json` 先作为可选校验文件：检查 `n_cond`、参考视频 latent shape、
  target latent shape、reference count；如果与 tags 推导不一致则报错。
- 显式校验“参考视觉行是前缀，目标视频行是后缀”；P0 不接受参考音频/多参考。
- `x_in_0` 直接是参考视觉行（post-noise-aug）+ 目标噪声；`a_x_in_0` 是目标音频
  噪声。`real_schedule_step` 已经 pin 前 `n_cond` 行，reward/目标逻辑不变。
- `real_begin_step` 的 `t_cond = max(t_video, anchor_t=0.999)` 已经对齐 Ref2VA
  视觉条件；`real_adaln_timesteps` 已经包含 t_cond。P0 不需要 1.0 的音频参考
  timestep（没有参考音频）。
- 目标 90 帧 / 参考 90 帧；`n_video`/`n_audio` 来自 fixture；`rows_per_frame`
  沿用当前 1008（1344x768）；VAE decode 取 target 行。
- 待验证：当前 `real_heads` / `real_main` 是否在 `n_cond` 行上产生/使用输出；
  若会写 target 以外的结果，限制到 target suffix。不要改变 target math。

#### c) LoRA

- `LineartAnime` 是 native DIFFSYNTH_PEFT，**没有 `transformer_ref.` 前缀**；
  现有 `h3_lora` 预期能直接解析并应用到 Ref2VA base。P0先用它验证：
  - `--lora` 文件加载后，`--lora-strength 0` 与 base 逐位一致；
  - strength=1 输出有限、无 NaN；
  - AdaLN host delta 使用 Ref2VA base 的 AdaLN 表和 `RealWeights`，不要用
    FL2VA 的 base/adaln package；
  - 注意 alpha fallback：文件无 alpha/metadata，当前按 `alpha=rank=32`；若
    DiffSynth 训练使用的 alpha 不同，需要 sidecar/manifest 修正。
- P0 不要求 `transformer_ref.` LoRA component；如果后续有这种文件，在 5.2 处理。
  当前 `h3_lora` 对 `transformer_ref.` 直接报错，不能静默当 `transformer`。

#### d) 运行脚本

新增/扩展一个 Ref2VA 入口，第一版参数建议：

```bash
cd /mnt/dache/cheapfusers/rt
./build/rt --real --model /mnt/dache/models/MiniMax-H3/transformer_ref \
  --case ../out/case-Ref2VA-lineart \
  --steps-dir ../out/case-Ref2VA-lineart/denoise_steps_0_b50 \
  --resident 50 --blocks 50 --nsteps 20 --step 0 --rollout \
  --lora ../models/MiniMax-H3-loras/MiniMax-H3-LoRA-LineartAnime/model.safetensors \
  --lora-strength 1 --vae-decode --real-out ../out/ref2va_lineart
```

- 不传 `--weight-pkg` / `--adaln-pkg`（P0）；或在 P1 传带 variant 的 Ref2VA
  package。
- 目标/参考/20 steps 由 case 与 CLI 一起固定；不要在脚本里硬编码成 49 steps。
- `--vae-decode` 只 decode 目标行；参考视频行不应进入 VAE。

### 5.2 P1（通用 Ref2VA）

- `RealCase` 增加：
  - `n_audio_ref`、`target_audio_start`、`target_video_start`；
  - `update_mask`/`audio_update_mask` 的读取/校验（或根据 prefix 推导）；
  - `ref_blocks` 元数据；多参考、keyframes+refs；
  - 参考音频行 timestep 1.0、`real_adaln_timesteps` 加 1.0；
  - `real_schedule_step` 的 audio ref pin 与 target audio 更新；
  - target audio/video decode 的 suffix；
  - reference image/audio/`video_audio` 的 x_in rows 和 positions。
- Canonical 顺序方案：
  - 继续采用 text + 全部 visual condition + 全部 audio + target visual；
  - 对有多参考/视频自带音频的 SGLang packed 顺序，在 fixture 生成器里做 token
    重排；所有 token 的 position/tag/update 随行迁移；
  - 因为 full attention + RoPE + tag，理论上对 token 顺序置换不变；必须用
    SGLang 的 stage 输出做一阶验证；未来 sparse/stream_layout 需要回到 SGLang
    原始顺序。
- 参考音频行 `max(t_audio,1.0)`；visual condition 0.999；text 继承 t_video；
  target audio t_audio。当前 `n_cond` 的 t_cond 逻辑可复用，但要把 visual/audio
  条件分开。
- 参考噪声 augmentation：
  - P0 fixture 预混；P1 若要接受“clean”输入，需实现 0.999/1.0 的 noise mix 和
    对应 RNG/seed；否则只接受 post-noise-aug fixture。
- LoRA：
  - 支持 `transformer_ref.` component；按 `--model-variant` 选择允许的 component；
  - FL2VA LoRA 不能套到 Ref2VA；Ref2VA LoRA 不能套到 FL2VA；
  - `h3_lora` 的 report/manifest 里记录 base variant/component；
  - LineartAnime 的 AdaLN/final 仍走 TODO_17 的 host delta。
- Ref2VA package：
  - Ref2VA weight package（26.9 GiB 级）+ Ref2VA AdaLN package（20-step/参考
    schedule）；
  - variant 字段、signature、dump/load 校验；
  - 不要复用 FL2VA 的 `gpu_decode_base`/package 选择逻辑，除非 variant 已确认。
- Reference 顺序/布局：
  - 多图像/视频/音频按请求顺序；
  - `position_ids`/tags/masks 来自 packed layout；
  - 顺序变化必须和 SGLang fixture 同步验证；不要只按 shape 猜。
- Sequence/memory 上限：
  - 参考视频最长 15s、多参考可能极大；P1 先限定一个可支持预算（例如总
    visual tokens / S 上限），超限明确报错；
  - A750 4 卡下测 90+90 帧、参考视频 2–5s；必要时降低 `--resident`、限制
    参考帧数、短 case；不要默认支持 15s 参考 + 15s 目标。
- 输出：target video/audio only；reference rows 不进入 stats/decode；reference
  audio 不 decode。

### 5.3 P2（任意输入 / 编码器 / 性能）

> **2026-12-25：本节的“预处理桥”计划已扩展为
> [TODO_20_self_contained_inputs.md](TODO_20_self_contained_inputs.md)。**
> 新目标不是让 runtime 继续吃预生成 fixture，而是用 raw prompt/reference
> 计算 on-demand input pack；下面是原 spike 阶段的背景，细节以 TODO_20 为准。

- **优先做 Python/SGLang/DiffSynth 预处理桥**：用户给 reference image/video/audio、
  prompt；外部服务/脚本生成 prompt embeddings、reference VAE rows、target noise
  和 fixture；runtime 继续只吃 fixture。这样避免在 C++ 里重写 Qwen3-VL-32B +
  VAE encoder。
- 如果一定要在 C++ runtime 内做：
  - `Qwen3-VL` vision/text encoder（63 GB 权重，32B 级）——独立大工程；
  - 参考图像/视频/音频的 VAE encoder（当前 runtime 只有 decoder）；
  - 参考视频解码/采样、音频重采样/normalize、图像 resize、Qwen vision processor；
  - 其工作量与 Ref2VA DiT 支持不是一个量级，独立 TODO。
- 更长的参考、总时长 15s、混合多参考、2K、VSA-H3 sparse attention、stream_layout
  等放到后续；需要单独压测/内存预算。

---

## 6. 测试与验收

### 6.1 P0 spike（必须做，先于大改）

1. 下载 Ref2VA transformer 权重（顶层 `transformer_ref` 14 shards；或原版
   `Ref2VA/transformer`，若选择原版则 runtime 需另加 native loader）。核对
   index 638/535 keys、总字节、config、模型目录。
2. 生成/准备 `case-Ref2VA-lineart` fixture（外部 CUDA）；至少包含
   `prompt_embeds_vision_bfloat16.npz`、`token_tags.npy`、`position_ids.npy`、
   `x_in_0.npy`、`a_x_in_0.npy`、`reference.json`、`schedule.npz`。
3. 用当前 runtime + `--model transformer_ref` + **不带 FL2VA package** 跑
   `strength=0`/base 1 step：
   - 是否加载/执行；
   - 参考行是否 pin、target 行是否更新；
   - 输出是否有限；
   - 与 SGLang/DiffSynth 的 base stage 对比（至少 x_out/v 的误差/cos）。
4. 加 `LineartAnime` LoRA：
   - strength=0 与 base 逐位；
   - strength=1 有限；
   - 与 DiffSynth（NF4 Ref2VA）对比；SGLang 不能加载 AdaLN LoRA，不能作为
     LoRA 参考；
   - 注意 NF4 vs BF16 base 的数值差异。
5. 20 steps / 90 帧 / VAE decode；输出 1344x768 / 24fps / 带音频；耗时/内存。
6. 如果第 3/4 步失败，记录是 fixture 字段、n_cond/target 语义、positions、
   AdaLN timestep 还是模型/变体问题；**不要先改 layout**。

### 6.2 P1 回归/泛化

- 单元测试 packed layout：image/audio/video/video_audio 顺序、update_mask、
  audio_update_mask、positions、`n_audio_ref`、target suffix；与 SGLang
  `minimax_h3_packed_sequence_ref2va_blocks` 逐字段对比。
- 参考音频：n_audio_ref>0，timestep 1.0，pin/update，target audio 输出；与
  SGLang 1-step 对比。
- 参考图像：单图、多图；参考视频有声/无声；keyframes+refs。
- Canonical reorder 的置换测试：同一 SGLang packed 数据在 runtime canonical 顺序
  与 SGLang 原始顺序下的 target 输出一致（full attention；允许浮点误差）。
- LoRA `transformer_ref.` component 和 FL2VA/Ref2VA 交叉拒绝。
- Ref2VA weight/AdaLN package 的 dump/load、variant 拒绝。
- 回归：现有 T2VA/FL2VA/I2VA case 与 49-step baseline 不变（现有 TODO_17 的
  T1/T3/T4 LoRA 用例也要过）。

### 6.3 Memory/性能

- 记录 S_real、S、n_video、n_audio、参考 tokens、每层时间、attention 时间、
  host/device 内存；4xA750。
- 目标 90+90 帧；参考 2s/3.75s/5s；目标 3.75s/5s。
- 如果 S 超出当前 full-attention 可用范围，再决定是否做 sequence chunk、降低
  `--resident`、限制参考长度，或上 sparse；不要默认 15s 参考可用。
- 参考视频会增加 A2A/attention/VAE 行；当前 5s T2VA case 是 124 帧，
  `S_real=37,736`（37 个 video latent）。90+90 帧的 Ref2VA 预计显著更大，
  必须实测；不要把旧 10s/49-step 的 S=61,039 当成 5s base 的长度。
- **2026-12-25 实测（4xA750，带 Ref2VA packages + LineartAnime strength=1）**：
  `S=58880`、`n_cond=27216`、`n_audio=300`、`n_video=54432`；
  50-block/1-step：prelude 29.4 s、step 140.1 s（card0 2725 ms/layer：
  wait 1370.6、attn 358.2、o-wait 666.2、fetch 54.9、qkv 61.8、ffn 135.8），
  VmRSS 29.8 GiB。**排查后确认高 wait 是 card3 的 PCIe 上游只有 x1 Gen3
  （~0.7 GB/s，其他三卡 ~10 GB/s）造成的 barrier 空转，不是 A2A 的 S 缩放
  问题**；去掉 card3 的 3-card Ref2VA 1-step 降到 52.2 s（4-card 140.1 s），
  T2VA 1-step 从 93.8 s 降到 23.9 s。**2026-12-25 04:07 修复 card3 的链路
  （root port 回到 x16 Gen3）后复测**：copy_bench card3 9.71/10.76 GB/s；
  4-card T2VA 1-step 19.2 s、Ref2VA 1-step **38.6 s**，barrier wait 只有
  2.6/7.1 ms。**full 20-step 已完成**：prelude 28.9 s、20 步每步
  38.1-38.3 s、video decode 17.1 s、audio decode 2.8 s，合计 **823.7 s**
  （wall 04:09:21-04:23:06 = 825 s）；输出 `out/ref2va_lineart/`（20 步数组 +
  `decode_19/`）、MP4 `out/ref2va_lineart/ref2va_lineart_full20.mp4`。详见
  [`RESEARCH_a2a_wait.md`](RESEARCH_a2a_wait.md)。

### 6.4 文档/产物

- `fixtures/h3/case-Ref2VA-lineart/README.md`：素材 hash、checkpoint 版本、SGLang/
  DiffSynth 版本、prompt、seed、目标/参考帧数、fixture 生成命令。
- `TODO_18` 结果回填：实际 S、内存、耗时、误差、是否改 layout、哪些是假设。
- `TODO_17` 的 `transformer_ref.` unsupported 条目改成“Ref2VA 模式支持”；LoRA
  的 AdaLN 组件位置/约束同步更新。

---

## 7. 分阶段 checklist

### P0（Ref2VA spike + Lineart 视频参考）

- [x] 下载 Ref2VA transformer 权重；顶层 `transformer_ref` 14 shards / 62 GB
      已就位（原版 `Ref2VA/transformer` 535-key 仍未下载）。
- [x] 增加 `--model-variant ref2va` / 模型路径校验；日志记录 partition。
- [x] 给 weight/AdaLN package 加 variant/partition 字段 + 版本/拒绝检查；
      v2 header/manifest；v1 兼容已删除（TODO_19）。
- [x] 1-block/1-step smoke with tagged Ref2VA weight+AdaLN packages +
      LineartAnime strength=1（exit 0；prelude 38.9 s、step 3.5 s、总 71.3 s）。
- [x] 50-block/1-step smoke with the same packages（exit 0；prelude 29.4 s、
      step 140.1 s、总 170.5 s；输出有限）。
- [x] card3 PCIe 链路修复后复测：root port x16 Gen3、copy_bench ~10 GB/s；
      4-card T2VA 1-step 19.2 s、Ref2VA 1-step 38.6 s，wait 2.6/7.1 ms。
- [x] full 20-step/50-block：exit 0；prelude+steps+decode = **823.7 s**，
      20 步每步 38.1-38.3 s、video decode 17.1 s、audio decode 2.8 s；
      输出 `out/ref2va_lineart/` + MP4，全部 step 数组/decode 通过
      shape/dtype/finite 检查，`anchors moved by 0`。见
      [`RESEARCH_a2a_wait.md`](RESEARCH_a2a_wait.md)。
- [x] 生成 `case-Ref2VA-lineart`（90+90 帧、20 steps、无参考音频；
      `S_real=58845`，`n_cond=27216`，`n_audio=300`，`n_video=54432`）。
- [x] Spike 当前 `n_cond`/`t_cond`/pin/target decode；只输出 target
      （1-block/1-step smoke exit 0，输出有限，VAE decode 90 帧/3.75 s）。
- [ ] 验证 base Ref2VA 一步/20 步；与 SGLang/DiffSynth base 对比。
- [ ] 加载 LineartAnime LoRA；strength=0/1；AdaLN host delta；与 DiffSynth
      参考对比。
- [ ] VAE decode 目标 90 帧；音频；记录性能/内存。
- [ ] 若 spike 通过，更新 TODO_17/18 文档。

### P1（通用 Ref2VA / 多参考）

- [ ] `n_audio_ref` / audio pin / audio ref timestep 1.0 / audio_update_mask。
- [ ] update_mask 读取；target suffix；多参考/图像/音频/`video_audio`。
- [ ] canonical reorder + positions/tags/update 的置换测试。
- [ ] 参考 visual noise augmentation（0.999）与 RNG/seed 契约。
- [ ] `transformer_ref.` LoRA component；FL2VA/Ref2VA 交叉拒绝。
- [x] Ref2VA weight/AdaLN package + variant
      （`out/pkg_ref2va_w.cinfba`、`out/pkg_ref2va_a20.cinfba`）。
- [ ] sequence/memory 预算、拒绝策略、多参考上限。
- [ ] 回归 T2VA/FL2VA/I2VA + TODO_17 LoRA。

### P2（编码器/任意输入/性能）

> 具体任务/验收/风险见
> [TODO_20_self_contained_inputs.md](TODO_20_self_contained_inputs.md)。

- [ ] Python/SGLang/DiffSynth 预处理桥或 C++ Qwen3-VL/VAE encoder（TODO_20 P0–P3）。
- [ ] 参考图/视频/音频解码、resize、normalize、VAE encode、Qwen vision。
- [ ] 15s/多参考/2K 等上限、sparse attention/VSA-H3、stream_layout。
- [ ] 生产级脚本/服务、错误报告、缓存。

---

## 8. 风险与开放问题

1. **Ref2VA 权重来源**：顶层 Diffusers `transformer_ref` vs 原版
   `Ref2VA/transformer`；两者都缺。运行时优先 Diffusers；fixture 生成工具可能需要
   原版。是否需要下载两份 66GB？能否让外部工具统一用顶层 Diffusers？需要在下载前
   决定。
2. **fixture 生成环境**：本机无 CUDA；Qwen3-VL/VAE encoder/DiffSynth 需要在外部
   跑；需要确定由谁生成、版本固定、如何传回。
3. **base 选择**：LineartAnime README 用 NF4 Ref2VA；runtime 用 BF16 Ref2VA。
   LoRA 是否能直接迁移、输出差异多大，需要和 DiffSynth 对照。
4. **90 vs 124 帧**：LineartAnime README 目标 90 帧/3.75s，当前 T2VA 5s case 是
   124 帧；模型卡写 4–15s。需要确认 Ref2VA pipeline 对 90 帧的 target 是否完全
   等价；也许官方线稿例子实际应使用 124 帧或 5s。
5. **`configuration.json` 的 task=text-to-video-synthesis** 与 README 的 Ref2VA
   用法不一致；需要确认 LoRA 到底训练在哪个 base/task 上。
6. **参考视觉 noise augmentation**：0.999 混 0.001 noise 的确切 RNG/模板；fixture
   预混还是 runtime 复现；如果 runtime 复现，需要与 SGLang 的 CPU generator 对齐。
7. **canonical reorder**：P0 单视频参考顺序与 SGLang 一致；P1 视频自带音频时
   SGLang 顺序与当前 runtime 的 audio/video 顺序不同，需要验证 full attention
   的置换不变性，且未来 sparse 需要恢复原始顺序。
8. **AdaLN 条件 timestep**：视觉 0.999 与音频 1.0 必须进入 `real_adaln_timesteps`
   和 AdaLN package schedule；当前 runtime 只有 t_cond（0.999），没有 audio ref
   1.0。
9. **package 签名碰撞（已解决，TODO_19）**：原 FL2VA/Ref2VA 同构同签名；
   v2 已加入 variant/composition/model_tag/generation_tag；v1 已退役，旧 FL2VA
   active 包已按 v2 重建；交叉使用会 exit 2。多 LoRA/多混合的 recipe 标记规则在
   TODO_19 §7，当前 runtime 只接受 `composition=base`。
10. **LoRA component**：LineartAnime native 无 prefix，P0 可能直接工作；
    Diffusers Ref2VA LoRA 可能带 `transformer_ref.`，当前 parser 拒绝。
11. **SGLang 不支持 AdaLN LoRA**：LoRA 参考必须用 DiffSynth 或本 runtime；
    SGLang 只能生成 base fixture。
12. **内存/时间**：参考视频 + target 的 S 大于现有 T2VA；full attention 可能不够
    快或不够内存。先测 90+90，再决定是否支持 5s/15s 参考与 2K/稀疏。
13. **Qwen3-VL 的 prompt 文本/vision 输出**：`text_len` 会随参考视频帧数变化，
    prompt embeddings 不能复用 T2VA 的；必须由 external encoder 生成。
14. **参考音频/图像**：P0 不支持；音频参考行 1.0 的 AdaLN 和 update mask 需要
    先在 P1 验证。
15. **模型目录中的 `Ref2VA` / `transformer_ref` / `FL2VA` 三种路径**：文档和脚本
    要明确 runtime 用哪一个；不要让用户误以为 `transformer_ref` 是 FL2VA 的
    refiner。

---

## 9. 参考（本地代码/文件）

- 模型卡：[`README.md`](../../models/MiniMax-H3/README.md)（Ref2VA 输入限制、两部分
  checkpoint、Task 表）。
- 原版 Ref2VA index/partition：
  `models/MiniMax-H3/Ref2VA/model_index.json`、`Ref2VA/transformer/*`。
- SGLang packed layout：
  [`packed_sequence.py`](../sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/packed_sequence.py)
  （`minimax_h3_packed_sequence_ref2va_blocks`，约 296 起）。
- SGLang reference encoding：
  [`reference_encoding.py`](../sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/reference_encoding.py)
  （image/video/audio reference；约 395/731 起）。
- SGLang timestep/denoise：
  [`denoise_loop.py`](../sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py)
  （0.999/1.0 常量、`prepare_timestep_plan`、`minimax_h3_denoise_loop`）。
- SGLang condition noise：
  [`condition_noise.py`](../sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/condition_noise.py)、
  [`image_noise.py`](../sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/image_noise.py)。
- SGLang prompt/Ref2VA presentation：
  [`text_encoding.py`](../sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/text_encoding.py)
  （`_encode_ref2va`）。
- SGLang model：
  [`minimax_h3.py`](../sglang/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py)
  （forward、update_mask、`_reject_adaln_lora`）。
- SGLang variant selection：
  [`minimax_h3_pipeline.py`](../sglang/python/sglang/multimodal_gen/runtime/pipelines/minimax_h3_pipeline.py)
  （`Ref2VA`、dual variant）。
- 现有 fixture builder：
  [`fixtures/h3/build_fixtures.py`](../fixtures/h3/build_fixtures.py)（目前只覆盖
  T2VA/I2VA；Ref2VA 需要 prompt/reference 的真实编码，不能只用 shape 推导）。
- LoRA 方案与实现：
  [`TODO_17_h3_lora.md`](TODO_17_h3_lora.md)、[`h3_lora.cpp`](src/h3_lora.cpp)。
- LineartAnime：
  [`README.md`](../../models/MiniMax-H3-loras/MiniMax-H3-LoRA-LineartAnime/README.md)、
  `assets/video_input.mp4`（90 帧/1344x768/24fps/3.75s/无音轨）。
