# TODO 20 — 去 fixture：自包含输入（prompt + reference image/video/audio）

> **最新状态（2026-12-28）：** multi-reference/参考音频 packed layout、per-row
> condition timestep、target geometry、schedule/RNG、input pack、runtime multi-ref
> 均已完成；4-reference full20 已通过（1783.5s，20/20 步 `anchors moved by 0`，
> 输出 [out/multi_ref_full20/](../out/multi_ref_full20/README.md)；这是用官方
> I2VA keyframe + LineartAnime assets 拼的合成 multi-ref 请求，不是官方单一示例）。
> **2026-12-27 本轮完成：** VAE decoder 空间 tile 泛化（按 diffusers
> `_split_tiles(axis, 256, 64)` 由 target latent 几何派生，每轴 ≥256 px；
> `vae_m4_test` 可用 `VAE_LAT_H/W` 指定其它几何）；media-pack 的
> fl2va/i2va keyframe（0/-1/[0,-1] 锚点、首帧 target canvas stretch、尾帧
> cover-crop、keyframe 条件行与噪声顺序）和 `target.aspect_ratio="auto"`
> （fl2va 取首 keyframe 的显示比例；t2va/ref2va 用 16:9 policy default）；
> `h3_layout_test` 新增两个 diffusers fl2va golden，`media_pack_compare.py`
> 新增 fl2va auto/t2va auto 检查。官方 I2VA keyframe 请求经 media pack +
> encode phase 跑通：target 1344×768/192 帧，61,039 rows，tags/positions 与
> diffusers fl2va builder 及 `fixtures/h3/case-I2VA` 逐位相同；VAE decoder
> 旧 48×84 输出与改前逐位相同，另以 96×42 latent（8×4 tiles）验证
> 1536×672 空间解码形状。该轮结束时未完成（后续 2026-12-28 已补）：5s/124
> full real；T2VA/I2VA/FL2VA full real 回归；单参考 input pack 的 full20
> 数值回归；官方 limits；15s target。详见 [INPUT_PACK.md](INPUT_PACK.md) 与顶部
> 2026-12-27/28 更新。
>
> **2026-12-28 本轮完成：** ref2va hybrid keyframe（media-pack/input-pack/
> layout/noise：keyframe 条件行排在 text 后、reference 前，target origin 在
> reference clock 之后；ref2va keyframe-only 明确拒绝、应使用 fl2va；SGLang
> hybrid layout golden、1 keyframe + 1 image reference pack 49,242 rows 的
> layout/noise 对拍通过；hybrid full20 618.4s，20/20 步 `anchors moved by 0`）。
> full real 回归：T2VA SGLang 5s/124 49 步与旧 baseline（含 video/audio decode）
> 逐位相同；I2VA/FL2VA 8s 49 步 + decode 完成（旧 `rt_ladder49_p3_rne` 是
> step-local 校验 ladder，不是 rollout；当前 step48 从 fixture 输入复算的
> x_out relL2 vs CUDA 0.003217 与旧表一致；当前 P=3/P=4 rollout 逐位一致）；
> T2VA 官方 10s 49 步 +
> decode 完成（首次 audio decode 暴露固定 320-latent stage buffer，已改为按
> target latents 分配；405/603 latents 验证，8s 参考仍 119.72 dB）；media-pack
> T2VA 5s/124、I2VA 8s、FL2VA first+last 5s/124 的 49 步 full real 也完成
> （FL2VA 1176.2s，2 keyframes）。**2026-12-28 后续：** media-pack
> T2VA/FL2VA 的 audio RNG canonical 已定为 SGLang：T2VA/FL2VA 的每个视觉
> condition、target video、target audio 各用独立 generator seeded with request
> seed（condition 用 target_latent_t + n_cond frames 的 dependent-noise window）；
> ref2va 保持 diffusers 共享顺序；T2VA 5s media-pack target video/audio noise
> 现与 SGLang fixture 逐位相同；新增 `--noise-policy auto|diffusers|sglang`
> 运行时/测试/参考工具开关（默认 auto 保持 task 规则；diffusers-style /
> sglang-canonical 别名），运行时 step0 与既有两种保存输出逐位一致；canonical noise 下三个 media-pack full real 已重跑
> （T2VA 1024.1s、I2VA 1905.4s、FL2VA first+last 1161.8s）；单参考 input pack full20 数值回归已完成
> （fixture-equivalent pack 与旧 `out/ref2va_lineart` 20 步数组+decode 逐位
> 相同；media-pack 自身输入差异另记）；15s target 已从 1-step capacity probe
> 扩到完整 49 步 full real + video/audio decode（362 frames, T=107, audio T=603,
> S=109,696, 4595.6 s, cache budget 0）。**15 s 复跑排查：** 1-step `|v|` 不一致；
> 根因是 `CardRun::real_init` 里 `idc/ids/zeros` 在 `submit_wait` 前被销毁（与已记录
> 的 async-DMA staging lifetime bug 同类），导致 idrope/ref_idx H2D 读到 recycled
> heap；文本 refiner 的 `qk_norm_rope` 产生不确定 row0 QKV，进而传播到 target/audio，
> 偶尔 NaN。修法：staging vector 提到函数作用域保持到 `submit_wait`；修复后两次
> 独立 1-step 15s 的 `v_0/x_out_0/a_v_0/a_x_out_0` 逐位相同；修复后 49 步 full
> real 也重跑完成（prelude 7.3s, step 92.4s, video decode 51.6s, audio decode
> 3.3s, total 4592.2s, 49/49 anchors, step0 与 1-step 逐位相同；pre-fix
> 4595.6s 的 `out/t2va15s_full_real_20261228` 仅保留作历史对比，最终 decode 与
> 修复版 video PSNR 19.00dB）。剩余：官方 limits（等加卡）；15s target 的最终
> 性能方案。
>
> **注意：** 带参考音频的 pack 需要按 schedule 手动 `--dump-adaln-pkg` 生成包含
> `1.0` 的 40-slot AdaLN package（现有 `out/pkg_ref2va_a20.cinfba` 39 slots 不含
> 该槽）。full20 使用的手动 package 在
> `out/gemm_repro_ffn_105k/pkg_adaln_multiref.cinfba`。

> 日期：2026-12-25（2026-12-28 更新）  
> 相关：[TODO_18_ref2va.md](TODO_18_ref2va.md) §5.3/P2（原预处理桥计划）、
> [TODO_19_package_generation_tags.md](TODO_19_package_generation_tags.md)（v2 package/variant）、
> [RESEARCH_native_input_encoders.md](RESEARCH_native_input_encoders.md)（native 算子/并行调研）、
> [RESEARCH_native_encoder_budgets.md](RESEARCH_native_encoder_budgets.md)（A/B 预算、4–15s 容量报告）、
> [RESEARCH_vision_temporal_dp.md](RESEARCH_vision_temporal_dp.md)（vision t-slice/算子分析）  
> 状态：**2026-12-25 决策已定：native C++ + `rt` 单可执行文件；默认精度 BF16；
> 多图/视频/参考音频；target 4–15s；P0 做缺失算子 + 模型并行。**  
> 追加决策：接受 streaming；权重可用 cinfba；多参考/音频 runtime layout 放 P1；
> FFmpeg 不链接、脚本预处理。  
> **2026-12-25 v1 决策（最终）：所有 workload 使用 A+tDP = text A（Ulysses）+
> vision temporal DP（tDP）；支持 P=2–8。** text A 权重/embedding replicated，text
> token 序列切分、QKV/O host A2A、**无 text all-reduce**；vision 不切 heads、按
> temporal patch 平面调度，每卡完整 tower、无 vision TP/A2A/all-reduce，只有最终
> feature gather；VAE encoder 第一版全 FP32，video encoder 用 oneDNN 3D convolution
> 直接算；第一版不支持“15s target + 15s reference”；后续 TODO 加卡 + latent 常驻
> cinfba（§12）。**  
> **2026-12-25 最终决定所有 workload 使用 A+tDP；text/vision tower 已实现（见
> [QWEN3VL.md](QWEN3VL.md)），DiT/VAE/phase 集成待接入。** vision B、text B
> 保留为历史/对照。预算见
> [RESEARCH_native_encoder_budgets.md](RESEARCH_native_encoder_budgets.md) §4.15。  
> **Step-1 实测**：text A A2A W1/W2 225/1,182 ms，vision gather 22.7/131.6 ms；
> **A+tDP W1≈5.45 s、W2≈12.32 s**（270 TFLOPS、9 GB/s 权重、实测 A2A/gather）。
> 历史 tDP W1 3.81 s 更快，但最终统一 A+tDP（预算报告 §4.13–§4.15）。**  
> **决策已冻结**：A+tDP 作为基线；text A A2A/GQA 布局、padding、vision tower 实现与调度等后续细节按实现自然确定，不再作为决策点。  
> **2026-12-25 实现状态（text/vision tower）**：text A（P=1–4 硬件验证，P=5–8
> 代码路径）和 vision tDP（W1 t=4、15s t=15、P=4 验证；synthetic 与 actual Ref2VA）
> 已在 C++/BF16 实现并通过 BF16 对拍，见 [QWEN3VL.md](QWEN3VL.md)。剩余：P=8
> 24-plane W2、VAE encoders、phase 集成、raw tokenizer/media/多参考/音频前端。  
> **2026-12-26 更新（cinfba escape 权重包）**：所有 text/vision GEMM 权重已切到
> `out/qwen3vl_w.cinfba`（cinfba scheme-B 12-bit + **escape sidecar**，format v4，
> 36.64 GiB，45.00M escaped records / 0.671 GiB sidecar，12.2237 bpw；50 text
> layers + vision + embedding；bias/norm/pos 仍 BF16）。escape 无损，text tower 恢复
> 到 BF16 权重水平：T2VA 0.41%、I2VA 0.90%、Ref2VA 2.54%（全部 tight；旧 clamp
> 包为 0.50% / 15.98% / 5.85%）。vision pooler image/synthetic video/15s/actual
> Ref2VA 5.15-5.93%/5.35%/5.16%/10.45%（image 为跨进程范围，within-process
> repeat bit-exact；ordered list + LayerNorm 输入 barrier + gemm_bf16 输出 barrier 后 5.457%（两进程一致）；BF16
> 5.3%/5.4%/5.4%/10.3%）。escape GEMM 权重精确：native
> qkv real dims 与旧 expanded BF16 qkv 0 worddiff；唯一 plain-auto worddiff 是
> vision fc2 的 gemmstone-vs-JIT-Xe 实现差异（46/54 words），但把 fc2 换成
> plain BF16 后 image 不变（5.457% both），K pad 4352/4608 也已回退。跨进程
> 首个不同算子是 **vision LayerNorm**：patch GEMM + in-place pos add 后读 x
> 的 stale-cache，不是 LayerNorm 算术。regular command list 还需加
> `ZE_COMMAND_LIST_FLAG_IN_ORDER`；在 LayerNorm 前对 x 加 memory range
> barrier 后，n1/qkv1/qk1/a1/m1/l1/n2/qkv2/qk2/a2 bit-identical；再给每个
> gemm_bf16 输出加 barrier（k_bias 前/后）后 image 5.457% both（两进程
> bit-identical）。multi-task video repeat 仍非 bit-exact。image 5.3 vs 5.46
> 的差异是 LayerNorm 输入 stale-cache
> + 新 rope72（旧 rope 9.8e-4 vs 新 7.6e-6，新更准），不是 cinfba
> 权重/GEMM。end-to-end 仍被 massive
> activation 放大、非单调（image P=4 59-77%、P=1 46-70%、Ref2VA 56-62%；BF16
> 路径 36-41%/21.8%/45-57%；HF eager vision 基线 37-39%）；tower 测试才是
> 精度判据。vision qkv 改用原始 [3456][1152] + 新 `qwen_vision_rope72_bf16`，
> 避免 expanded zero padding 全部 escape。见 [QWEN3VL.md](QWEN3VL.md)。  

> **2026-12-26 更新（vision GEMM bias epilogue + LayerNorm barrier）**：vision
> GEMM 改用 cinfba gemmstone 自身 oneDNN `binary_add` post-op 加 bias（`Gemm::run(...,
> bias_dev)`），删除独立 `qwen_add_bias_bf16` pass（kernel 仅留
> `qwen_ops_test`）。`qwen3vl_cinfba_test` 扩到 11 shapes × inside/escape ×
> bias/no-bias（44）。之前 image/video repeat 的 ~1e-4 spread 不是 §16.9 的
> oneDNN packed-panel/IN_ORDER 根因，而是 `qwen_layer_norm_bf16` 和
> `vae_layer_norm` 同类的“两次归约复用 red[] 少 barrier”（VAE §14.3/§16.9.8(a)）；
> 加 barrier 后 image/synthetic video repeat 跨进程逐位相同，15s/Ref2VA repeat 也 bit-exact，image P=1=P=4，
> multi-task video repeat 也 bit-exact。A/B 旧独立 bias 路径（已含 LayerNorm fix）：
> tower image 5.32% vs 5.46%，synthetic video 5.33% vs 5.35%，15s 5.38% vs
> 5.18%，actual Ref2VA 10.32% vs 10.45%；end-to-end image P=4=P=1 27.82% vs
> 77.17%，Ref2VA 47.63% vs 62.94%。　逐算子对拍（HF CUDA hooks vs native
> `RT_QWEN_VISION_DEBUG`，`tools/qwen3vl_vis_accum.py`）：image l1→l8→l16→l27
> = 0.38/1.82/3.14/7.53%（pooler 5.32%），Ref2VA = 0.40/2.47/6.41/14.25%
> （pooler 10.32%）；L10/L27 的 maxabs 跳变对应 massive activation；L27 内
> GELU 7.50→m 7.61（image）/ 14.19→14.42（Ref2VA）放大最明显，GEMM 本身常降
> 误差。FP32 CUDA 参考：HF BF16 vs FP32 pooler image 5.93%/Ref2VA 10.94%，
> native BF16 vs FP32 6.29%/11.59%（native 只比 HF 自身 BF16 误差多
> 0.36/0.65pp）。单层注入：HF l9→A750 L10 error image 0.172%/Ref2VA 0.160%，
> HF l26→A750 L27 0.224%/0.174%（全塔同层 2.95/6.51% 与 7.53/14.25%）⇒
> L10/L27 的 jump 是上游输入累计被 massive activation 放大，不是该层自身误差。
> 见 [QWEN3VL.md](QWEN3VL.md) §5.1/§6/§6.1–§6.3/§7。  

> **2026-12-27 P1 前端进度**：native Qwen2 BPE tokenizer、H3 presentation、
> Qwen3-VL mRoPE positions 和 Qwen3VL processor 的 BF16 normalize / 2fps 采样 /
> temporal pad / Qwen patch 顺序 / grid 已实现为 `rt/src/h3_{tokenizer,presentation,processor}.*`，
> 与 HF 参考逐位对拍（T2VA/I2VA/Ref2VA 的 ids/positions/mm/visual_pos；Ref2VA
> 90×768×1344 → `[4,48,84]` 的 BF16 pixels）；见 [H3_FRONTEND.md](H3_FRONTEND.md)。
> 2026-12-27 后续：FFmpeg media front-end + `--media-pack` 已接入
> （`rt/tools/h3_preprocess.py` + `src/h3_media_pack.cpp`，见 [MEDIA_PACK.md](MEDIA_PACK.md)）；
> Ref2VA media pack 的 Qwen `prompt_embeds` 与固定 P0 输出逐位相同，video/audio
> VAE 与 P0 参考一致。当时剩余 P1：multi-reference/audio packed layout、condition
> timestep、target 几何/schedule/RNG、VAE decode skip/gen、i2va/fl2va keyframe、
> raw request → DiT → decode；media 预处理与 HF 的逐位对齐仍是可选项。
>
> **2026-12-27 P1 本轮完成（layout/timestep/target/schedule/RNG/input pack）：**
> `src/h3_layout.cpp` 原生实现 multi-reference/参考音频 packed layout、token
> tags、fp64 mRoPE positions、video/audio modality runs/indices；`src/h3_input_pack.*`
> 读写 `minimax_h3.input_pack/v1`（text tags/prompt、按 request 顺序的多 reference
> clean latent/audio rows、target geometry、sampling）。`h3_layout_test` 对
> Ref2VA fixture 的 token_tags/positions/schedule/condition+target noise 逐位通过，
> 并对两个 diffusers `build_ref2va_packed_sequence` 多参考 case（image + audio +
> video+audio + silent video）的 tags/positions/indices 逐位通过；
> `h3_input_pack_test` 从 encode phase 生成的 pack 重建 layout/schedule/target
> noise 并与 Ref2VA fixture 逐位通过。`RealCase` 的 `video_runs`/`audio_runs`、
> per-row timestep、reference audio pin、pack rollout 和 decode target 起始行都已
> 改为显式映射；Ref2VA media pack 的 1-block DiT step 通过（anchors moved 0）。
> 多参考 pack（image + 独立 audio + video+audio + silent video）的 all/target
> video/audio noise hashes 与 torch reference 逐位相同；参考音频条件槽需要按
> pack schedule 重新生成 AdaLN package（现有 39-slot `pkg_ref2va_a20` 不含
> 参考音频的 1.0；已从该 pack dump 出 40-slot 0.27 GiB package 验证）。
> 多参考 2-step DiT + decode 已跑通（step 1 有 4 个 distinct timesteps，AdaLN 表
> 容量扩到 12 slots，两 step anchors moved 0，video/audio decode 通过）。
> 原先其余待做项（VAE decoder 空间 tile、i2va/fl2va keyframe、
> `target.aspect_ratio="auto"`）已在 2026-12-27 完成。full 20-step DiT + decode
> 已完成（2026-12-27）：此前跑到 step 3 的异常实际是 **card0 故障**；重启后
> step 0 从 217.6s 恢复为 86.7s（FFN 1624.8→172.5ms/layer，attention
> 1327.3→1176.7ms/layer），`|v|/|a_v|` 与坏卡期间相同。full 20-step 总
> **1783.5s**（prelude 30.7s + 20×86.4–86.7s + video/audio decode 18.1/2.8s），
> 20/20 步 `anchors moved by 0`；输出在 `out/multi_ref_full20/`。复现包
> `out/gemm_repro_ffn_105k/` 已标注为坏卡期间历史记录。

> A/B 预算与容量报告已完成，见上。  
> 下方 §0/§5 的 Python sidecar 方案保留作历史/备选，不再是当前推荐；新 P0
> 调研与清单见 [RESEARCH_native_input_encoders.md](RESEARCH_native_input_encoders.md) 与
> [RESEARCH_native_encoder_budgets.md](RESEARCH_native_encoder_budgets.md)。  
> 目标：用户给 `prompt` + reference image/video/audio + target spec，系统自己计算
> prompt embeddings、reference VAE rows、packed layout、schedule 和初始 noise；
> 正常生成不再依赖 `out/case-*` / `fixtures/h3/case-*` 里预生成的 fixture。  
> 非目标（v1）：H3-Context-IR（官方 hosted，未开源）、H3-Regenerate-2K、
> LoRA 训练；v1 不支持 15s target + 15s reference（15s target 单独已实测可跑；
> 见预算报告 §5；未来见 §12）。  
> 测试用 golden fixture 仍然保留；它们只用于回归，不再作为正常输入路径。

## 0. 结论摘要

> **2026-12-27 更新：** 下面 §0 是 2026-12-25 的现状；multi-reference/参考音频/
> layout/schedule/RNG/input pack 已在 2026-12-27 完成，当前状态见顶部更新和 §2.1。

1. **这件事已经做了一半，不是从零开始。** 本机已有：
   - T2VA 文本条件：Qwen3-VL 在 Arc A750 上流式计算（BF16，`stream_text_encoder.py` /
     `stream_resume.py`）；
   - I2VA/FL2VA 图像条件：Qwen3-VL vision tower + 50 层 decoder 在 A750 上的
     chunked 流式计算（BF16，`stream_vision_chunk.py`）；
   - Ref2VA 参考视频条件：在 RTX 4070 Ti SUPER 上用 diffusers 0.43 的
     Ref2VA presentation + Qwen3-VL 51 层 NF4 4-bit（`build_ref2va_prompt.py`），
     以及参考视频 VAE encode、layout/schedule/noise（`build_ref2va_case.py`）。
2. **真正的缺口**是：
   - Ref2VA 的视频 vision（当前只有 CUDA NF4 路径，未在 XPU 上验证）
     和参考视频 VAE encode 还没有做成可复用、可参数化的输入路径；
   - 现有 `build_ref2va_*` 只服务 `case-Ref2VA-lineart`，不是通用 request；
   - runtime 仍然从 `prompt_embeds_*.npz`、`token_tags.npy`、`position_ids.npy`、
     `schedule.npz`、`x_in_0.npy`/`a_x_in_0.npy` 读输入；
   - runtime 的 layout 只支持一个连续 visual condition block + target audio +
     target video，不支持多 reference block 或 reference audio。
3. **推荐先做 P0（最短路）**：把现有两个 Ref2VA builder 重构成一个
   `h3_preprocess.py`，吃 raw prompt / reference media / target spec，输出一个
   **input pack**；runtime 新增 `--input-pack`（或等价参数），生产路径不再读
   `out/case-*`。先固定当前单参考视频、无参考音频、90 帧的 Ref2VA 场景，
   与现有 20-step 输出做回归。这个阶段仍可以使用 Python + CUDA 4070 Ti，
   不要求先把 Qwen3-VL 移植到 C++。
4. 然后 P1 做单参考图/视频、T2VA/FL2VA/I2VA 和通用 target 几何；P2 做
   多参考/参考音频和官方 limits；P3 再讨论把 Qwen3-VL/vision 原生移植到
   C++/XPU，或固定为独立的 Python/SGLang 预处理服务。
5. **需要拍板的 4 件事**见 §7：sidecar 是否可以；NF4 还是 BF16/官方精度；
   首期是否只做单参考视频；90 帧 3.75s 与官方 4–15s 的关系。

## 1. 本文说的“去 fixture”是什么意思

三种东西要分开：

| 名称 | 含义 | 本文态度 |
|---|---|---|
| **pre-generated fixture** | 为某个固定 case 预先算好、提交/存放在 `fixtures/h3/` 或 `out/case-*` 的输入 | **要去掉**（正常路径不再依赖） |
| **input pack** | 每次 request 按需生成、带有本 request 元数据的输入包；可以是临时目录/共享内存 | 允许；可以保留在输出旁以便复现 |
| **golden fixture** | 为了回归测试而冻结的参考输入/输出 | **保留**；不参与正常生成 |

不要求“连 Python 都不能用”；P0 可以保留 Python 预处理，只要求正常路径
**不读预生成的 fixture 文件**。若要求“所有编码器最终都在 C++/XPU 内”，
那是 P3 的目标，工作量与 P0 不是一个量级。

## 2. 现状

### 2.1 runtime 实际从 fixture 消费什么

`rt/src/real.cpp` 的 `RealCase::load()` 和 `RealCase::begin_step()` 当前消费：

| 文件/字段 | 用途 |
|---|---|
| `prompt_embeds_vision_bfloat16.npz` 或 `prompt_embeds_bfloat16.npz` 的 `prompt_embeds` | text stream；`[n_text, 5120]`，f32 存储、bf16 计算 |
| `token_tags.npy` | `[S_real]`，tag 1=text、0=video、2=audio；用来切 text/cond/audio/video |
| `position_ids.npy` | `[S_real,3]` f64 3D rotary coordinates |
| `schedule.npz` | `sigmas_video/audio`、`timesteps_video/audio` |
| `x_in_0.npy` / `a_x_in_0.npy` | step 0 的 condition+target video rows、target audio rows |
| `denoise_steps_*/x_in_k.npy` | 仅非 rollout 的逐 step 校验用；production 的 `--rollout` 只需要 step 0 |
| `prompt_ids.json` / `reference.json` / `spec.json` | 当前 runtime 基本不读；用于 provenance/调试 |

`RealCase::begin_step()` 的 rollout 从 step 0 的 `x_in_0`/`a_x_in_0` 开始，后续步
只消费上一步的 `x_out`；因此**正常生成只需要初始输入**，不需要预生成 20 步的
ladder。[`out/ref2va_lineart/README.md`](../out/ref2va_lineart/README.md) 的
full 20-step 就是这样跑的（20×4 个 step 数组是运行时输出，不是 fixture）。

P1 的 `--case` 若检测到 `pack.json`，不再读上面这些 fixture 文件：`h3_input_pack`
读 `pack.json`/`prompt_embeds.npy`/`text_token_tags.npy`/`refs/*.npy`，layout、
schedule、初始 noise 由 `h3_layout` + `RealCase` 现算。上面的文件仍是旧
`out/case-*` 路径的输入。

P1 之后的当前状态：

- target latent 几何从 pack 读取；target video/audio 起始行用 `n_cond`/
  `n_audio_cond` 显式映射，不再用 `skip_first = n_cond / rows_per_frame` 的除法；
  legacy fixture 路径保留旧字段。
- 布局支持任意数量 visual block、交错 reference audio、reference 自带音频
  (audio 在 video 前)、target audio/video；`video_runs()` 的两段假设已删除，
  改用 `h3::LayoutRun` 的 `video_runs`/`audio_runs`。
- 条件 timestep 支持 visual `max(t_video, imgvid_cond_noise_aug)`、audio
  `max(t_audio, audio_cond_noise_aug)`；每行由 `video_of`/`audio_of` 映射；
  AdaLN 表 4 timesteps (12 slots)；参考音频需要 40-slot package（手动 dump）。
- VAE decode 的 skip/gen 已用显式 target 起始行与 pack frame 数；decoder 的
  空间 tile plan 由 target latent 几何按 diffusers `_split_tiles(axis, 256,
  64)` 派生（每轴需 ≥256 px；更短轴明确拒绝）。

### 2.2 现有 fixture 是怎么来的

> **2026-12-27 更新：** 当前正常路径是 `h3_preprocess.py` → media pack →
> `--encode-phase` → input pack → DiT；下面这些旧 fixture builder 保留作
> golden/回归/历史记录，不再是生产入口。

`fixtures/h3/` 里目前有：

| 脚本 | 覆盖 | backend/precision |
|---|---|---|
| `tools/stream_text_encoder.py` / `stream_resume.py` | 无 vision 的 T2VA 文本条件，50 层 | XPU BF16（逐层 streaming；小块可续跑） |
| `tools/stream_vision_chunk.py` / `stream_vision_encoder.py` | 单图 vision + 文本条件 | XPU BF16（vision tower 常驻，decoder 逐层/分块） |
| `build_ref2va_prompt.py` | Ref2VA 视频参考的 prompt + vision | **CUDA NF4 4-bit**，51 层；vision+embedding/rope/norm 常驻，language 层逐层；当前只接受 LineartAnime 常量 |
| `build_ref2va_case.py` | 参考视频 VAE encode、layout、schedule、noise | CUDA + diffusers 0.43；当前只接受 LineartAnime 常量 |
| `build_fixtures.py` | T2VA/I2VA 的 fixture 编排 | XPU 产物 + diffusers layout/schedule |

当前已知的 fixture 具体数字：

- **Ref2VA LineartAnime**：90 帧、24 fps、1344×768；参考视频无音频；
  prompt 4113 rows = 73 text + 4040 vision；`video_grid_thw=[4,48,84]`，
  `pixel_values_videos (16128,1536)`；参考 latent `(1,24,27,48,84)`；
  `x_in` 58845 rows；20 steps、seed 42、video shift 12、audio shift 3。
- **T2VA sglang 5s**：prompt 26 tokens；50 sigmas/49 timesteps；124 帧；
  `prompt_embeds_bfloat16.npz` 是 XPU BF16 streaming 产物。
- **I2VA**：prompt 1935 rows（1 label + 1008 image + 919 text）；image grid
  `[1,48,84]`；vision tower 0.9 GB；XPU BF16 chunked 产物。

### 2.3 现有 runtime 能表示的参考形态

| 形态 | 当前 runtime | 现有 fixture |
|---|---|---|
| T2VA（无 reference） | 支持（legacy fixture + media pack/input pack） | `case-T2VA` + media pack T2VA |
| I2VA / FL2VA（keyframe 图） | 支持：media-pack `fl2va` keyframe（`i2va` 别名），0/-1/[0,-1] 锚点；`target.aspect_ratio="auto"` 取首 keyframe 比例 | `case-I2VA`、media-pack fl2va keyframe |
| Ref2VA（单个参考视频、无参考音频） | 支持 | Ref2VA media pack |
| Ref2VA（单个参考图、自动/参考音频） | 支持（image reference + input pack） | media pack image + `h3_input_pack_test` |
| 多图/多视频/参考音频/交错顺序 | 支持（ref2va；media pack + input pack + RealCase） | 4-reference full20 passed |
| 任意 target 空间 resolution/aspect | 支持：layout/rows/decode skip-gen 与 VAE decoder tile plan 均 pack 驱动（每轴 ≥256 px） | 3.75s/90 full20；5s/124 full real；其它空间目标的 full real 未跑 |
| target duration 任意值 | 4–15s 帧几何可解析；5s/124、15s/362 全链路（media-pack T2VA）通过；VAE decoder/audio decoder 均按 target 几何分配 | 3.75s/90 full20；5s/124 full real；15s/362 full real |

## 3. 调研发现

### 3.1 模型与编码器

官方 H3 结构（`/mnt/dache/models/MiniMax-H3/README.md`）：

- 文本由 H3-Encoder 编码；它是 **Qwen3-VL-32B**，取 `hidden_states[50]`。
- 视觉输入**同时**进入 H3-Encoder（Qwen3-VL vision）和 H3-VisualVAE。
- 音频输入只进入 H3-AudioVAE。
- 官方 checkpoint 是 **BF16**；H3-Ref2VA 支持 reference images ≤9、videos ≤3
  （每段 2–15s，总 ≤15s）、audio ≤3（每段 2–15s，总 ≤15s）、总文件 ≤12；
  target 4–15s、24 fps、32kHz stereo。这些 limits 是 P2 的输入约束基准。
- H3-Context-IR 是 hosted 预处理/编排系统，模型仓库不包含；本 TODO 只接受
  用户自己给的 structured prompt（可兼容 H3 风格 `<Picture 1>` / `<Video 1>` /
  `<Audio 1>` 标签），不实现 Context-IR。

Qwen3-VL 的模型量级（`text_encoder/config.json`）：

- 64 个 language layers，hidden 5120，64 heads，KV heads 8；BF16 全量约
  **66.7 GB**；本任务只需前 51 层（hidden_states[50]）。
- vision tower：27 layers，hidden 1152，约 0.9 GB（fixture 里已实测）；
  H3-Encoder 需要 vision tower 给 reference 生成 vision tokens。
- 51 层 BF16 约 53 GB；NF4 4-bit 约 **14.7 GB**（LineartAnime fixture 的实测
  加载量）；vision 16128 patches + 4113-token language pass 与 51 层同时驻留
  放不进 16GB，所以现有 builder 把 language 层逐层 CPU↔CUDA 搬运。
- 当前实测的数值经验：BF16 与 FP32 在第 50 层差异很大（outlier/massive
  activation），**官方和 T2VA/I2VA 以 BF16 为准**；FP32 只能当参考。
  Ref2VA fixture 用 NF4 是为了 16GB 卡和 LineartAnime 示例的 NF4 conditioner；
  它不是官方 base 的 BF16 精度。

VAE：

- video VAE 目录 9.8 GB（BF16）；audio VAE 578 MB；runtime 目前**只有 decoder**
  （video/audio），没有 encoder；参考视频/图像的 `encode_vae_condition`、
  参考音频的 audio VAE posterior mean 目前只在 Python 里。
- runtime 的 VAE decode 已支持 90 帧/27 latent frames 的 target；新增 reference
  encoder 是“补 encoder”，不是重写 decoder。

### 3.2 本机硬件/环境

| 项 | 实测 |
|---|---|
| 4× Arc A750 | 每卡 `torch.xpu` 报 **7.54 GB** 可用（A750 8GB 级）；4 卡总计约 30 GB |
| 当前 DiT | 4 卡 weight package 约 26.92 GiB；DiT 运行期间放不下 Qwen3-VL |
| RTX 4070 Ti SUPER | 16 GB，CUDA 当前可用；现有 Ref2VA NF4 prompt builder 用它 |
| 主机 RAM | 62 GB（Qwen3-VL 全量 BF16 66.7 GB 放不下；51 层 BF16 总权重约 53 GB，可逐层 streaming） |
| `fixtures/h3` XPU 环境 | `.venv-xpu`：torch 2.15.0+xpu、transformers 5.24.1、diffusers 0.43.0；无 bitsandbytes |
| CUDA 环境 | `.venv-cuda`：torch 2.15.0+cu132、transformers 5.27.0、diffusers 0.43.0、bitsandbytes 0.51.0 |

结论：

- **4 卡 A750 不能同时装 DiT 和 Qwen3-VL**；预处理必须与 DiT 串行，或放到
  4070 Ti SUPER，或做成独立服务分时使用。
- **XPU 视频 vision 是最大的未知数**：图像 vision 的 1008 个视觉 token 在 A750
  上跑通；Ref2VA 是 16128 个视频 patch / 4040 个视觉 token，且 vision tower
  是 full self-attention（无 window attention）。8GB 卡是否能在 SDPA 下装下，
  需要 P0 实验；如果不行，短期继续用 4070 Ti 的 NF4 路径，或研究 chunk/
  offload/更低成本采样。不能先假定 XPU 能跑，再按它排计划。
- **NF4 vs BF16 是产品决策，不只是性能参数**：NF4 更省内存但和官方 BF16
  不同；BF16 更适合和官方输出对齐，但需要大卡/逐层 streaming/TP。建议先
  保持 fixture 的精度做回归，同时增加 BF16 对照实验。

### 3.3 已有可复用工具（关键）

本机实际已经验证过的部件：

- **文本**：`stream_text_encoder.py` 在 XPU 上逐层算 Qwen3-VL；fixture README
  记录 50 层约 **0.9 s/层**（短 prompt；token 数增加会变慢），并有 `stream_resume.py`
  支持按层落 checkpoint、分 chunk 续跑。
- **图像 vision**：`stream_vision_chunk.py` 在 XPU 上把 vision tower 整体跑一次，
  缓存 `pooler_output`（1008×5120）+ 3 组 deepstack；decoder 按 10 层分块，
  在 8/16/24 注入 deepstack。I2VA fixture 已经用它生成。
- **视频 vision**：`build_ref2va_prompt.py` 在 4070 Ti 上用 NF4 4-bit + 51 层
  + vision tower 生成 Ref2VA prompt；目前有 `_gather_vision_features` /
  `_build_presentation` 的 CUDA 硬编码版本。
- **参考 video VAE / layout / schedule / noise**：`build_ref2va_case.py` 在
  diffusers 0.43 中调用 `encode_vae_condition`、`MiniMaxH3Ref2VAPrepareLayoutStep`、
  two schedulers、`randn_tensor`，已经生成与 runtime 对齐的 90 帧 case。
- **layout 参考**：`MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence`
  明确处理 image/audio/video 多 reference、reference 自带音频、rotary time
  推进、float64 numpy/sequential 求和差异等；移植时要保留这些细节，不能只按
  tag 顺序猜位置。
- **SGLang 参考实现**：仓库里有完整的 MiniMax-H3 pipeline：
  - `sglang/python/sglang/multimodal_gen/configs/sample/minimax_h3.py`
    （canonical request：task / conditions / target / seed）；
  - `configs/models/encoders/minimax_h3_qwen3vl.py`
    （H3-Encoder 51 层、layer 50、vision replicated）；
  - `runtime/models/encoders/minimax_h3_qwen3vl.py`（native Qwen3-VL H3 encoder）；
  - `runtime/pipelines_core/stages/model_specific_stages/minimax_h3/`
    （presentation / reference_encoding / packed_sequence / time_request /
    condition_noise / image_noise / task_profiles / request_validation）；
  - `runtime/platforms/xpu.py`（XPU platform 存在）。
  SGLang 的 canonical request 和 validation 是很好的接口/limits 参考；但它
  官方部署按 4 GPU + BF16 设计，不能直接假定 4×8GB A750 能跑完整 pipeline。
  另外其 `rollout` 目前只支持 t2va，和本任务无关（我们只需要 conditioning）。
- **runtime layout 限制**见 §2.1；这部分已在 2026-12-27 完成（多参考/参考音频/
  显式 decode 起始行）；剩余 VAE decoder 空间 tile。

### 3.4 预处理成本（现有证据）

- Ref2VA 当前 fixture 的 prompt builder 在 2026-12-24 的 CUDA NF4 运行中，
  日志/文件时间从 23:51 到 23:57:56（约 6.5 分钟）；VAE/layout/schedule/noise
  从 23:58:27 到 23:59:58（约 1.5 分钟）。这是带模型 loading/缓存的旧环境，
  只能作为量级参考，P0 要重新测。
- 作为对照，full 20-step Ref2VA 生成是 823.7 s（38.2 s/step，见
  [`out/ref2va_lineart/README.md`](../out/ref2va_lineart/README.md)）。
  预处理若仍要 ~8 分钟，相对生成时间不可忽略；缓存/常驻服务/XPU BF16 的价值
  很高。
- T2VA/I2VA 的 XPU 文本/图像路径已经证明可在 8GB 卡上逐层跑；但 video
  vision 的 16128 patches 是新的内存上限，不能由 image 路径直接推断。

### 3.5 运行时硬编码/布局缺口

> **2026-12-27 注：** 下面是 P1 前的 runtime 硬编码分析；当前实现状态见 §2.1
> 和顶部 2026-12-27 更新，仅 VAE decoder 空间 tile 限制仍在。

- `rows_per_frame=1008` 是 1344×768（latent 48×84，patch 2×2）的结果；
  其他 target 尺寸/短边/aspect 需要从 pack metadata 来，并修
  `src/real_main.cpp` 的 VAE decode geometry。
- 当前 runtime 的 `video_runs` 只有两个 run；多 visual reference（如果中间
  夹了参考音频）或参考音频行会破坏该假设。
- 当前 runtime 只存一个 `t_cond`；参考音频的条件 timestep、视觉 0.999 与
  音频 1.0 的混合、AdaLN schedule slot 都要 P2 才能覆盖。
- reference 与 target 不同空间分辨率时，`skip_first = n_cond / rows_per_frame`
  会算错；这是 P1 泛化 target 几何时必须改的。
- runtime 当前读 `x_in_0`/`a_x_in_0`；P0 可以让 preprocessor 生成它们；
  后续是否把 schedule/RNG 搬进 C++ 是独立优化，不要和 P0 捆绑。

## 4. 目标接口与 input pack

> **2026-12-27 更新：** 下面的 P0 input-pack 设计已被 P1 实现扩展；当前 schema 见
> [INPUT_PACK.md](INPUT_PACK.md)，当前 runtime 状态见 §2.1。

### 4.1 request（建议采用 SGLang canonical 语义）

第一批 P0 只需要单参考、无参考音频；接口可以先接 SGLang 的字段名，避免以后
再做一次 API 迁移：

```json
{
  "schema": "minimax_h3.request/v1",
  "task": "ref2va",
  "prompt": "<Video 1> ...",
  "conditions": [
    {"type": "video", "uri": "assets/video_input.mp4", "role": "reference"}
  ],
  "target": {
    "short_edge": 768,
    "aspect_ratio": "16:9",
    "duration_seconds": 3.75
  },
  "seed": 42,
  "num_inference_steps": 20,
  "flow_shift": 12.0,
  "audio_flow_shift": 3.0
}
```

P0 首个验收只开单个 `video`、无 `audio`；接口字段保留 `image`/`audio`，在
P1/P2 再打开。`task` 先支持 `ref2va`（后面再加 `t2va`/`fl2va`）。P0 的 target
可以先沿用当前 90 帧/1344×768，以最小化 runtime 几何改动；P1 再做通用
17n+5 / 24fps / 32 对齐 / short_edge/aspect/duration 解析和 runtime metadata。

### 4.2 input pack（不叫 fixture；每次 request 生成）

建议一个 `h3_input_pack` 目录/临时目录：

```text
pack/
  pack.json                 # schema, task, variant, prompt/ref hashes,
                            # target geometry, steps, seed, precision/backend,
                            # segment/block metadata, versions
  prompt_embeds.npy         # [n_text,5120] f32; text/vision presentation
  prompt_token_ids.npy      # 可选，provenance/debug
  prompt_token_tags.npy     # [n_text] text=1, vision=0
  position_ids.npy          # [S_real,3] f64
  token_tags.npy            # [S_real] (text=1, video=0, audio=2)
  reference_latents.npy     # 视觉 reference VAE rows (condition rows)
  audio_reference_latents.npy  # 有参考音频时；P0 可为空
  schedule.npz              # sigmas/timesteps video/audio
  x_in_0.npy                # condition+target video rows
  a_x_in_0.npy              # target audio rows
```

关键点：

- `pack.json` 显式给出 segments/condition blocks，而不是让 runtime 只按 tag
  猜 `[text|cond|audio|video]`。P0 单块可以先兼容现有 runtime，但格式里先留
  出 `condition_blocks`，为 P2 做准备。
- `x_in_0`/`a_x_in_0` 在 P0 由 preprocessor 生成，以便和当前 fixture 逐位/
  近逐位回归；P1 再评估是否把 schedule、RNG/noise mix 搬进 C++。
- 所有路径/hash/版本写入 `pack.json`，方便复现和排查。
- 不把 `denoise_steps_*/x_in_k.npy` ladder 写进 pack；正常 rollout 只要
  step 0。需要逐步校验时，单独生成 debug ladder，不算 production 输入。

### 4.3 runtime 改动

P0 最小改动：

- 新增 `--input-pack PATH`（或 `--input-pack` 与 `--case` 二选一）。
  `RealCase` 从 pack 根读取上述文件；`denoise_steps_*` 路径不再必选。
- 将 `RealCase::load()` 的“从 tag 推断布局”部分改为优先读 `pack.json` 的
  explicit segments；P0 单块时可以走兼容分支，但要把 schema 先定下来。
- `rows_per_frame` 从 metadata 读，或由 `pack.json` 的 target latent geometry
  计算；不要继续写死 1008。
- 保持 `--case` 路径不变，继续支持现有 golden 测试；新路径在文档里标为
  正常生成入口，`--case` 标为测试/复现入口。
- 把 input pack 的加载失败、variant/package 不匹配、segment/schema 不支持
  做成明确错误，而不是静默按 tag 猜。
- 先不做：多 reference、参考音频、C++ Qwen3-VL、native VAE encoder。
  P0 的 runtime 只需能消费单参考、无参考音频、当前 target 的 pack。

### 4.4 backend 放置（P0 建议）

```text
            ┌──────────────────────────────────────────┐
request ──▶ │ Python preprocessor (h3_preprocess.py)   │
            │  Qwen3-VL text/vision    (CUDA 4070 Ti)  │
            │  reference video/image VAE encode         │
            │  presentation/layout/schedule/noise       │
            └─────────────────────┬────────────────────┘
                                  │ input pack (not pre-generated fixture)
                                  ▼
            ┌──────────────────────────────────────────┐
            │ C++ rt (`--input-pack`)                    │
            │  load DiT weight/AdaLN packages            │
            │  rollout denoise + VAE/audio decode        │
            └──────────────────────────────────────────┘
```

P0 不把 4×A750 同时用于预处理器和 DiT；先在 4070 Ti 上完成 Ref2VA 视频
Qwen3-VL，runtime 仍用 A750。P1 再评估：
- 文本/图像继续用 XPU BF16 streaming；
- 视频 vision 增加 XPU 可行性实验；
- 参考 video/image VAE encode 是否搬 C++；
- 是否做常驻 Python 预处理服务来避免每次加载 14.7GB NF4 模型。

## 5. 分阶段任务

> **历史方案（2026-12-25 决策前的 Python-sidecar 推荐）。** 用户已选择
> native C++/BF16/多参考/4–15s；当前 P0 见 §11 和
> [RESEARCH_native_input_encoders.md](RESEARCH_native_input_encoders.md)。
> 下面的 P0–P3 保留作为备选/背景，不再按此实施。
> **2026-12-27：** P1/P2 中与 native media-pack/input-pack/RealCase 对应的条目
> 已按当前实现更新勾选；P0 的历史 Python-sidecar 任务不再按此实施。

### P0 — 单个参考视频 Ref2VA 去 fixture（最长/最关键的垂直切片）

- [ ] 从 `build_ref2va_prompt.py` + `build_ref2va_case.py` 抽出公共
      `ref2va_common.py` 逻辑，做 `fixtures/h3/h3_preprocess.py`（或 `rt/tools`）：
      deterministic 输入、CLI、输出 pack；不再硬编码 LineartAnime 的
      prompt/ref/target。
- [ ] CLI 至少支持：`--prompt`、`--ref-video`、`--num-frames`、`--height`、
      `--width`、`--num-inference-steps`、`--seed`、`--precision`、`--backend`、
      `--out`。P0 固定单参考、无参考音频。
- [ ] 保留现有 `build_ref2va_prompt.py`/`build_ref2va_case.py` 作为 golden
      回归脚本，或改为调用新库并保持生成结果一致；不要改
      `out/case-Ref2VA-lineart` 的冻结内容。
- [ ] 实现 `pack.json` + 文件写出；prompt/vision 用现有 CUDA NF4 路径，
      reference video VAE/layout/schedule/noise 用现有 diffusers 逻辑。
- [ ] runtime 增加 `--input-pack` 并跑通单参考 pack；`--case` 保持可用。
- [ ] 用同一 prompt/ref/target/seed/precision 比较新 pack 与旧 fixture：
      prompt_embeds、reference_latents、layout（position_ids/tags）、schedule、
      x_in_0/a_x_in_0；记录 tolerance。
- [ ] 生成 pack 后跑 full 20-step（可与当前 20-step 对照），检查输出和耗时。
- [ ] 更新 `run_ref2va_lineart.sh`/新 wrapper：默认先 preprocess 再 rt；
      不再需要预生成 case。保留一个 `--case`/golden 模式供回归。
- [ ] 记录 CUDA NF4 预处理时间/显存；如果太慢，加入 prompt/reference 特征
      cache 或常驻 worker（按 hash 命中）。
- [ ] 写失败/报错：不支持多参考、参考音频、超限 target 时给出明确错误。

### P1 — 单参考图/视频 + T2VA/FL2VA/I2VA + 通用 target 几何

- [x] T2VA/I2VA 的 prompt 条件已纳入 `h3_preprocess.py`/media-pack；不再手工
      运行 fixture builder。原 XPU streaming 方案已由 native C++ Qwen tower 取代。
- [x] 单参考图片路径：media-pack image + `h3_input_pack` 已验证（native
      Qwen3-VL + native VAE encoder；不是旧 CUDA NF4 keyframe 路径）。
- [x] 单参考视频路径：media-pack video + `h3_input_pack` 已验证（native
      Qwen/VAE）；原 CUDA NF4 / XPU streaming 实验路径被 native C++ 方案取代。
- [x] media-pack task 的 fl2va/i2va keyframe 语义与 `target.aspect_ratio="auto"`；
      **2026-12-27：** 首/尾 anchor、target canvas 准备、auto 比例、keyframe
      layout 与噪声顺序；diffusers fl2va golden 和 media-pack 检查通过。
- [x] target geometry resolver：24 fps、17n+5、32 对齐、short_edge/aspect/
      duration；target latent 形状写进 media/input pack；runtime 的 rows/target
      起始行和 decode frame 数由 pack 驱动；VAE decoder 空间 tile 由 target
      latent 几何派生。
- [x] 生成 `target` 5s/124 帧的样例；确认 90 帧/3.75s 是否作为 LoRA 特例保留。
      **2026-12-28：** media-pack T2VA 5s/124、I2VA 8s、FL2VA first+last
      5s/124 与 `case-T2VA-sglang-5s` 49 步 full real + decode 均完成；90 帧/
      3.75s 继续作为 LoRA 回归特例保留。
- [x] 把 layout（positions/tags）、schedule、noise 从 Python 搬进 C++；
      `h3_layout_test`/`h3_input_pack_test` 与 Ref2VA fixture、diffusers
      multi-ref layout 逐位对拍。
- [x] VAE encoder：native C++ video/audio encoder 已实现（P0-3）；Python sidecar
      不再是当前路径。
- [x] 回归 T2VA/I2VA/FL2VA/Ref2VA 现有 golden（不要求重生成 fixture）；
      **部分：** Ref2VA full20 + 58k control、T2VA/I2VA front-end/processor、
      media-pack T2VA/单图/音频 已过。
      **2026-12-28：** case-T2VA-sglang-5s 49 步 full real 与旧 baseline 含
      decode 逐位相同；case-I2VA 49 步 full real + decode 完成（step0 与旧
      P=3 ladder 逐位相同）；case-T2VA 官方 10s 49 步 full real + decode 完成；
      media-pack T2VA 5s/124、I2VA 8s 49 步 full real 完成。
- [x] 文档：raw input 的 normal path（MEDIA_PACK.md/INPUT_PACK.md/PHASE_ENCODE.md）；
      precision/backend 与支持矩阵仍需随实现更新。

### P2 — 多参考 / 参考音频 / 官方 limits

- [x] 支持 `conditions` 中多 image/video/audio，顺序和 role 与 SGLang
      canonical request 对齐；preprocessor 与 encode phase 都按 request 顺序
      消费，单参考路径保持兼容。
- [x] runtime 布局泛化：任意数量 visual condition block、参考音频行、
      reference 自带音频（audio 在 video 前）、target audio/video；不再假设
      只有两个 `video_runs`（`src/h3_layout.cpp` + `RealCase::video_runs/audio_runs`）。
- [x] 条件 timestep：visual `max(t_video, imgvid_cond_noise_aug)`、audio
      `max(t_audio, audio_cond_noise_aug)`、target video/audio schedule；每行
      由 `video_of`/`audio_of` 映射；reference audio rows 与 visual anchors 都在
      scheduler 中 pin。AdaLN 表容量已从 3 个 distinct timestep（9 slots）扩到
      4 个（12 slots），否则参考音频的 `1.0` 成为第 4 个 timestep 时会越界。
      AdaLN package 的 slot 检查已存在；现有
      `pkg_ref2va_a20`（39 slots）没有参考音频的 `1.0` 条件槽，使用参考音频的
      pack 需要按该 pack 的 schedule 重新 `--dump-adaln-pkg`（或不传
      `--adaln-pkg` 走 checkpoint 现算），否则 runtime 会明确报
      `schedule mismatch: timestep 1 not in ...`。已 dump 40-slot package 并用于
      multi-ref full20，20/20 步 `anchors moved by 0`。
- [x] target/reference 的空间分辨率独立（layout/positions/rows）；VAE decode
      的 skip/gen 用显式 target 起始行与 pack frame 数；VAE decoder 的 tile
      plan 由 target latent 几何派生（每轴 ≥256 px）。
- [ ] 官方 limits：images ≤9、videos ≤3、audio ≤3、总文件 ≤12、每段
      2–15s、总时长 ≤15s；target 4–15s。错误信息要可操作。
      **2026-12-28：** 当前 4 卡容量不够，按用户决定等加卡后再做；15s target
      单独已先完成（见 §11）。
- [x] multi-reference 的顺序/置换测试；与 diffusers
      `MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence` 对拍，
      preprocessor 覆盖 image/audio/video+audio/silent video 的交叉顺序。
- [x] reference video/audio resize/truncate/resample/normalize（LANCZOS、
      24fps、2fps vision sampling 等）统一到 `h3_preprocess.py` 的 media 层；
      与 HF 的逐位媒体保真仍是可选项（见上方单独未勾选项）。

### P3 — 原生 Qwen3-VL / vision / 彻底去 Python-CUDA（战略项）

- [ ] 实验：BF16 51 层 streaming 在 4070 Ti（16GB）和/或 4×A750（8GB）
      上的视频 vision 内存/时间；量化（NF4/INT4/FP8）在 XPU 上的可用性。
- [ ] 若要求 native：移植 tokenizer/presentation/vision tower/51 层
      decoder（或接入 SGLang native encoder），并验证与官方 BF16 的差异。
- [ ] 若接受 sidecar：固定一个常驻 Python 服务/worker，做好版本/模型路径/
      内存/并发/超时管理，避免每次请求重新加载 14.7GB 模型。
- [ ] 只有到这一步才讨论“完全不需要 Python/CUDA”；不要把它作为 P0 前提。

## 6. 验收

> **2026-12-27 状态：** P0/P3 的原 Python sidecar/streaming 方案已由 native
> media-pack + input-pack 路径取代；能对应到新路径的 P0 项已在下面标注，其余
> P0/P3 项保留作历史。P1/P2 的当前状态见顶部 2026-12-27 更新及本节标注。

### P0（最小可用）

- [x] 在没有任何预生成 `out/case-*` / `fixtures/h3/case-*` 的情况下，用
      `--prompt` + `--ref-video` + target spec 生成 pack，并完成 Ref2VA
      full 20-step（可先固定 90 帧/1344×768/无参考音频）。
      **2026-12-27：** 实际实现为 `h3_preprocess.py` + `--media-pack`/input pack；
      4-reference multi-ref full20 已通过（不是字面的 `--prompt/--ref-video` 单命令）。
- [x] 与现有 full 20-step 的 `|v|`/`|a_v|`/视频帧/音频做回归；准确数值
      tolerance 在实现时确定，不能用“只看不 crash”代替。
      **2026-12-27：** 只核对了坏卡/恢复 run 的同数值；multi-ref full20 没有
      对应的旧 lineart golden 输出可逐项比较。
      **2026-12-28：** 单参考 input pack 完成：用旧 fixture 的 prompt/reference
      构造 fixture-equivalent pack，20 步全部数组与 `decode_19` 和
      `out/ref2va_lineart` 逐位相同（848.6 s）；media-pack 自身 pack 的 full20
      也完成（857.8 s），与旧 baseline 的差异来自 prompt embeddings（native
      Qwen vs 旧 fixture）和 native VAE reference latent relL2 5.22e-3，不是
      input-pack runtime。
- [x] prompt/ref/layout/schedule/x_in_0 逐项与旧 fixture 比较，报告差异来源
      （NF4/随机/缓存/版本）。
      **2026-12-27：** Ref2VA 单参考 media pack 的 prompt_embeds 与 P0 输出逐位
      相同；layout/schedule/target noise 与 fixture 逐位相同（`h3_input_pack_test`）；
      clean ref latent 的 VAE 误差 rel 5.22e-3；multi-ref pack layout 与 diffusers
      对拍通过。
- [x] `build/pkg_test` 与现有 `--case` 路径仍通过。
      **2026-12-27：** `pkg_test: ok`；Ref2VA 58k `--case` 控制组 1-step 通过；
      full20 fixture 路径仍可用。
- [x] 预处理耗时/内存记录在输出 manifest 或日志。
      **2026-12-27：** media pack/phase.json/每条 phase log 已记录时间、显存/主机
      峰值；media pack manifest 记录 asset hash。

### P1

- [x] T2VA 仅文本、I2VA/FL2VA 图像、Ref2VA 单图/单视频均可无 fixture 生成。
      **2026-12-27：** media pack/input pack 路径已生成 T2VA、I2VA 单图、Ref2VA
      单视频/单图/多参考；multi-ref full20 通过。
      **2026-12-28：** T2VA/I2VA/FL2VA 的 legacy 与 media-pack 单条件 full real
      均已完成（见上）。
- [x] target 用 5s/124 帧和 3.75s/90 帧都能跑通；不同 target 形状下
      VAE decode 帧数正确。
      **2026-12-27：** 3.75s/90 full20 通过；5s/124 在 media-pack/image 测试中已
      生成 124 帧 target，decoder 空间 tile 已泛化。
      **2026-12-28：** 5s/124 full real（DiT+video/audio decode）通过；
      T2VA 官方 10s（405 audio latents）也通过；audio decoder stage buffers
      已按 target 分配（405/603 latents 验证）。
- [x] 现有 T2VA/I2VA/Ref2VA golden 数组（如果保留）仍可加载/回归。
      **2026-12-27：** Ref2VA full20 + 58k control、T2VA/I2VA front-end/processor、
      VAE encoder refs 已过。
      **2026-12-28：** T2VA 5s/124 full real 与旧 baseline 逐位相同；I2VA/T2VA
      10s full real + decode 完成；详见上面的回归记录。

### P2

- [ ] 官方 limits 内的多参考样例：pack 生成、runtime 不报错，输出与
      SGLang/diffusers 参考可比。
      **2026-12-27：** 4-reference（image + audio + video+audio + silent video）
      pack、runtime 和 full20 通过；没有与 SGLang/diffusers 输出逐帧比较。
- [x] 参考音频行的 timestep/AdaLN/update mask 正确；多参考顺序可复现。
      **2026-12-27：** step 0 T=3、step 1 T=4；AdaLN 表 12 slots、40-slot package；
      full20 20/20 步 `anchors moved by 0`；layout 顺序与 diffusers 对拍通过。

### P3

- [ ] 无 Python/CUDA 的路径（如果做）与 Python 路径在数值/质量/性能上可接受；
      否则明确保留 sidecar 作为产品依赖。

## 7. 需要拍板的决策

> **2026-12-25 已由用户确定：** native C++ + `rt` 单可执行文件；默认 BF16；
> 多图/视频/参考音频；target 4–15s；P0 先做算子+模型并行。下面 1–5 的
> 原问题保留为历史；新的约束/未决项见
> [RESEARCH_native_input_encoders.md](RESEARCH_native_input_encoders.md) §9。

1. **P0 是否接受 Python sidecar。** 建议接受：先去掉 fixture，再逐步搬
   C++/native。若必须“runtime 自己完成所有编码”，P0 就不成立，需要直接进入
   P3 式的 Qwen3-VL/vision 原生移植（大工程）。
2. **NF4 还是 BF16。** 现有 Ref2VA fixture 是 NF4（LineartAnime/16GB 折中），
   T2VA/I2VA 是 BF16，官方是 BF16。建议 P0 先保留 NF4 以便回归，同时测
   BF16 视频路径；最终给 `--precision` 并明确默认。如果默认 BF16，要接受
   与当前 Ref2VA fixture 不逐位一致。
3. **首期 scope。** 建议 P0 只做“单参考视频、无参考音频、当前 90 帧 target”
   的 Ref2VA；P1 再扩到单图/T2VA/I2VA/通用 target；P2 多参考/音频。
   若要求首期同时覆盖 9 images/3 videos/3 audio，工期和 runtime 改动会显著
   增大。
4. **target 时长。** 官方 4–15s，但 LineartAnime 例子是 90 帧/3.75s
   （diffusers 的 5s guard 也被 fixture 绕过）。需要决定：严格按官方 4–15s
   做通用路径，还是把 90 帧保留为 LoRA 特例；两者对 layout/VAE decode
   geometry 都有影响。
5. **request schema / 语义来源。** 建议采用 SGLang 的 canonical 字段和
   validation 作为长期接口；P0 的 diffusers 0.43 作为当前 golden 参考。
   不要把两套语义混在一个未版本化的 pack 里；pack.json 要记录来源/版本。

## 8. 风险与开放问题

1. **XPU 视频 vision 内存**：16128 个视频 patch + full self-attention +
   8GB 单卡，尚未实测。必须先做 spike；如果 OOM，P0 继续用 4070 Ti
   NF4，或需要更复杂的 chunk/attention 方案。
2. **4 卡 A750 与预处理不能共存**：DiT 已占 ~26.9GiB；正式部署要么分时复用，
   要么把 4070 Ti 作为常驻 conditioner，要么要求额外资源。
3. **NF4/BF16 差异与质量**：NF4 不是官方 BF16；T2VA/I2VA 现有 fixture 用
   BF16，Ref2VA 用 NF4，跨任务对比要小心。需要做同一输入下的 embedding
   对比和最终生成对比。
4. **RNG/seed 语义**：Ref2VA 当前 noise 顺序是 condition noise → target
   video noise → target audio noise，使用 CPU generator；T2VA/I2VA 的
   video/audio 各自独立 generator。P0 先由 preprocessor 复用当前语义；
   若搬进 C++，必须逐项对齐，不能近似。
   **2026-12-28 决定并实现：** canonical 取 SGLang 的请求 generator 合同，仅
   用于 media-pack `t2va`/`fl2va`：每个视觉 condition 各用 fresh generator
   seeded with request seed，draw `target_latent_t + n_cond` frames 后 slice；
   target video 与 target audio 各用独立 fresh generator seeded with request
   seed。`ref2va` 仍保持 diffusers 的共享顺序（Ref2VA fixture/`h3_input_pack_test`
   逐位钉住）。因此 media-pack T2VA 5s 的 target video/audio hash 均与 SGLang
   fixture 相同；media-pack FL2VA/I2VA 不再与 diffusers `case-I2VA` fixture 的
   target noise 相同。`h3_input_pack_noise_ref.py` 已按 task 实现两套策略；
   legacy `--case` fixture 路径直接读 `x_in_0`/`a_x_in_0`，不受影响。
5. **layout 细节**：float64 position_ids、numpy pairwise vs sequential 求和、
   image/video/audio reference 的 rotary time、reference 自带音频的顺序；
   `MiniMaxH3Ref2VAPrepareLayoutStep` 里有明确注释和特判，不能只看 tag
   顺序猜。**2026-12-27：** 已由 `h3_layout_test`/`h3_input_pack_test` 与
   Ref2VA fixture、diffusers multi-ref case 逐位对拍覆盖；扩展新任务时仍需
   保持这套比对。
6. **runtime 多参考/参考音频**：已改为 `video_runs`/`audio_runs`、`video_of`/
   `audio_of`、`t_cond`/`t_audio_cond` 与显式 target decode 起始行；multi-ref
   full20 已通过。**剩余：** VAE decoder 的 tile plan 已由 target latent 几何
   派生（每轴 ≥256 px）；4s/5s 等其它形状的 full real 仍需补。
7. **SGLang vs diffusers 语义差异**：SGLang 是官方 serving 参考、支持更多
   输入与 limits；当前 fixture 语义由 diffusers 0.43 生成。P0/P1 需要明确
   哪个是 canonical，最好用交叉测试固定；不要在两套间漂移。
   **2026-12-28：** media-pack 的 noise 语义已按 task 固定：`t2va`/`fl2va`
   （含 `i2va`）取 SGLang 独立 generator 合同；`ref2va` 及 legacy `--case`
   fixture 保留 diffusers 共享顺序。请求校验/SGLang canonical 字段不变。
8. **3.75s vs 4–15s / 5s guard**：LineartAnime 例子 90 帧（3.75s）低于官方
   4s 下限，也被 diffusers 5s guard 拒绝过；要保留这个 LoRA 例子就必须
   显式做特例，不能以为通用 pipeline 会接受。
9. **预处理延迟**：旧的 CUDA NF4 prompt builder 有 ~6.5min 记录；当前 native
   4-reference media-pack encode 实测 231.4s（Qwen 98.3s、image VAE 8.3s、
   两个 video VAE 56.5/54.1s、两个 audio 2.9/1.9s）。相对 full20 1783.5s 约 13%，
   仍值得做 cache/常驻服务优化。
10. **H3-Context-IR**：官方 hosted、不开放；本 TODO 只处理用户给定 prompt，
    不等价于官方完整质量流程。需要单独决定是否用 API。
11. **音频 reference**：native audio VAE encoder 已实现，media-pack 已支持参考
   音频；4-reference full20 已验证 1.0 condition timestep、40-slot AdaLN package
   和 reference audio pin。仍需注意不同采样率/音频重采样与 HF 的媒体保真。
12. **多 reference 顺序/顺序不变性**：full attention 对顺序理论上不敏感，
   但 AdaLN tag/timestep、position rotary 和 target/reference 相对时间并不
   置换不变；必须用实际 layout 和高层语义测试，而不是只做置换测试。
   **2026-12-27：** layout/tags/positions/indices 与 diffusers 对拍通过；
   高层语义/输出与 SGLang/diffusers 的逐项比较仍未做。

## 9. 实验清单（P0 先做，量测后再排工期）

- [ ] E1：在当前 CUDA 4070 Ti 上重跑 Ref2VA prompt builder（输出到临时目录），
      记录 51 层 NF4 的 wall time、峰值显存、峰值 host RAM。
- [ ] E2：在 4070 Ti 上试 BF16 streaming（不常驻 51 层），记录是否能在
      16GB 下运行 16128 patch 的 vision + 4113 token 语言段；与 NF4 的时间/
      显存/embedding 对比。
- [ ] E3：在单张 Arc A750（7.5GB）上试视频 vision tower（16128 patches，
      只跑 vision，不跑 51 层），记录 OOM/time/attention backend；这是决定
      “全 XPU”路径的关键。
- [ ] E4：测当前 reference video VAE encode、layout、schedule、noise
      分别耗时/显存；区分 VAE 与 Qwen3-VL。
- [ ] E5：用现有 A750 的 T2VA/I2VA streaming 工具确认文本/图像路径仍然
      可复现；不要在没有测量的情况下把它们合并到一个进程。
- [ ] E6：实现一个最小 `pack` 和 runtime `--input-pack` 原型，先只跑
      step 0，再跑 rollout；确认 `--case` 不受影响。

## 10. 文件地图

- 现有 fixture builders：
  - [`../fixtures/h3/build_ref2va_prompt.py`](../fixtures/h3/build_ref2va_prompt.py)
  - [`../fixtures/h3/build_ref2va_case.py`](../fixtures/h3/build_ref2va_case.py)
  - [`../fixtures/h3/ref2va_common.py`](../fixtures/h3/ref2va_common.py)
  - [`../fixtures/h3/build_fixtures.py`](../fixtures/h3/build_fixtures.py)
  - [`../fixtures/h3/README.md`](../fixtures/h3/README.md)
- 已有 XPU 文本/vision 工具：
  - [`../fixtures/h3/tools/stream_text_encoder.py`](../fixtures/h3/tools/stream_text_encoder.py)
  - [`../fixtures/h3/tools/stream_resume.py`](../fixtures/h3/tools/stream_resume.py)
  - [`../fixtures/h3/tools/stream_vision_encoder.py`](../fixtures/h3/tools/stream_vision_encoder.py)
  - [`../fixtures/h3/tools/stream_vision_chunk.py`](../fixtures/h3/tools/stream_vision_chunk.py)
- 当前 Ref2VA fixture/结果：
  - [`../out/case-Ref2VA-lineart/README.md`](../out/case-Ref2VA-lineart/README.md)
  - [`../out/ref2va_lineart/README.md`](../out/ref2va_lineart/README.md)
- runtime：
  - [`src/audio_encode.cpp`](src/audio_encode.cpp) / [`src/audio_encode.h`](src/audio_encode.h)（P0-3 audio encoder）
  - [`test/audio_encoder_test.cpp`](test/audio_encoder_test.cpp)、[`test/audio_encoder_refs.sh`](test/audio_encoder_refs.sh)、[`test/ref/audio_encoder/`](test/ref/audio_encoder/)（audio 固定张量对拍）
  - [`tools/audio_encoder_ref.py`](tools/audio_encoder_ref.py) / [`tools/audio_encoder_inputs.py`](tools/audio_encoder_inputs.py)、[`AUDIO_ENCODER.md`](AUDIO_ENCODER.md)
  - [`src/phase_encode.cpp`](src/phase_encode.cpp) / [`src/phase_encode.h`](src/phase_encode.h)（P0-4 encode phase）
  - [`run_encode_phase.sh`](run_encode_phase.sh)、[`PHASE_ENCODE.md`](PHASE_ENCODE.md)
  - [`test/phase_encode_compare.py`](test/phase_encode_compare.py)（P=1/P=4 phase 输出对拍）
  - [`src/vae_encode.cpp`](src/vae_encode.cpp) / [`src/vae_encode.h`](src/vae_encode.h)（P0-3 video encoder）
  - [`kernels/vae_enc.cl`](kernels/vae_enc.cl)（reflect pad / GroupNorm+SiLU / residual add）
  - [`test/vae_encoder_test.cpp`](test/vae_encoder_test.cpp)、[`test/vae_encoder_refs.sh`](test/vae_encoder_refs.sh)、[`test/ref/vae_encoder/`](test/ref/vae_encoder/)（固定张量对拍）
  - [`tools/vae_encoder_ref.py`](tools/vae_encoder_ref.py)（diffusers reference）、[`tools/vae_encoder_inputs.py`](tools/vae_encoder_inputs.py)（fixture 输入）
  - [`VAE_ENCODER.md`](VAE_ENCODER.md)（实现/验证/限制）
  - [`src/real.cpp`](src/real.cpp)（`RealCase::load` / `begin_step`）
  - [`src/real.h`](src/real.h)
  - [`src/real_card.cpp`](src/real_card.cpp)（`video_runs`）
  - [`src/real_main.cpp`](src/real_main.cpp)（VAE decode geometry）
- SGLang 参考：
  - [`configs/sample/minimax_h3.py`](../sglang/python/sglang/multimodal_gen/configs/sample/minimax_h3.py)
  - [`configs/models/encoders/minimax_h3_qwen3vl.py`](../sglang/python/sglang/multimodal_gen/configs/models/encoders/minimax_h3_qwen3vl.py)
  - [`runtime/models/encoders/minimax_h3_qwen3vl.py`](../sglang/python/sglang/multimodal_gen/runtime/models/encoders/minimax_h3_qwen3vl.py)
  - [`runtime/pipelines_core/stages/model_specific_stages/minimax_h3/`](../sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/)
  - [`runtime/platforms/xpu.py`](../sglang/python/sglang/multimodal_gen/runtime/platforms/xpu.py)
- 官方模型说明：
  - `/mnt/dache/models/MiniMax-H3/README.md`
  - `/mnt/dache/models/MiniMax-H3/text_encoder/config.json`
  - `/mnt/dache/models/MiniMax-H3/vae/config.json`
  - `/mnt/dache/models/MiniMax-H3/audio_vae/config.json`
- 旧计划：`TODO_18_ref2va.md` §5.3 / P2；本文是其扩展和具体化。

## 11. 2026-12-25 决策后的 native P0（算子 + 模型并行）

详细调研、内存表、算子和并行分析见
[RESEARCH_native_input_encoders.md](RESEARCH_native_input_encoders.md) 与
[RESEARCH_native_encoder_budgets.md](RESEARCH_native_encoder_budgets.md)。
本节只列实现入口；P0 范围是 **Qwen3-VL text/vision + video/audio VAE encoder
的算子和模型并行**，暂不要求 raw media/tokenizer/layout 的完整端到端。

### P0-0：内存/并行原型

- [x] **已定 A+tDP（text A Ulysses + vision temporal DP）**；支持 **P=2–8**；
      text 权重/embedding replicated、token 序列切分 + QKV/O host A2A、**no text
      all-reduce**；vision 不切 heads，按 temporal patch 平面调度（详见
      [RESEARCH_native_input_encoders.md](RESEARCH_native_input_encoders.md) §6.2/§6.5）。
      vision 每卡完整 tower、full 16 heads，**no vision TP/A2A/all-reduce、无每层
      K/V exchange**，最终 gather pooler + 3 deepstack。vision 权重/mergers 完整
      replicated。text A 的 A2A/QKV/O 布局和 padding 已按 Ulysses 实现并验证（P=1–4）；
      vision 每卡只做分到的 t 平面。W1 `t=4` 四路；W2 15s 视频 + 9 图共 24 个 t 平面；P=8 单
      `t=4` 只有 4 个 vision 任务活跃（text 仍 8 卡）。P=8 需要 8 张卡（当前 4 张
      只能验证 P=2/4；2026-12-25 实现后 P=1,2,3,4 已硬件验证，P=5–8 代码路径支持但未硬件验证）。
- [x] cinfba text 权重 loader（50 层 + vision + embedding）和 phase 管理：
      36.64 GiB text package 不能和 26.92 GiB DiT package 同时常驻；实现卸载/重载。
      **2026-12-26 进度：50 层 + vision 的 cinfba escape 包 + loader 已实现
      （`out/qwen3vl_w.cinfba`, format v4, 36.64 GiB, 12.2237 bpw）；当时 embedding
      仍 BF16（1.449 GiB）。2026-12-27：phase manager/卸载重载已由 P0-4
      实现；随后 v4 package 加入 cinfba embedding 行解码（1.19 GB，H=56），
      `build_text_embeds` 不再读 checkpoint embedding；P=4 4113-token prompt
      与旧 BF16/v3 路径逐位相同。本项已闭环。**
- [x] P 卡 per-layer cinfba weight fetch、text A 权重/embedding replicated、
      vision 每卡完整 tower、host 内存预算；text A A2A + vision feature gather 实现。
      **2026-12-26 进度：text 每层 4 个 cinfba stream（含 escape sidecar）的
      per-layer fetch、vision 每卡完整 cinfba tower、text A A2A 和 vision feature
      gather 已实现；当时 embedding 仍 BF16。2026-12-27：P0-4 实测 stage 释放后 VAE/DiT 可复用同一
      进程；15s 单视频 Qwen phase 的 host VmHWM 36.79 GiB、device peak 9.69 GiB；
      v4 embedding 后同 4113-token phase HWM 35.73 GiB；W2 24 平面 full Qwen
      phase P=4：device peak 13.66 GiB、host VmHWM 37.96 GiB、115.62s，见 P0-2。**
- [x] 固定测试 tensor 的独立 encode 入口（不需要 tokenizer/media；先验证算子/并行）。

### P0-1：Qwen3-VL text

- [x] token embedding、RMSNorm（5120，eps 1e-6）、QKV/O（8192/1024/1024→5120）、
      q/k norm（128）、mrope（interleaved [24,20,20]）、causal GQA（64Q/8KV）、
      SwiGLU（25600）、deepstack（language 0/1/2 注入）、multimodal scatter。
- [x] **text A（Ulysses）**：text 权重/embedding replicated；token 序列切分；
      QKV/O host-staged A2A；attention full sequence + local heads；**无 text
      all-reduce**；causal mask；P=2–8；text A2A layout/padding 按 Ulysses 确认；
      P 卡 vs 1 卡数值一致性。**实现：`src/qwen3vl_text.cpp`；P=1,2,3,4 已验证
      （T2VA 26-token / I2VA 1935-token / Ref2VA 4113-token，P=1 与 P=2/3/4 对
      HF 的指标一致）；P=5–8 代码路径未硬件验证。2026-12-26：GEMM 权重已改用
      cinfba **escape** package；T2VA 0.41%、I2VA 0.90%、Ref2VA 2.54%，全部
      tight（旧 clamp 包 0.50%/15.98%/5.85% 已取代）。**
- [x] **GQA attention 算子**：按 [SPEC_gqa_attention.md](SPEC_gqa_attention.md) 实现
      （full sequence + local heads；Q-head/KV group 映射待按 Ulysses A2A 重新确认；
      causal/padding；BF16 输入、FP32 softmax）。
      kernel 在 `cheapattention-intel-xe_hpg/release/xe_hpg/out_gqa/gqa_whole_def.bin`；
      运行时 wrapper 在 `src/gqa_attn.*`、打包核 `kernels/gqa_pack.cl`；验证见
      `rt/GQA_ATTN.md` 与 `cheapattention-intel-xe_hpg/release/GQA.md`。**2026-12-25
      已接入 `src/qwen3vl_text.cpp`（QKV/qk-norm/mRoPE/out_proj、QKV/O A2A、
      text A 无 all-reduce）；P=1 map 也已加到 GQA wrapper/测试。**
- [x] 输出 `[n_text,5120]` f32（无 final norm/lm_head）；和 BF16 参考对拍：
      T2VA 26-token、Ref2VA 4113-token。**默认输出 BF16 bits；`output_f32` 可
      直接填充 `[n_text,5120]` f32。BF16 权重参考：T2VA 0.41%、I2VA 0.90%、
      Ref2VA 2.54%；escape cinfba package：0.41% / 0.90% / 2.54%（tight）；
      旧 clamp package 0.50% / 15.98% / 5.85%。**
- [x] 核对 diffusers helper 的 51 层加载 vs SGLang 50 层：有效输出应是 50 层。**已确认；HF `output_hidden_states` 默认把最后一项 tie 到 post-final-norm，参考生成需 `tie_last_hidden_states=False`。**

### P0-2：Qwen3-VL vision tower

> 2026-12-25 决策：采用 vision tDP（无损；按 temporal patch 平面切）。
> Qwen3-VL vision attention 的每个 temporal patch 平面是独立 `h*w` 段，跨 t 无
> attention。tDP 已实现并接入 vision tower（见 [QWEN3VL.md](QWEN3VL.md)）。
> 必须保持全局 h,w、t 顺序和 text 原始 grid/M-RoPE；切点对齐 `temporal_patch_size=2`。

- [x] patch embed（Conv3d 可展开为 GEMM）、position embedding interpolation、
      LayerNorm（1152/4608）、GELU（MLP tanh；merger exact）、vision 2D RoPE、
      **每 temporal patch 平面一个 `h*w` 段的 full attention**（16 heads，head_dim 72；
      跨 t 无 attention）、MLP、patch merger、deepstack mergers。
- [x] vision **tDP（已选）**：每卡完整 vision tower、full 16 heads；不切
      QKV/attention/proj/MLP；每 temporal patch 平面一个 `cu_seqlens`（`h*w` 段）；
      patch/position/embedding + pooler/3 deepstack mergers 完整保留；
      **无 vision A2A/all-reduce、无每层 K/V exchange**；最终按 t 顺序 gather
      pooler + 3 deepstack；deepstack 注入 language 0/1/2。
- [x] **tDP 调度/验收**：W1 `t=4` 四路；W2 24 个 t 平面；P=2/4/8 的负载和顺序；
      全量 `[t,h,w]` vs t-split 的 pooler/deepstack 对拍；保持原始 text grid/M-RoPE。
      **进度（2026-12-26）：W1 t=4、synthetic t=15（15 个平面）、P=4 已完成并对拍；
      P=1/2/3/4 均通过。2026-12-27：W2 24 平面（9 images + 15s video）已测，
      P=4 vision 对拼接 HF reference 通过，P=1/P=2/P=4 pooler+deepstack 逐位相同；
      P=4 全 W2 Qwen phase device peak 13.66 GiB、host VmHWM 37.96 GiB。
      P=5–8（含 P=8）按用户决定本阶段不做，代码路径仍未硬件验证。vision GEMM bias
      epilogue + LayerNorm barrier 后 image P=4 pooler 5.32%（P=1=P=4）、
      end-to-end image P=4=P=1 27.82%（旧独立 bias 77.17%）；text P=1/P=4 指标完全
      一致；image/synthetic video repeat 跨进程逐位相同，15s/Ref2VA repeat 也 bit-exact，multi-task video repeat
      也 bit-exact。**
- [x] **vision attention 微基准**：S=4032、16 heads、D72→128 pad（Q×4/3）已测；
      16 heads×1 segment ~2.3 ms/层、96 head-segments ~12.58 ms/层；27 层 W1/W2
      每卡 ~62/~340 ms；effective ~32–36 TF/s/card。见 `.tmp/vision_attn_bench_*.log`
      与 `RESEARCH_vision_temporal_dp.md` §5.4。
- [x] **vision gather / text allreduce 微基准**：gather W1/W2 22.7/131.6 ms；
      text allreduce host-sum AVX2 NT 1.64/8.46 s（scalar 1.71/8.81；100 calls，
      W1/W2；copy-only 0.91/5.13 s），旧模型 0.70/4.10 s 约低 2.1–2.4×。AVX2 普通
      store 无收益；NT 只把 host sum 27→23.5 ms。host 路径无 D2H/H2D 重叠；
      ~16 线程足够。见 `.tmp/vision_gather_*.log`、`.tmp/allreduce_*.log` 与
      `RESEARCH_vision_temporal_dp.md` §5.5。
- [x] **text A2A 微基准**：P=4 每卡一线程、peer-send；text A2A W1/W2 225.2/1,182.2 ms，
      text+vision A2A 351.5/1,920.5 ms；A provisional **W1≈5.55 s、W2≈12.93 s**（tDP
      3.81/16.55）。历史对比：W1 tDP、W2 A 更快；但 text A+vision tDP (A+tDP)
      更优，最终统一 A+tDP。
- [x] **W2 方案确认**：最终决定所有 workload 使用 **A+tDP**；W1≈5.45 s、
      W2≈12.32 s；W1 比历史 tDP 慢约1.6 s，W2 快约4.2 s。A2A 仅测 host 传输，
      未含 cinfba 压缩、布局/同步和 kernel。
- [x] **先核对 deepstack 注入层**：HF/SGLang 当前是 language 0/1/2，不是
      8/16/24；现有 XPU I2VA 工具若用了 8/16/24，其 fixture 需重生成/复核。
      **已按 0/1/2 实现并验证。**
- [x] 对拍：image 1008 tokens；90-frame video 16128 patch / 4040 token；
      15s video 60480 patch / 15120 token 压力测试。**2026-12-25：image 1008、
      actual Ref2VA video 16128/4040、synthetic 15s video 60480/15120 均通过
      （P=4；15s 为 synthetic，非真实内容）。escape package：pooler
      5.15-5.93%/5.35%/5.16%/10.45%（image/synthetic video/15s/actual
      Ref2VA；image 为跨进程范围），deepstack 1.4-6.9%；BF16 tower
      5.3%/5.4%/5.4%/10.3%。cinfba GEMM 本身精确；fc2 的 gemmstone/JIT-Xe
      worddiff 不改变 image；vision LayerNorm 输入 stale-cache + 新 rope72 解释 5.3 vs 5.46。**
- [x] deepstack 注入、vision `cu_seqlens`、GQA/head_dim 72 正确性。**已由 vision/text tower 对拍验证。**

### P0-3：VAE encoders

- [x] video encoder：**第一版全 FP32**；causal Conv3d 直接用 **oneDNN 3D
      convolution** 算（不引入 TF32/FP16）；GroupNorm（per-frame）、SiLU、
      ResnetBlock3d、Downsample3d、reflect/temporal pad、temporal chunk
      17/token_drop 3、posterior seed 42 + f16 cast + normalize。
      **官方 tiling 256/64 是默认参考语义**（released frames 是 blended-tile
      的结果；关掉 tiling 会改变输出），不是显存不足才启用的 fallback；必须按
      官方 tile 几何/overlap 和线性 blend 实现。（A750 无 TF32 XMX；第一版不做
      TF32，统一 FP32。）
      **2026-12-27 实现：`src/vae_encode.cpp`/`vae_encode.h` + `kernels/vae_enc.cl`；
      oneDNN `convolution_direct` FP32、strict/deterministic；GroupNorm+SiLU、
      reflect pad、temporal 17/token_drop 3、256/64 tiling + diffusers `_stitch_tiles`
      顺序（raw neighbor 线性 blend）、posterior seed42 -> f16 -> mean/std normalize。
      固定张量入口 `build/vae_encoder_test`；test 与数字见 `VAE_ENCODER.md`。**
- [x] audio encoder：FP32 Conv1d/weight_norm、Snake1d、dilated residual、
      stride downsample、pre_block LayerNorm/GeGLU/causal attention/head
      mean-pool/adaptive pool、mean_proj；stereo batch、32kHz、hop 800。
      **2026-12-27 实现：`src/audio_encode.cpp`/`audio_encode.h` + `kernels/audio.cl`
      的 `aud_im2col_s`/`aud_snake1`；weight_norm 折叠、Snake1d、dilation 1/3/9
      residual、stride 2/4/4/5/5、causal attention + GeGLU pre_block（host FP32）、
      mean_proj；输入 [B,samples] 32kHz、右 pad 到 800。固定张量入口
      `build/audio_encoder_test`，测试与数字见 `AUDIO_ENCODER.md`。**
- [x] **已确认：video VAE decoder 保持现状（当前 runtime f16），audio decoder
      f32；本次不改。**
- [x] 对拍：image/90-frame video reference latent；audio reference mean；
      tiling/blending 一致。
      **2026-12-27 进度：video 已完成。768x1344 keyframe 对 CPU FP32 diffusers：
      moments rel 5.61e-7 / latent rel 1.85e-5；CUDA FP32 reference 本身与 CPU
      差 6.74e-3，native 与之在该 spread 内；90x768x1344 full Ref2VA 对 CUDA
      reference latent rel 5.24e-3（`out/case-Ref2VA-lineart/reference_latents.npy`
      同值）。小而完整的 90-frame temporal 用例 `video90` 为 rel 4.52e-4。
      **2026-12-27 补充：audio 已完成。3.75s example_1 audio（实际 120832 samples，
      pad 到 121600，T=152）对 CPU FP32 diffusers mean rel 2.00e-6 / rows rel
      2.42e-6；15s（480000 samples，T=600）mean rel 3.85e-6 / rows rel 4.67e-6。
      CUDA FP32 reference 与 CPU 的 spread 分别为 1.56e-3 / 2.24e-3；native 在 CPU
      一侧，差异来自 cuDNN/oneDNN 累积顺序。**
- [x] 4 卡并行；audio encoder 单卡/CPU。**并行语义（已确认）**：video encoder
      是纯 causal 3D CNN，没有 attention；官方 `_encode` 按 `clip_length=17`
      帧 chunk 独立编码，`_encode_clip` 在 tiling 下把每个 spatial tile 也
      独立跑 `quant_conv(encoder(tile))`，temporal chunk 与 spatial tile 之间
      没有跨块依赖，不需要 all-reduce，因此可以把这些 official units 任意
      分给 4 卡。但必须保留官方 `clip_length=17`、tile 256/overlap 64、
      `_stitch_tiles` 线性 blend 和最后 `token_drop=3`；"随便切"指调度这些
      official units，不是改 chunk/tile 几何。
      **2026-12-27 进度：video 已完成 4 卡 dynamic unit 调度；keyframe/video22 的
      P=1 与 P=4 输出逐位相同；90-frame full 在 4 卡运行 ~54 s encode（168 units）。
      audio encoder 已实现，单 A750 Conv1d trunk + host FP32 pre_block；15s 音频
      ~4.3 s Conv1d / ~0.54 s pre_block。**

### P0-4：集成与规模报告

- [x] 把 text A / vision tDP / VAE encoder 接进同一 `rt` 可执行文件的 phase 流程；
      释放/重载权重；text A A2A + vision feature gather；和 DiT Ulysses 并行切换。
      **2026-12-27 实现：`rt --encode-phase`（`src/phase_encode.*`）在同一进程依次跑
      Qwen3-VL vision tDP → text A → video/image VAE → audio VAE；Qwen package/
      checkpoint 用作用域释放并对 15 个文件做 `POSIX_FADV_DONTNEED`，
      之后 VAE 阶段复用同一个 Level Zero context，结束时 `Ze::shutdown()`。
      `--encode-phase --real` 接着加载 DiT/Ulysses；实测一个进程内 encode 87.6s +
      DiT prelude 105.9s + 1 block/1 step 2.7s，总 197.2s，能完整切换。固定张量
      输出见 `PHASE_ENCODE.md`。**
- [x] P 卡 vs 1 卡/CPU 参考一致；text A A2A + vision gather/tDP 顺序正确性；记录峰值显存、
      host RAM、时间。
      **2026-12-27 实测：Ref2VA 固定 presentation（4113 tokens，其中 4032 vision、50 层）
      P=4 与 P=1 的 `prompt_embeds` 逐位相同；P=4 Qwen phase 52.3–76.7s，
      device peak 4.92 GiB、pinned 0.30 GiB、host VmHWM 36.0–36.2 GiB。VAE 输出
      对 native reference：image latent rel 1.85e-5、video 4.52e-4、audio mean
      2.00e-6 / rows 2.42e-6。phase 日志和 `phase.json` 记录各阶段时间与
      device/pinned/host 峰值。**
- [x] 4s/15s target、15s reference 的容量验证（OOM 也记录）；已有实测见预算
      报告 §5：15s T2VA target 单独 26.69 GiB/90.5s per step。
      **v1 不支持 15s target + 15s reference**；未来见 §12。
      **2026-12-27 补测 15s reference（固定张量，15s synthetic vision）：Qwen 15s presentation（15294 tokens、
      15120 vision、50 层）在 4 卡上 92.56s，device peak 9.69 GiB、pinned 1.06 GiB、
      host VmHWM 36.79 GiB，未 OOM；Qwen vision 15s 单独 14.98s/3.74 GiB RSS、
      四路 rel 0.054/0.014/0.029/0.042；video VAE 362×768×1344（重复参考帧构造的 synthetic 15s）→ [24,107,48,84]，
      encode 195.96s、总 208.45s、RSS 8.78 GiB；audio 15s 见 P0-3。4s target 仍未
      单独 fixture，沿用预算报告按 5s 推断；15s T2VA target 结果不变。**
- [x] 不依赖 Python/CUDA（P0 内用固定测试 tensor 即可）。
      **`rt --encode-phase` 的运行期只读固定 `.npy` 和 native package/checkpoint；
      15s Qwen 固定 presentation 的 ids/positions 由脚本离线生成后落盘，运行期不调用
      Python/CUDA。**

### P1（P0 后紧随）：raw 输入与多参考

- [x] Qwen2 tokenizer（native BPE）/ Qwen3VL processor / H3 presentation；
      **2026-12-27 完成（库级）：** `src/h3_tokenizer.cpp`（原生 Qwen2 BPE +
      added tokens；ICU 只做 NFC/Unicode 分类）、`src/h3_presentation.cpp`
      （labels/vision blocks/tags/mm/visual_pos + Qwen3-VL mRoPE + 2fps block
      sampling）、`src/h3_processor.cpp`（BF16 normalize、2fps 采样、temporal
      pad、Qwen patch 顺序、grid/smart_resize 校验）。对拍：30 个 tokenizer
      cases、3 个 presentation cases；T2VA/I2VA/Ref2VA 的 ids/positions/mm/
      visual_pos 逐位相同（Ref2VA 4113=73 text+4040 vision）；processor 的
      synthetic image/video 与 Ref2VA 90×768×1344 → `[4,48,84]` 的 BF16 pixels
      与 HF processor 逐位相同。见 [H3_FRONTEND.md](H3_FRONTEND.md)。
      media/FFmpeg 预处理见下一项；raw request 现通过 `--media-pack` 接入。
- [x] 图片/视频/音频 media front-end；**FFmpeg 不链接**，由脚本调用
      `ffmpeg` 预处理；`rt` 接收 frames/audio；**含 processor 的 bicubic
      resize（脚本侧，ffmpeg bicubic 近似 torchvision）**；
      **2026-12-27 完成：** `rt/tools/h3_preprocess.py`（外部调用；decode/
      24fps/canvas/2fps Qwen sampling/processor resize/audio truncate+resample/
      manifest/hash）与 `rt --media-pack`（`src/h3_media_pack.cpp` +
      phase 接线：native tokenizer/presentation/processor + Qwen/VAE 编码）。
      实测：Ref2VA 90×768×1344 的 24fps frames 与 `.tmp/ref2va/ref_frames.rgb`
      逐位相同；media pack 的 Qwen phase `prompt_embeds` 与固定 P0 输出逐位
      相同；video VAE latent 对 `reference_latents.npy` rel 5.22e-3（与 P0
      一致）；audio example_1 → 120000 samples 截断与参考前缀逐位相同，audio
      VAE mean/rows rel 2.00e-6/2.42e-6；T2VA 与单图 reference pack 也跑通。
      见 [MEDIA_PACK.md](MEDIA_PACK.md)。**2026-12-27 更新：** encode phase 已支持
      多 visual/audio reference 并写 `minimax_h3.input_pack/v1`；多参考 layout、
      target geometry、schedule/RNG 已 native 化（见 [INPUT_PACK.md](INPUT_PACK.md)）。
      fl2va/i2va keyframe、target.auto、VAE decoder 空间 tile 已完成。
- [ ] media 预处理与 HF/diffusers 的逐位对齐（若需要）：image reference 的
      ffmpeg LANCZOS vs PIL LANCZOS、长视频 processor 的 ffmpeg bicubic vs
      torchvision bicubic、audio 的 ffmpeg vs torchaudio 重采样；当前 32kHz
      源与 3.75s video 已验证，其余未做 golden。
- [x] multi-reference/audio packed layout、token tags/positions、condition
      timesteps、update mask；**2026-12-27：** `h3_layout.*` 原生 builder +
      `h3_input_pack.*`；reference visual/audio rows 在 schedule 中 pin，
      `RealCase` 用 `video_of`/`audio_of` 与 runs 映射。
- [x] target 4–15s 几何/schedule/RNG/noise；**2026-12-27：** `h3_preprocess.py`
      做 24fps / `17n+5` / 32 对齐 / short_edge/aspect；`h3_layout.h` 做
      PyTorch float32 schedule、condition noise mix 和 AVX2 MT19937 RNG；
      `h3_input_pack_test` 对 Ref2VA fixture 逐位通过。VAE decoder 空间 tile
      已由 target latent 几何派生。
- [x] runtime 多参考布局、reference audio rows、VAE decode skip/gen；**2026-12-27：**
      `RealCase` 读 input pack，多 reference runs/audio rows 与 target 起始行
      显式；1-block、2-step 和 **full 20-step** multi-ref 均通过（20/20
      anchors moved 0；输出 `out/multi_ref_full20/`）。
- [x] raw request → media pack → encode → input pack → full 20-step DiT → decode：
      multi-ref 3.75s/90 已完成（separate documented invocations；full20 1783.5s）。
- [ ] 15s target 的最终性能方案。
      **2026-12-28：** 15 s target 已从之前的 1-step 容量探针扩到完整 49 步
      full real + video/audio decode：362 frames/1344×768、T=107、audio T=603、
      S_real=109,599→109,696、cache budget 0.00 GiB、step 92.4–92.5 s、
      prelude 7.3 s、video decode 51.6 s、audio decode 3.3 s、total 4592.2 s，
      49/49 anchors moved 0（deterministic fix rerun；pre-fix 4595.6s 仅历史
      对比）。性能和显存优化方案仍未做。

## 12. Future（v1 之后；v1 明确不支持 15s target + 15s reference）

- [ ] **加卡**：支持更多卡/更大 aggregate memory（例如 8 张，P>8 或
      8 卡的更细 sequence split），先重测 15s target + 15s reference 的
      DiT 容量；当前机器 4 卡，v1 只验证 P=2/4，P=8 的代码路径要有但不能
      假设已验证。
- [ ] **latent 常驻 cinfba 格式**：把 packed target/condition 的 video/audio
      latent 行以 cinfba 12-bit 常驻 GPU（或分层缓存），在使用时解码；
      目标是在 4 卡上降低 15s+15s 的激活/序列内存。需要测显存收益、
      decode 开销、数值影响，并决定是否作为 package/缓存格式。
- [ ] 若加卡后仍不够：研究 sparse attention 或更细的序列分块；官方
      sparse attention 未发布，作为独立研究项，不阻塞 v1。
- [ ] 15s target + 15s reference 的参考 fixture（Qwen3-VL prompt + 15s
      reference VAE latent + 15s target）尚未建立；上述实验需要先补。
- [ ] P=5/6/7 的 head padding/ceil 路径和 P=8 的并行正确性需要硬件验证。
