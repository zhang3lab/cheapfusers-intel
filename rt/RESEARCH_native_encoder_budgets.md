# RESEARCH — Native encoder A/B 预算与 4–15s 容量报告

> 日期：2026-12-25  
> **2026-12-25 vision 修订**：Qwen3-VL vision attention 的每个 temporal patch 平面是独立
> `cu_seqlens` 段（段长 `h*w`），跨 t 无 attention；按 t 切是**无损**的，不需要
> K/V all-gather。§4.3/§4.4/§4.11 的 vision FLOPs 和时间已按此修正；旧
> 45.6T/0.51P/505T 与“t-slice 近似 vs 精确”分类作废。详见
> [RESEARCH_vision_temporal_dp.md](RESEARCH_vision_temporal_dp.md)。
> 决策（2026-12-25 最终）：接受 streaming；权重可用 cinfba；**所有 workload 使用
> A+tDP = text A（Ulysses）+ vision temporal DP（tDP）**；P=2–8。text 权重/embedding
> replicated，text QKV/O 走 host-staged A2A；vision 每卡完整 tower（0.832 GiB）、按
> temporal patch 平面切、不 TP、无 vision A2A/all-reduce，最后 gather pooler +
> 3 deepstack。**没有 text all-reduce**；A+tDP **W1≈5.45 s、W2≈12.32 s**（§4.15）。
> VAE 第一版全 FP32，video encoder 用 oneDNN 3D convolution 直接算；第一版不支持
> 15s target + 15s reference；多参考/参考音频 runtime layout 放 P1；媒体用脚本调用
> ffmpeg 预处理，不链接 FFmpeg。text B、vision B、text A+vision A 均保留为历史/对照。**
> **决策已冻结**：A+tDP 为最终基线；后续 text/vision 实现细节不再作为决策点。
> **Step-1 实测（2026-12-25）**：历史 text B allreduce W2 8.5 s、text A A2A W2
> 1.18 s、vision gather W2 0.13 s。按实测，W1 tDP 3.81 s 虽快于 A+tDP 5.45 s，但最终决定
> **所有 workload 统一 A+tDP**；W2 A+tDP 12.32 s 明显优于 tDP 16.55 s。见
> §4.13–§4.15。
> 相关：[RESEARCH_native_input_encoders.md](RESEARCH_native_input_encoders.md)、
> [RESEARCH_vision_temporal_dp.md](RESEARCH_vision_temporal_dp.md)、
> [TODO_20_self_contained_inputs.md](TODO_20_self_contained_inputs.md) §11/§12  
> **这是纸面预算 + 已有实测数据；不是新实现后的性能承诺。** 所有计算在
> `/mnt/dache/cheapfusers` 的当前 4×A750 上；有效算力/带宽用的是现有 DiT
> 实测校准值，Qwen3-VL 的实际 kernel 效率可能更低。

## 0. 结论摘要

1. **权重**：Qwen3-VL 文本/vision 用 cinfba 12-bit（1.5 B/value）时约 **35.98 GiB**
   （50 层 text 34.06 + vision 0.83 + embedding 1.09；若 embedding 保留 BF16，
   约 36.34 GiB）。仍然比 4×A750 的 **30.16 GiB** 大，必须逐层 streaming；
   host text package 35.98 GiB + 当前 DiT package 26.92 GiB ≈ **62.9 GiB > 62 GiB**，
   所以 **host 侧也必须 phase，不能同时常驻**。
   **2026-12-27 实测 v4 package：36.64 GiB**（text layers 34.697 + embedding
   1.109 + vision 0.835，escape sidecar 0.671；12.2237 bpw，含 token embedding）；
   BF16 embedding 不再读取。
2. **并行决策（最终）**：本报告比较过 A（text+vision 全 Ulysses）、B（text+vision
   全 TP）、B-hybrid（text B+vision A）、tDP（text B+vision tDP）和 A+tDP
   （text A+vision tDP）。**2026-12-25 最终决定：所有 workload 使用 A+tDP**：
   - text A（Ulysses）：text 权重/embedding replicated；text QKV/O 走 host-staged
     A2A；**没有 text all-reduce**；每卡权重合计仍 35.98 GiB（text 34.06 + embedding
     1.087 + vision 0.832）。
   - vision tDP：每卡完整 vision tower（0.832 GiB）、按 temporal patch 平面切、
     不 TP、无 vision A2A/all-reduce；最后 gather pooler + 3 deepstack。
   - 按实测 collectives：A+tDP **W1≈5.45 s、W2≈12.32 s**（§4.15）。W1 的 tDP
     3.81 s 更快，但最终不为 W1 单独保留 text B；W2 A+tDP 明显优于 tDP 的16.55 s。
   - 历史 A/B/B-hybrid/tDP 的纸面/实测数据保留在 §4.2/§4.8/§4.9/§4.11/§4.14/§4.15
     供对比；不再作为当前方案。
3. **容量**：15s target 单独（T2VA）已在 4 卡跑通：S=109,599、device 26.69 GiB、
   step 90.5 s（20 步约 30 min），但 cache budget 已降到 0。  
   15s target + 15s reference 的 S≈232k（约为当前 Ref2VA 3.75s 的 3.9×）；
   **v1 不支持该组合**；未来 TODO：加卡、latent 常驻 cinfba
   （[TODO_20](TODO_20_self_contained_inputs.md) §12）。
4. **精度**：**v1 VAE encoder 全 FP32**；video encoder 用 oneDNN 3D convolution 直接算；
   不使用 TF32。A750（Xe-HPG）本来没有 TF32 XMX（oneDNN/gemmstone 的 TF32
   DPAS 只对 Xe-HPC），因此不构成 v1 的阻塞。Qwen3-VL 仍 BF16 compute +
   cinfba weight；**video VAE decoder 已确认保持现状（f16），audio decoder f32；
   本次不改。**
5. **Step-1 attention 实测**：S=4032、16 heads、D72→128 pad（Q×4/3）下，
   16 heads ×1 segment ~2.3 ms/层、96 head-segments ~12.58 ms/层；27 层 W1/W2
   每卡 attention ~62/~340 ms。effective ~32–36 TF/s/card（padded ~57–63）。
   只替换 attention 后 tDP provisional **W1≈2.87 s、W2≈12.16 s**（这是历史
   text B+tDP 的中间值；当前 A+tDP 没有 text allreduce）。详见 §4.12 与
   [RESEARCH_vision_temporal_dp.md](RESEARCH_vision_temporal_dp.md) §5.4。
6. **Step-1 collectives 实测**：vision gather W1/W2 **22.7/131.6 ms**；text A A2A
   W1/W2 225/1,182 ms；text allreduce（历史 text B 用）W2 8.46 s。按这些实测：
   **当前 A+tDP W1≈5.45 s、W2≈12.32 s**；历史 tDP 3.81/16.55 s、A 5.55/12.93 s。
   **最终决定所有 workload 使用 A+tDP**（§4.15）。

## 1. 预算假设

| 项 | 取值/来源 |
|---|---|
| 卡 | 4×Arc A750，`torch.xpu` 每卡 7.54 GiB，总 30.16 GiB |
| host RAM | 62 GiB |
| 当前 DiT package | 26.92 GiB（cinfba 12-bit；ref2va/fl2va 均为 50 层） |
| 有效 BF16 算力 | **270 TFLOPS total**（由当前 DiT 实测 step 反推；见 §4.3）；另给 150 TFLOPS 保守值 |
| host→device 权重带宽 | 每卡 **~9 GB/s**（当前 fetch 实测 8.9–9.3 GB/s；4 卡约 36–37 GB/s aggregate） |
| 集合通信 | host-staged（当前没有任何 P2P；A2A/all-reduce 都按 host staging 计） |
| A 的 A2A 压缩率 | 用当前 DiT 实测：A2A tx 331.2 MB / raw QKV+O 2.165 GB = **0.153** |
| B 的 all-reduce | 2 个 all-reduce/layer（o_proj、down_proj）；旧纸面按 ring 1.5× tensor volume/card/次；**step-1 host-sum 实测约 3.25T/card/次，见 §4.13** |
| 权重 | text/vision 用 cinfba 12-bit（1.5 B/value）；embedding 默认也按 cinfba；VAE 保留 FP32 |
| 计算工作量 | W1=current 90-frame Ref2VA；W2=多图/视频的最大级别（24k vision/text tokens + 60k video patches + 9 images） |
| 未计 | VAE encoder/decoder、tokenizer/media、DiT、调度/同步、kernel 不效率；all-reduce 延迟已有 step-1 host-sum 实测（§4.13） |

**重要**：模型并行的计算量和显存都是“每卡 1/4 总 FLOPs”级别；A/B 的差异主要在
权重搬运和集合通信，不在 FLOPs。以下时间不是实测，是 sum(权重+集合+compute)
的分量预算；实际实现可能由 kernel 效率/同步决定。

## 2. 权重/存储预算

精确权重（safetensors；text 50 层 + vision + embedding，不含 lm_head/final norm）：

| 组件 | BF16 | cinfba 12-bit |
|---|---:|---:|
| 50 个 text layer | 45.41 GiB | **34.06 GiB** |
| vision tower | 1.109 GiB | **0.832 GiB** |
| text embedding | 1.449 GiB | **1.087 GiB** |
| **合计** | **47.97 GiB** | **35.98 GiB** |
| embedding 保留 BF16 时 | — | 36.34 GiB |

- 每层 text（cinfba）：**0.681 GiB**；vision 全部 0.832 GiB；embedding 1.087 GiB。
- A 方案每卡权重流量（replicated）≈ **35.98 GiB/prompt**；
  B 方案每卡（sharded）≈ **8.99 GiB/prompt**（embedding 若 replicated 为 9.81 GiB）。
- host text package **35.98 GiB** + DiT package **26.92 GiB** = **62.90 GiB**
  > 62 GiB；不能同时常驻；phase manager 必须在 text/vision 和 DiT 之间释放/重载。
- 4 卡 GPU 同时容纳全部 35.98 GiB 也不可能（B 的全 50 层分片为 8.5 GiB/card >
  7.54 GiB），所以无论 A/B 都必须逐层 streaming。
- VAE encoder 权重（FP32）：video ≈0.67 GiB、audio ≈0.32 GiB；与 text package
  不是同一 phase，量级小。

## 3. A/B 定义

**A（推荐保留的现有路线）**：Ulysses sequence/head parallel

- text：token 按行切 4 卡，attention 按 head 切，QKV/O 走 host-staged A2A；
- vision：patch token 按行切，attention 按 head 切；每个 temporal patch 平面的 `h*w`
  `cu_seqlens` 段；
- 权重 **replicated**，每个 card 每层 fetch 全层权重；BF16 compute，cinfba weight；
- 不需要 all-reduce/TP linear；
- 现有 DiT 也使用这套；不需要第二套并行模式。

**B**：tensor parallel

- text language layers 按 head/MLP 列切，4 卡各 1/4 权重；o_proj/down_proj 后
  all-reduce；attention 每卡处理自己的 Q/KV head，持有完整 token 序列；
- vision 这里按 **TP** 预算（权重按 head/MLP 切，full sequence/card + all-reduce）；
  若采用 SGLang 的 `vision_replicated=True`，vision 每卡做完整 patch（W1 16,128；
  W2 96,768），vision 计算变成 4×；这是 B-rep 变体，不纳入主表（§4.2 备注）；
- 需要新增 all-reduce、TP linear、TP attention/GQA；和 DiT 的 Ulysses 两套布局
  需要切换。

## 4. A/B 预算

### 4.1 每卡显存（encoder phase）

| 项 | A（Ulysses） | B（TP） |
|---|---:|---:|
| 当前 text layer 权重 | 0.681 GiB | 0.170 GiB |
| embedding（cinfba） | 1.087 GiB | 0.272 GiB（hidden-sharded）或 1.087（replicated） |
| vision 权重（cinfba） | 0.832 GiB | 0.208 GiB |
| **权重小计** | **2.60 GiB** | **0.65–1.47 GiB** |
| activation（W2 量级，粗估） | ~0.5–1.5 GiB | ~0.7–1.7 GiB |
| **per-card 峰值（粗估）** | **~3–4 GiB** | **~2–3.5 GiB** |

- **当前 A+tDP**：每卡 text A 权重 34.06 + embedding 1.087 + 完整 vision 0.832
  = **35.98 GiB**；activation 为 text A 的本卡 token/head 状态 + 本卡 t/P vision
  平面；最终 vision gather 后 output 仍会回到完整大小。权重仍 >7.54 GiB，必须
  streaming；见 §4.15。历史 tDP 的 10.433 GiB 仅作对比。
- **按层 streaming** 时 A/B 的 per-layer 权重+activation 都能放进 7.54 GiB；但
  常驻总量（A/A+tDP 35.98 GiB）放不下。这是 text/vision phase，DiT 不在同一 phase。
- A 的 vision 是 96,768/4 patch 每卡（W2）；B 的 vision 是 96,768 patch 每卡但
  heads/MLP 只有 1/4；显存近似，计算量相同（B-rep 则 vision 计算 4×）。
- 当前 DiT phase 在 15s target 时 per-card 约 6.7 GiB；**不能和 encoder phase 同时**。

### 4.2 权重与集合通信流量（每卡，每 prompt）

A 的 A2A 使用当前 DiT 的实测压缩率 0.153（text/vision 的实际 A2A 比例可能不同，
这是本报告最大的估算误差）；B 的 all-reduce 按 ring 1.5× tensor volume/次。

| workload | A：权重 GiB→GB | A A2A | A 合计 | B：权重 GiB→GB | B all-reduce | B 合计 |
|---|---:|---:|---:|---:|---:|---:|
| W0（text-only 26 tok） | 35.98→38.63 | 很小 | ~38.7 | 8.99→9.66 | ~0.04 | ~9.70 |
| W1（text 4113 + vision 16128） | 38.63 | 1.58 | **40.21 GB** | 9.66 | 9.33 | **18.98 GB** |
| W2（text 24k + vision 96,768 patch） | 38.63 | 9.31 | **47.94 GB** | 9.66 | 54.92 | **64.58 GB** |

- B all-reduce 的 54.92 GB/card 是 W2 的主要代价；A 因为 QKV A2A 是压缩/切片，
  在长序列反超。A 的权重 38.63 GB/card 是固定成本；B 的权重只有 9.66。
- 表中 B 用历史全 sharded 口径（8.99 GiB/card）；历史 vision B 的 embedding/mergers
  replicated 口径为 10.00 GiB/card（10.74 GB），W1/W2 每卡合计 20.07/65.66 GB，见 §4.9。
- 按 9 GB/s/card：W1 A 4.47 s、B 2.11 s；W2 A 5.33 s、B 7.18 s（历史 9.66 GB 权重；
  replicated 口径 65.66 GB →7.30 s）。
- 若 B 能改成 device P2P all-reduce（当前 runtime 没有），B 可显著改善；
  本报告按 host-staged。
- **Step-1 实测修正（2026-12-25）**：text B 的 host-sum allreduce W2 约 8.5 s
  （AVX2 NT；scalar 8.8 s；旧 1.5T/card 模型 4.1 s），W1 约 1.64 s（旧0.70 s）；本表的 A/B 流量仍是纸面
  1.5T 口径，W2 方案比较需按 §4.13–§4.15 重算。
- B-rep（vision replicated）不增加 vision all-reduce、也不需要 vision gather，但
  vision 计算 4×。按修正后的 W2 vision 128.1T，每卡 vision 128.1T（B-TP 32.0T），W2 compute 7.97s/card、
  data 48.06GB→5.34s，总约 13.31s；W1 3.06s。270 TFLOPS 下略优于 vision B
  （13.84/3.10），但比 tDP（12.00/2.84）慢；150 TFLOPS 下 4×compute 更贵
  （W2 约19.69s）。不建议作为主方案；若不做 tDP，可作为避免 vision allreduce
  的备选，需额外核对 replicated vision 的显存。

### 4.3 计算量（总 card；A/B 相同）

文本模型每 token、每层约 0.975 GFLOP（QKV+O+SwiGLU）；vision tower 每 patch、
每层约 30.45 MFLOP；attention 按**每个 temporal patch 平面**（`h*w`）单独计，
不是整 reference 的 full attention（见 [RESEARCH_vision_temporal_dp.md](RESEARCH_vision_temporal_dp.md)）。

| workload | text FLOPs | vision FLOPs | 合计 |
|---|---:|---:|---:|
| W0（26 text） | ~1.3 TFLOP | — | ~1.3 TFLOP |
| W1（4113 text + 16128 vision patch） | 214.4 TFLOP | **21.35 TFLOP** | **235.75 TFLOP** |
| W2（24k text + 60k video patch + 9 images ×4032 patch） | ~1.64 PFLOP | **128.1 TFLOP** | **1.768 PFLOP** |

- 以当前 DiT 反推的 270 TFLOPS 有效算力：W1 0.87 s，W2 6.55 s。
- 保守取 150 TFLOPS：W1 1.57 s，W2 11.79 s。
- 修正说明：旧 45.6T/0.51P 假设整 reference 一个 `t*h*w` full attention；
  实际 attention 是 t 个 `h*w` 段。W1 是 4×4032 段；W2 是 15×4032 视频段
  加 9 个 4032 图像段。旧 0.51P 还把每张图按 1008 patch 而非 4032 patch 计。
  按正确分段，W1 vision 21.35T、W2 vision 128.1T（video 80.06 + images 48.04）
  详见 [RESEARCH_vision_temporal_dp.md](RESEARCH_vision_temporal_dp.md) §5。
- 这是理论 FLOPs；Qwen3-VL 的 GQA/causal attention、vision head_dim 72、
  deepstack、A2A/all-reduce 可能导致实际效率低于 DiT。必须用逐层 microbench
  校准；以上作为下限/中值预算。
- **270 TFLOPS 来源**：当前 T2VA 5s step 的 attention 7.45 s / token-linear
  5.32 s 与 FLOPs 反推均为 ~273 TFLOPS total（[TODO_15_P_scaling.md](TODO_15_P_scaling.md)）。
- **Step-1 vision attention 实测**：N=4032、16 heads、D72→128 pad 下 effective
  32–36 TF/s/card（padded 57–63），见 §4.12；因此 vision attention 的 270 TFLOPS
  预算偏乐观，但 W2 总量仍由 text allreduce 主导。

### 4.4 时间预算（sum；无重叠/重叠分开看）

| workload | A：权重+集合/计算/合计 | B：权重+集合/计算/合计 |
|---|---:|---:|
| W1（90-frame） | 4.47 (权重+A2A) + 0.87 = **5.34 s** | 2.23 (当前权重+allreduce) + 0.87 = **3.10 s** |
| W2（最大多参考） | 5.33 + 6.55 = **11.88 s** | 7.30 + 6.55 = **13.84 s** |
| W2 @150 TFLOPS | 5.33 + 11.79 = **17.11 s** | 7.30 + 11.79 = **19.08 s** |

- tDP（text B + vision t-slice）不在 A/B 表：W1 2.84 s、W2 12.00 s；见 §4.11。
- B-rep（vision replicated）W1 3.06 s、W2 13.31 s（270 TFLOPS）；见 §4.2。
- 当前 runtime 的权重组 fetch 可以异步重叠 compute；A2A/all-reduce 在关键路径。
  若按理想重叠：W1 A≈max(4.29,0.87)+0.18≈4.47 s、B≈max(1.19,0.87)+1.04≈2.23 s；
  W2 A≈max(4.29,6.55)+1.03≈7.58 s、B≈max(1.19,6.55)+6.10≈12.65 s。
- **历史决定**：text B + vision **temporal DP**（W1 2.84 s、W2 12.00 s，均优于 vision B；
  无 vision 每层 collective，权重只多 0.43 GiB/card）。**2026-12-25 最终改为
  所有 workload 用 A+tDP（text A+vision tDP，W1≈5.45 s、W2≈12.32 s，§4.15）**；
  text A 的权重 replicated 更大，但 W2 没有 text all-reduce。先做 1 层/1 phase
  实测再接入 `rt`。
- 该预算不包含 text/vision 的 tokenizer/processor/media；也不包含 VAE。

### 4.5 Host / phase

- text package 35.98 GiB（cinfba）+ DiT package 26.92 GiB = 62.90 GiB；
  host 62 GiB；**不能同时常驻**。
  - 若 embedding 保留 BF16：36.34 + 26.92 = 63.26 GiB。
  - text/vision phase：只映射 text package；VAE encoder phase：只映射 VAE 权重；
    DiT phase：释放 text package，再映射 DiT package。
- 4 卡 GPU 也不能同时做 encoder 和 DiT：A/B encoder phase 约 3–4 GiB/card，
  DiT phase 约 7 GiB/card；必须串行 phase。
- 当前 `rt` 的 `--weight-pkg` mmap 路径可以复用；需要新的 BF16/cinfba text
  package 和 phase manager（释放/重映射），否则 host 内存超标。

### 4.6 A/B 结论（历史对比；当前决定为 A+tDP）

| 维度 | A（text+vision Ulysses） | B（text+vision 全 TP，历史） |
|---|---|---|
| 每卡权重流量 | 35.98 GiB（replicated） | 8.99 GiB（sharded） |
| 每卡集合通信 W1/W2 | 1.6 / 9.3 GB | 9.3 / 54.9 GB |
| 计算 | 同 | 同 |
| 显存 | 3–4 GiB/card | 2–3.5 GiB/card |
| 新增并行基础设施 | 扩展现有 A2A/attention | all-reduce + TP linear + TP attention |
| 最大参考 | **更优** | all-reduce 更重 |
| 短 prompt | 权重流量较大 | **更优** |
| 采用 | 历史/vision A 路线 | 历史全 TP 参考；当前 A+tDP 见 §4.15 |

**历史结论**：text+vision 全 Ulysses 的最大参考流量更低；全 TP 在短 prompt
更快。**用户先选 text B + vision A，随后切到 text B + vision B（全 TP），
再采用 text B + vision tDP，最终改为所有 workload 用 A+tDP（text A+vision tDP）**；
vision B/历史 hybrid 保留为对照。A+tDP 预算见 §4.15；历史排序 tDP
2.84 < hybrid 2.91 < B 3.10 < A 5.34，W2 A 11.88 < tDP 12.00 < hybrid 12.40
< B 13.84。A+tDP 实测预算 W1≈5.45 s、W2≈12.32 s。

### 4.7 P=2–8 的 A 方案预算

- A 的**每卡权重**仍是 35.98 GiB（replicated），与 P 无关；增加卡不会让权重
  常驻，只会增加 aggregate weight traffic（P×）。
- 每卡 compute 约按 `4/P` 缩放（P=4 基准）：W1 0.87→P=2/4/8 =1.75/0.87/0.44 s；
  W2 6.55→P=2/4/8 =13.09/6.55/3.27 s。
- 每卡权重 fetch 4.29 s 不变；小 prompt 仍由权重 fetch 主导，P=8 的收益主要在
  W2 的 compute。head 分配/P 规则见
  [RESEARCH_native_input_encoders.md](RESEARCH_native_input_encoders.md) §6.5。
- host package 35.98 GiB 不变；P=8 需要 8 张卡（当前只有 4 张），且 A 仍是
  streaming。P=5/6/7/8 的 head/sequence 路径要支持但当前无法硬件验证。

### 4.8 历史：text B（TP）+ vision A（Ulysses）hybrid

这里只给近似预算；该 hybrid 先被 vision B 取代，现由 vision tDP 取代，保留用于对比。

- **text 语言模型（TP）**：
  - P=4 时每卡 text layer 权重约 34.06/4 = **8.514 GiB**（Q/O/MLP shard；
    K/V 按 local groups，P=4 无边界复制），再加 replicated embedding **1.087 GiB**；
  - 每层 o_proj 后、MLP down 后各 1 次 text all-reduce；W1 每卡约
    **6.32 GB**、W2 约 **36.86 GB**（B 的 text+vision 合计现在是 9.33/54.92；
    这里 vision 仍是 A，不能整份算给 text）；
  - text 全序列在每卡；没有 text A2A/O A2A。
- **vision A（Ulysses）**：
  - 权重 replicated **0.832 GiB/card**；vision QKV/O A2A W1 约 0.615 GB、
    W2 约 3.65 GB/card（含 9 张图的 36,288 image patch，总 patch 96,768）；
  - vision pooler + 3 deepstack 进入 text 前 all-gather；W1 总数据约
    4×4,040×5120×2≈0.17 GB、W2 约 0.98 GB；host-staged。
- **per-card 权重**（P=4）：text layers 8.514 + embedding 1.087 + vision 0.832
  ≈ **10.43 GiB**；K/V 边界复制在 P=3/5/6/7 增加少量。仍 >7.54 GiB，必须 streaming；
  host package 仍 35.98 GiB；phase 不变。
- **粗略 traffic/时间**（9 GB/s/card）：
  - W1：weights 11.20 GB + text all-reduce 6.32 + vision A2A 0.615 +
    gather 0.17 ≈ **18.3 GB/card →2.0 s**；compute 0.87 s；合计约 **2.91 s**。
  - W2：weights 11.20 + text all-reduce 36.86 + vision A2A 3.65 + gather 0.98
    ≈ **52.69 GB/card →5.85 s**；compute 6.55 s；合计约 **12.40 s**。
  - 对照历史 A：W1 5.34 s、W2 11.88 s。因此 text B 对短 prompt 有利，最大参考
    下 all-reduce 更重；这是用户的选择。
- **text full-sequence 显存**：24k tokens ×5120×2 ≈246 MB/card hidden；MLP
  分片后中间量接近；vision A 每卡 96,768/P patch（W2 含 9 图）；vision gather 后
  output 约 0.99 GB；encoder phase 仍应与 DiT phase 分开。
- 当前 4 卡只能验证 P=2/4；P=5/6/7/8 的 text TP/vision A 路径要支持但未验证。
- **GQA kernel**：`GqaCardMap`/`GqaAttn` 已验证；text TP full sequence 可直接
  调用；wrapper 目前仍要求 `S_pad % (P*64)==0`，v1 可继续 pad；kernel 尚未
  接入 QKV/qk-norm/mRoPE/out_proj/CardRun，且同步/per-group。
- **vision gather** 的精确 per-card 流量/布局需在实现时确认；这里用总数据量。

### 4.9 历史：vision tower B（text B + vision B，全 TP）

用户当时决定把 vision tower 切换到 B；支持 P=2–8，下面是 P=4 的估算（当前 4 卡；
P=8 无硬件验证）。**2026-12-25 后续决定改为 vision tDP（§4.11）**；本节保留为历史/对照。
这里假设：**vision block 的 QKV/Attention/proj/MLP 都 TP；patch embed、
position embedding、pooler merger、3 个 deepstack merger replicated**，
这样每个 rank 在 full sequence 上都能得到完整的 5120 维 vision features
（text TP 需要所有 vision tokens；不再需要 vision gather / A2A）。
vision attention 仍按每个 temporal patch 平面的 `h*w` 段做（不是整 reference 一段；
见 §4.11）。text 的 embedding 仍 replicated（与 §4.8 相同）。

- **vision B 权重**：
  - vision block 参数约 411M，cinfba 约 **0.574 GiB**，按 P=4 分片
    **0.1435 GiB/card**；
  - patch embed/position/4 个 merger 约占 vision 其余权重的
    **0.257 GiB**，replicated；
  - vision 合计 **0.400 GiB/card**（A 为 0.832）；比 vision A 少 0.43 GiB。
  - **口径说明**：原全 TP B 预算的 8.99 GiB 假设 embedding 和 vision 所有权重都
    sharded；这里按“embedding replicated + vision patch/position/mergers
    replicated、vision blocks sharded”算得 10.00 GiB。
- **vision B 集合通信**：每个 vision block 2 次 all-reduce（proj、MLP fc2 后）；
  W1 每卡约 **3.01 GB**、W2 约 **18.06 GB**（27 层，含 9 张图）；**没有 vision A2A，
  也没有 vision gather**。
- **text B**：仍如 §4.8，每卡 text layers 8.514 + embedding 1.087 +
  text all-reduce 6.32/36.86 GB。
- **全 B 每卡权重**（P=4）：8.514 + 1.087 + 0.4005 ≈ **10.00 GiB**；
  P=2 ≈18.66 GiB、P=8 ≈5.67 GiB。
- **全 B 集合通信**（P=4，每卡）：text 6.32/36.86 + vision 3.01/18.06 =
  **9.33 / 54.92 GB**；**encoder 内无 A2A、无 gather**
  （DiT 仍是 Ulysses/A2A）。
- **全 B 总流量/时间**（9 GB/s/card）：
  - W1：weights 10.74 GB + all-reduce 9.33 ≈ **20.07 GB/card** →2.23 s；
    compute 0.87 s；合计约 **3.10 s**。
  - W2：weights 10.74 + 54.92 ≈ **65.66 GB/card** →7.30 s；compute 6.55 s；
    合计约 **13.84 s**。
  - 对照 hybrid（text B + vision A）：W1 2.91 s、W2 12.40 s；A：W1 5.34 s、
    W2 11.88 s。**vision B 去掉了 A2A/gather，但 vision all-reduce 比 vision A
    的 A2A+gather 更重；W1 略慢于 hybrid（~0.19 s），W2 慢约 1.44 s。**
- **Vision B 的显存/序列**：W2 vision full sequence 在每卡共 96,768 patch
  （60,480 video + 36,288 image），hidden 约 223 MB；W1 16,128 patch 约 37 MB；
  output（pooler + 3 deepstack）W2 约 0.99 GB。这比 vision A 的 96,768/P sequence
  split 大；tDP 每卡只有 t/P 个平面，hidden 激活更小（最终 gather 的 output 仍约
  0.99 GB）；P=4 时仍要注意 vision+text/阶段显存。
  但不再需要 vision gather/A2A；代码上两个 encoder 都是 TP、只有 all-reduce。
- **P=8**：full B 每卡权重约 5.67 GiB；vision sequence 仍 full（W2 96,768）在每卡；
  当前 4 卡无法验证；P=8 的 8 卡 execution 仍是未来项。
- **取舍（历史）**：vision B 的统一 TP/encoder 无 A2A/gather 更简单，但 W2 集合通信更重；
  当时用户选择统一 TP 架构、减少两套并行模式，因此选择了全 B。后来发现 vision
  attention 本来就按 t 平面分段，**2026-12-25 改为 vision tDP**：W1/W2 更快、
  且不需要 vision TP；vision B 保留为历史/对照。

### 4.10 历史/参考：text B + vision DP（reference-level；tDP 见 §4.11）

用户曾考虑把 vision 改成 reference-level 数据并行；text B（TP）保持不变。
**2026-12-25 已决定采用更细的 tDP（§4.11）；最终改为 A+tDP；本节仅作参考。**
这里按 P=4（当前 4 卡）估算，假设：

- 每张卡持有**完整 vision tower**（27 层、16 heads、patch/position/mergers 全部
  replicated；vision 权重 0.832 GiB/card），不做 vision QKV/MLP 分片，不做
  vision A2A，也不做 vision all-reduce；
- 每个 rank 处理**不同的 reference**（图像/视频），各自在完整 vision tower 上
  做 attention；reference 之间不互相 attention；
- vision 完成后，把 pooler + 3 deepstack features **all-gather 到所有卡**，
  因为 text B 是 full sequence，每卡都需要所有视觉 token；**gather 回来了**，
  但 vision A2A 没有了；
- text 仍是 B（TP）：text all-reduce、Q/O/MLP 分片、K/V local groups、embedding
  replicated；text all-reduce 仍为 6.32/36.86 GB（P=4）。

**关键修正（2026-12-25）**：Qwen3-VL vision attention 不是“整个 reference 一个
full attention”，而是每个 temporal patch 平面 `h*w` 一个独立段（§4.11，
[RESEARCH_vision_temporal_dp.md](RESEARCH_vision_temporal_dp.md)）。因此
reference-level DP 只是“不切 t”的特例；**单个 reference 的 t 平面可以无损
分摊**。旧版本“不能切单个 reference、t-slice 会改变 semantic”的结论作废。

**Reference-level DP（不切 t）的预算：**

- W1：vision 一个 reference 只能落在一张卡；权重/data 11.20+6.32+0.17 =
  **17.69 GB/card** →1.97 s；该卡 compute = text 214.4/4=53.6 TFLOP +
  vision 21.35 TFLOP =74.95 TFLOP /67.5 = **1.11 s**；总计约 **3.08 s**
  （vision 在 1 卡上；tDP 为 2.84 s，vision B 为 3.10 s）。
- W2，若能按 reference 均衡：data 49.04 GB →5.45 s；compute
  (1.64P + 0.128P)/4/67.5 = **6.55 s**；总计 **12.00 s**。
  最坏：15s 单视频（80.06 T）全落在一张卡，该卡 text 410 T + vision 80.06 T
  =490.06 T /67.5 = **7.26 s**；总计约 **12.71 s**。若 9 张图也全落同一张卡
  （vision 合计 128.1 T），则 compute 7.97 s、总计 13.42 s，但那已不是必要最坏。
- P=2/4/8 权重：text B + vision full = 约 **18.95/10.43/6.18 GiB/card**；
  P=8 当前无硬件验证。

**取舍：**

- DP 的好处：vision 不用实现 TP/attention head shard，也不需要 vision
  all-reduce；只保留 text all-reduce + 一次 vision gather；vision 权重只多
  0.432 GiB/card。
- reference-level DP 的代价：W1 只有一个 vision rank、单个长视频全落一卡时
  会退化。**这两个问题由 §4.11 的 tDP 解决**（按 t 平面切，语义无损）。
- 如果目标是 W2 多 reference 且能均衡，reference-level DP 和 tDP 的 compute
  都是 12.00 s；tDP 的优势在 W1 和“一个长视频”的负载均衡。
- **vision tDP 已定（§4.11）**；reference-level vision DP 只是它的特例，保留作
  对比。**最终 text 用 A（Ulysses），即 A+tDP；text B 的 GQA/all-reduce 是历史
  口径。**
- DiT 仍是 Ulysses/A2A；A+tDP 改变 Qwen3-VL encoder 的 text/vision 切分方式。

### 4.11 vision temporal DP（当前 A+tDP 的 vision 部分；按 temporal patch 平面切，无损）

> **2026-12-25 修正**：旧版本认为 Qwen3-VL vision attention 是“整个 reference
> 一个 full attention”，据此把 t-slice 分成“近似（段内 attention）/精确（每层
> K/V all-gather）”。这是错的。HF `get_vision_cu_seqlens(..., merge_temporal=False)`
> 与 SGLang `compute_cu_seqlens_from_grid_numpy` 都把每个 temporal patch 平面
> 作为独立的 `cu_seqlens` 段（段长 `h*w`）；Qwen3-VL 没有跨 t 的 attention。
> 因此按 t 平面切是**原模型语义内的精确并行**，不需要 K/V all-gather；旧
> 45.6T/0.51P/505T 和那组 K/V 数字一起作废。算子逐个分析见
> [RESEARCH_vision_temporal_dp.md](RESEARCH_vision_temporal_dp.md)。

**切法**

- **任务单元**：一个 reference 的一个 t 平面 = 输入 `temporal_patch_size=2`
  的 2 帧经 Conv3d patchify 后的一个 `h*w` 段；段内 spatial full attention，
  段间不互相 attention。15s@2fps→`t=15`，P=4 可分 **4/4/4/3** 个平面；
  W1 的 `t=4` 可分 **1/1/1/1**，所以“单 reference 无法 vision 并行”不再成立。
- **精确条件**：先全局预处理/采样，再沿 t 平面切；保持 h,w 不变；temporal
  patch 的 2 帧不拆；token 按 t 顺序恢复；text 侧仍用原始 `grid_thw`/M-RoPE；
  最后 gather pooler + 3 个 deepstack。不要各 slice 独立 resize/采样，也不要把
  切片后的 `[1,h,w]` 当成 text 的 grid。
- **当前 A+tDP 的 vision 部分**：每卡完整 vision 权重（0.832 GiB/card）、全部
  16 heads；无 vision TP/A2A/all-reduce，无每层 K/V exchange；text 用 A（Ulysses）；
  只保留一次 vision feature gather。P=8 对 t=4 的单 reference 只有 4 个 vision 任务活跃，但
  vision 总 FLOPs 只有 21.35T，不应为此退回 K/V exchange。
- **W2 多 reference**：把各 reference 的 t 平面摊平，按 FLOPs（不是只按
  reference 数）做负载均衡；15s 单视频 + 9 图共 24 个 t 平面，P=4 可均衡。

**历史 text B+tDP 的纸面预算（P=4；已含当前 vision FLOPs；当前 A+tDP 见 §4.15）**

- vision FLOPs：W1 **21.35T**（4×4032）；W2 **128.10T**（15×4032 视频 +
  9×4032 图像）；text 仍 214.4T / ~1.64P；总 W1 **235.75T**、W2 **1.768P**。
  270 TFLOPS：compute **0.87 / 6.55 s**；150 TFLOPS：**1.57 / 11.79 s**。
- tDP 数据：W1 `11.20 + 6.32 + 0.17 = 17.69 GB` →1.97 s，总 **2.84 s**；
  W2 `11.20 + 36.86 + 0.98 = 49.04 GB` →5.45 s，总 **12.00 s**。
- 对照（同为 P=4，270 TFLOPS）：W1 A **5.34**、B **3.10**、hybrid **2.91**、
  tDP **2.84 s**；W2 A **11.88**、B **13.84**、hybrid **12.40**、
  tDP **12.00 s**。150 TFLOPS 纸面值（未含实测 collectives）为 tDP 3.54/17.24 s
  （A 6.04/17.11，B 3.80/19.08，hybrid 3.61/17.64）；按实测 collectives 重算的
  A/tDP/A+tDP 见 §4.15（tDP 4.53/21.92、A 6.27/18.29、A+tDP 6.17/17.68）。
- **Step-1 实测**：§4.12 的 attention + §4.13 的 gather/allreduce 使 tDP provisional
  **W1≈3.81 s、W2≈16.55 s**；§4.14 的 text A2A 使 A provisional
  **W1≈5.55 s、W2≈12.93 s**；§4.15 的 A+tDP 为 **W1≈5.45 s、W2≈12.32 s**；
  上表仍是 270 TFLOPS 纸面基线。**W1 tDP 最快，但最终决定所有 workload 使用
  A+tDP**；W2 A+tDP 最优。

**结论/建议**

- 若 attention 语义要严格保持原模型：**tDP 是精确的，不是近似**；不需要
  任何 k/v/attention 段的跨 t 交换。
- tDP 在 W1 最优；W2 超过 vision B 并接近 A（差 0.12 s）。它去掉 vision 每层
  all-reduce，代价只是 vision 权重 replicated（每卡 +0.432 GiB）和最终 gather。
- **最终决定：所有 workload 用 A+tDP = text A（Ulysses）+ vision temporal DP**；
  先做 1 层/1 phase 的实测，然后接入 `rt`。实现状态：**待接入**；vision B 和
  历史 text B 保留为对照。
- 选择理由：W2 的 text all-reduce 是大头，A+tDP 去掉 text all-reduce，并用
  vision gather 代替 vision A2A；W1 虽然 tDP 更快（3.81 vs 5.45 s），但最终选择
  统一 A+tDP，避免两套 text 模式。
- DiT 仍是 Ulysses/A2A；A+tDP 改变 Qwen3-VL encoder 的 text/vision 切分方式。

### 4.12 Step-1 实测：vision attention（2026-12-25）

- **方法**：S=4032（一个 temporal patch 平面）、16 heads、head_dim 72 zero-pad 到
  128，Q 乘 `sqrt(128/72)=4/3`，用 H3 production attention `build/den`；输入由
  [vision_attn_ref.py](test/vision_attn_ref.py) 生成，bench 为
  [vision_attn_bench.cpp](test/vision_attn_bench.cpp)。对拍 cos≈0.999997、band
  out-of-band=0，全部 ref block PASS。
- **实测**：16 heads/1 segment **~2.3 ms/层**；96 head-segments（W2 每卡 6 t 平面
  ×16 heads）**12.58 ms/层**。27 层：W1 每卡 **~62 ms**、W2 每卡 **~340 ms**。
  effective 吞吐 **32–36 TF/s/card**，padded **57–63 TF/s/card**。
- 旧 270 TFLOPS 预算下 W1/W2 attention 约 30/180 ms；实测约 2×。padding 使算力
  乘 1.78×，H3 kernel 在 padded FLOPs 上只有 ~57–63 TF/s/card（理想 67.5 的
  85–94%）。若只替换 attention、其余仍用原预算，tDP provisional 为
  **W1≈2.87 s、W2≈12.16 s**（原 2.84/12.00），排序不变。
- **copy_bench**：H2D 9.62–9.84 GB/s、D2H 10.77–10.82 GB/s；vision gather 下界
  W1 ~21 ms、W2 ~126 ms；text allreduce W2 36.86 GB/card 的纯 copy 下界
  ~3.4–3.8 s。**历史 text B 的 text allreduce 是 W2 最大项**；当前 A+tDP 改用
  text A A2A；微基准见 §4.13/§4.14。
- 日志：[.tmp/vision_attn_bench_16.log](../.tmp/vision_attn_bench_16.log)、
  [.tmp/vision_attn_bench_96.log](../.tmp/vision_attn_bench_96.log)、
  [.tmp/copy_bench_vision.log](../.tmp/copy_bench_vision.log)。
- 注意：以上是 card 0 单卡结果；4 卡同时跑的功耗/频率和完整 phase 仍需测。
- 详细算子/验收见 [RESEARCH_vision_temporal_dp.md](RESEARCH_vision_temporal_dp.md) §5.4。

### 4.13 Step-1 实测：vision gather / text allreduce（2026-12-25）

- **vision gather**（host-staged all-gather，4 卡各 1 线程、共享 host buffer）：
  W1（4,040 token）**22.73 ms**、W2（24,192 token）**131.59 ms**；每卡 D2H+H2D
  206.9/1,238.6 MB，9.10/9.41 GB/s/card。旧模型 0.98/0.17 GB at 9 GB/s 给
  109/19 ms，实测约 +20%。单线程发四张卡会串行（W2 ~503 ms）；每卡一线程是必须的。
- **text allreduce**（host-sum/broadcast：D2H 全 T → host sum → H2D 全 T；每卡一线程，
  host sum 16 线程）：W2 T=245.76 MB，copy-only 51.31 ms/call（100 calls **5.13 s**），
  f32 host sum 后 **88.08 ms/call（100 calls 8.81 s）**；W1 T=42.12 MB，
  copy-only 9.13 ms（100 calls 0.91 s），full **17.13 ms（1.71 s）**。
  旧模型 ring 1.5T/card at 9 GB/s 给 W2 **4.10 s**、W1 **0.70 s**；实测约
  **2.1×/2.4×**。
- **AVX2 host sum**：AVX2 普通 store 与 scalar f32 基本相同（W2 27.6 ms、full
  87.3 ms/8.73 s）；**AVX2 + non-temporal store（avx2nt）** host sum **23.5 ms**、
  full **84.6 ms（100 calls 8.46 s）**，W1 16.4 ms（1.64 s）。1024 KiB 对拍
  0/524288 个 bf16 word 差异，与 scalar f32 逐位一致。AVX2 本身没有收益：host sum
  是内存带宽瓶颈；NT 只省输出写 allocate，约省 0.35 s W2。32/64 线程基本不变。
- 原因：host 路径是单管道，D2H/H2D 不重叠（[TODO_03_txrx_overlap.md](TODO_03_txrx_overlap.md)）；
  简单 host-sum allreduce 的全卡 host 内存流量约 **13T**（3.25T/card），旧模型只算
  1.5T/card。copy-only 已从 1.5T 变 2T/card；host sum 再加 ~27 ms/call（W2）。
  host sum 约 27 ms（AVX2 NT 23.5 ms）；4 线程 f32 会到 133.0 ms/call
  （100 calls 13.30 s）。16 线程已足够左右，32/64 基本不变。
- **对历史 tDP 预算的影响**：用实测 attention/collective + 9 GB/s 权重/270 TFLOPS
  text/nonattention，tDP provisional **W1≈3.81 s、W2≈16.55 s**（AVX2 NT；scalar
  f32 为 3.88/16.90；原 2.84/12.00）。**§4.14 的 text A A2A 实测后 A W2≈12.93 s；
  §4.15 的 A+tDP W2≈12.32 s，比 A 更优**。最终决定所有 workload 使用 A+tDP；
  W1 tDP 3.81 s 更快但不再作为当前方案。text allreduce 是历史 text B 的最大项，
  优先级高于 D72 attention kernel。
- 日志：[.tmp/vision_gather_w1.log](../.tmp/vision_gather_w1.log)、
  [.tmp/vision_gather_w2.log](../.tmp/vision_gather_w2.log)、
  [.tmp/allreduce_w2_none.log](../.tmp/allreduce_w2_none.log)、
  [.tmp/allreduce_w2_u64.log](../.tmp/allreduce_w2_u64.log)、
  [.tmp/allreduce_w2_f32.log](../.tmp/allreduce_w2_f32.log)、
  [.tmp/allreduce_w1_none.log](../.tmp/allreduce_w1_none.log)、
  [.tmp/allreduce_w1_u64.log](../.tmp/allreduce_w1_u64.log)、
  [.tmp/allreduce_w1_f32.log](../.tmp/allreduce_w1_f32.log)、
  [.tmp/allreduce_w2_avx2.log](../.tmp/allreduce_w2_avx2.log)、
  [.tmp/allreduce_w2_avx2nt.log](../.tmp/allreduce_w2_avx2nt.log)、
  [.tmp/allreduce_w1_avx2.log](../.tmp/allreduce_w1_avx2.log)、
  [.tmp/allreduce_w1_avx2nt.log](../.tmp/allreduce_w1_avx2nt.log)。
- 详细见 [RESEARCH_vision_temporal_dp.md](RESEARCH_vision_temporal_dp.md) §5.5。

### 4.14 Step-1 实测：text A（Ulysses）A2A（2026-12-25）

- bench：[test/text_a2a_bench.cpp](test/text_a2a_bench.cpp)。P=4、每卡 1 线程、只算
  peer-send（self 是 device d2d，同现有 DiT A2A），50 层。输入用本报告 A 方案的
  口径：text A2A **W1 0.965 GB、W2 5.66 GB/card/prompt**（A 总 A2A 减去 vision A），
  即 tx 字节；host 路径 D2H+H2D 约 **2×**。该体积与实际 text 形状一致：W2 raw
  QKV+O =50×24,000×15,360×2≈36.86 GB，×0.153≈5.64 GB；W1 raw6.32 GB×0.153≈0.97 GB。
- 实测：text A2A **225.2 ms（W1）/1,182.2 ms（W2）**；text+vision A2A 合计
  **351.5/1,920.5 ms**。per-card host 带宽 8.57–9.70 GB/s；text A2A 是旧
  tx-only 预算（107.2/628.9 ms）的约 **2.1×/1.88×**，原因同 allreduce：
  D2H/H2D 不重叠、host 路径要 2×。
- **A 方案重新估算**（实测 attention + 实测全 A2A，权重仍 9 GB/s）：**A W1≈5.55 s、
  W2≈12.93 s**（原5.34/11.88）；**tDP W1≈3.81 s、W2≈16.55 s**。但 **A+tDP
  更优（W1≈5.45 s、W2≈12.32 s，§4.15）**，因为它用 vision gather 代替 vision
  A2A、权重不变。最终决定所有 workload 使用 A+tDP。
- 局限：只测 host 传输，不含 QKV cinfba 压缩/解压、布局/同步和 kernel；文本 A2A
  实际会略高。self chunk 未计入 host 路径。
- 日志：[.tmp/text_a2a_w1.log](../.tmp/text_a2a_w1.log)、
  [.tmp/text_a2a_w2.log](../.tmp/text_a2a_w2.log)、
  [.tmp/text_a2a_w1_total.log](../.tmp/text_a2a_w1_total.log)、
  [.tmp/text_a2a_w2_total.log](../.tmp/text_a2a_w2_total.log)。
- 详细见 [RESEARCH_vision_temporal_dp.md](RESEARCH_vision_temporal_dp.md) §5.6。

### 4.15 当前预算：text A + vision tDP / A+tDP（2026-12-25）

- **构成**：text A（Ulysses，text 权重 replicated、text A2A）；vision tDP（完整 vision
  权重、按 t 平面切、无 vision A2A/TP，最后 gather）。总权重仍是 **35.98 GiB/card
  =38.63 GB**（text 34.06 + embedding1.087 + vision0.832），与 A 相同；但用
  **vision gather** 代替 **vision A2A**。
- 数据：weights38.63GB（9GB/s→4.292s）、text A2A实测（W1 0.225/W2 1.182s）、
  vision tDP gather实测（W1 0.023/W2 0.132s）；compute 用 tDP 实测（W1 0.905/
  W2 6.709s，270 TFLOPS text/nonattn + measured vision attention）。

| P=4，270 TFLOPS | W1 | W2 |
|---|---:|---:|
| weights | 4.292 s | 4.292 s |
| text A A2A | 0.225 s | 1.182 s |
| vision tDP gather | 0.023 s | 0.132 s |
| compute | 0.905 s | 6.709 s |
| **合计** | **5.45 s** | **12.32 s** |

- 对比：tDP **3.81/16.55**；A **5.55/12.93**；**A+tDP 5.45/12.32**。A+tDP 比 A
  省掉 vision A2A（vision gather 只有0.02/0.13s）；比 tDP 少 text allreduce，但
  多 text A2A 和 replicated text 权重。
- 150 TFLOPS 敏感度（compute×1.8，collectives实测不变）：A+tDP **6.17/17.68s**；
  tDP **4.53/21.92s**；A **6.27/18.29s**。W2 仍是 A+tDP 最好，W1 仍是 tDP。
- **结论**：**最终决定所有 workload 使用 A+tDP**。A+tDP 优于此前的 A（vision
  gather 代替 vision A2A，权重不变）；W1 比历史 tDP 慢约1.64 s，但 W2 快约4.23 s，
  且避免维护 text A/B 两套模式。A 已被 A+tDP 支配。

## 5. 容量报告（4–15s target）

### 5.1 已有实测

4×A750；T2VA/Ref2VA 均为 full attention；没有 sparse。所有内存为
`device allocations` 日志的总量（4 卡），不是单卡。

| case | target | reference | S_real | device total | cache budget | step | 备注 |
|---|---:|---:|---:|---:|---:|---:|---|
| T2VA 5s | 124 frames | 0 | 37,736 → 37,760 | 29.25 GiB | 4.43 GiB | 19.2 s | 当前 5s 基线 |
| Ref2VA 3.75s | 90 | 90 | 58,845 → 58,880 | 28.15 GiB | 2.94 GiB | 38.6 s | LineartAnime 当前样例 |
| T2VA 10s | 243 | 0 | 73,923 → 73,984 | 27.75 GiB | 2.16 GiB | 48.7 s | 现有 10s fixture |
| T2VA 15s | 362 | 0 | 109,599 → 109,696 | 26.69 GiB | 0.00 GiB | 90.5 s | 新合成容量 case；见下 |
| Ref2VA 15s+15s | 362 | 362 | ~232k | **未实测** | — | 估 ~5–6 min/step | 见 §5.2 |

- **15s T2VA 是新合成容量 case**：使用 10s T2VA 的 prompt embedding（537 tokens），
  用 diffusers 布局生成 362-frame target（latent T=107、audio 603），target noise
  为随机填充；只跑 1 step，不 decode。它不是质量 fixture；只用于内存/时间容量。
  日志：[.tmp/t2va_15s_capacity.log](../.tmp/t2va_15s_capacity.log)；case：
  [.tmp/case-T2VA-15s/](../.tmp/case-T2VA-15s/)。
- 15s target 单独可跑通（step 90.5 s，20 步约 30 min），但 **cache budget 已降为 0**；
  4 卡总 headroom 只有 30.16–26.69 = **3.47 GiB**（约 0.87 GiB/card）。
- 15s target 的 step 90.5s 比 10s 的 48.7s 高 1.86×；attention 从 562.5ms/layer
  到 1230.6ms/layer（1.47× S → 2.19×）；符合平方缩放。
- 20 步粗略：10s ≈ 16 min；15s ≈ 30 min（不含 prelude/decode）。
- 15s target VAE decode 未跑；它会额外占用显存/时间（90-frame decode 当前 17.1 s；
  15s 约 4× 帧数，需单独测）。 

### 5.2 15s target + 15s reference 的估算（v1 不支持）

按 current Ref2VA 3.75s（target 90 + ref 90, S=58,845）放大：

- 15s reference 的 vision tokens 约 **15,120**（当前 90-frame 约 4,040）；text prompt
  含 vision 后约 **15.2k**。
- target 15s：latent T=107、video rows 107,856、audio rows 1,206。
- reference 15s：condition video rows 107,856（视觉条件）；若有音轨再加 audio ref rows。
- **S_ref+target ≈ 15.2k + 107,856 + 1,206 + 107,856 ≈ 232k**，约 current
  Ref2VA 3.75s 的 **3.9×**；full attention FLOPs 约 15×。
- 显存：15s target 单独 26.69 GiB（cache 0）；reference 再加 107,856 行 +
  15k prompt tokens；**4×A750 很可能不再放得下**。必须用 15s reference 的
  完整 fixture 实测；当前没有（LineartAnime 只有 90 帧）。**v1 直接不支持这个
  组合**；未来 TODO：加卡、latent 常驻 cinfba（[TODO_20](TODO_20_self_contained_inputs.md) §12）。
- 若硬要估算 step：current Ref2VA 3.75s step 38.6s 中 attention 约 17.9s；
  15s+15s attention 约 15.5× → ~278s，token-linear 等约 1.07s/layer ×50 ≈
  53s，fetch ~3s；**约 5–6 min/step**，20 步 ~1.7–2h（且可能 OOM）。这是
  full attention 的代价；官方 sparse attention 未发布。
- 因此：**target 15s 单独可行；target 15s + reference 15s 在 4 卡上不支持**。
  15s reference + 较短 target 也需实测；未来需要：
  - 更多卡（P=8/更大 sequence parallel；[TODO_15](TODO_15_P_scaling.md) 的理论），或
  - latent 常驻 cinfba（见 TODO §12），或
  - sparse attention（官方未发布；模型训练支持但开源未给），或
  - 限制 target/reference 的最坏组合/分辨率（与“4–15s”要求可能冲突）。


- **2026-12-27 P0-4 独立 encoder 补测（不是 target+reference 组合）**：
  Qwen 15s 固定 presentation（15 个 timestamped video block，15294 tokens /
  15120 vision，50 层，P=4）92.56s，device peak 9.69 GiB、pinned 1.06 GiB、
  host VmHWM 36.79 GiB；Qwen vision 15s 单独 14.98s / RSS 3.74 GiB。
  video VAE 15s synthetic canvas 362×768×1344 → [24,107,48,84]，
  encode 195.96s / 总 208.45s / RSS 8.78 GiB（90-frame full-res 的 per-card
  peak 约 7.38 GiB，phase 使用同一 17-frame/tile 几何）；audio 15s 见 P0-3。
  这些结果只说明 encoder phase 本身 15s reference 可跑，不改变
  target 15s + reference 15s 的“不支持”结论。

### 5.3 Encoder 容量（text/vision）

- W1（90-frame ref）：text 4113 / vision 16,128（4 个 4,032 段）；当前 A+tDP，
  per-card 显存预算约 3–4 GiB（text A 的 per-layer 权重/激活；vision tDP 每卡
  1 个 t 平面、full vision 权重；最终 gather output 0.17 GB）；权重/集合/算力
  预算见 §4.15；单 phase 可跑。
- W2（9 images + 3 videos total 15s；text ~24k / vision ~60k video patches + 9 image
  ×4,032 patches）：text A 的 per-card token/head 状态（序列/head 切分，A2A 临时量
  走 host staging）；vision tDP P=4 每卡 6 个 t 平面（24,192 patch，hidden 约
  56 MB），最终 gather 后 output 约 0.99 GB；总 FLOPs **1.768 PFLOP**；A+tDP
  时间预算见 §4.15（12.32 s）。
  **2026-12-27 P0-2 验收（W2 24 t 平面 fixed fixture：9 images + 15s video，
  96,768 patches / 24,192 vision tokens / 24,438 text tokens）**：vision P=4 的
  pooler+3 deepstack 对拼接 HF reference 通过；P=1/P=2/P=4 输出逐位相同
  （device peak 1.13/2.27/4.53 GiB；wall 29.41/17.43/20.53 s）。完整 Qwen
  phase P=4：115.62 s，device peak **13.66 GiB**、pinned 1.69 GiB、host VmHWM
  **37.96 GiB**，未 OOM。P=5–8 仍未硬件验证，按 2026-12-27 决定暂缓。
  历史 vision B 是每卡 full 96,768（24 段、16/P heads；hidden 约 223 MB），时间
  13.84 s，仅作对照。
- text/vision hidden stages 不包含 reference VAE encode；15s reference video
  的 VAE encoder（FP32，causal Conv3d，tiled）是另一个 phase。**2026-12-27
  P0-4 已用 synthetic 15s 固定张量补测**：362×768×1344 → [24,107,48,84]，
  encode 195.96s，总 208.45s，RSS 8.78 GiB；Qwen 15s 92.56s / device 9.69 GiB /
  host 36.79 GiB，均未 OOM。真实 15s reference fixture 仍未建立。
- Audio reference encoder 0.32 GiB，单卡/CPU；15s 约 480k samples；量级小。
- **Vision tower 没有跨 t 的 attention**：W2 的 vision 是 15 个视频段 + 9 个图像段
  （各 4,032 patch）；当前 A+tDP 的 vision 部分每卡 t/P 个段、full 16 heads，无
  vision TP/A2A/all-reduce，只有最终 feature gather。W2 vision 总 FLOPs 128.1T，
  text 仍 ~1.64P，text 是 encoder compute 主项。历史 vision B 是每卡 full 96,768、
  16/P heads、每层2次 all-reduce；历史 text B 是 full sequence+all-reduce；仅作对照。

### 5.4 15s target 的 DiT 结论

- **15s target 单独**：已跑通（S=109,599，device 26.69 GiB，step 90.5s）；
  **2026-12-28 更新：** 通过 native media-pack/input-pack 路径完成 362 帧
  49 步 full real + video/audio decode（S_real=109,599→109,696，cache 0，
  step 92.4s，video decode 51.6s，audio decode 3.3s，total 4592.2s，
  deterministic rerun after the idrope staging-lifetime fix）；
  之前“15s target VAE decode 未跑”的结论已更新。
  20 步约 30 min；可行但慢，cache 0。
- **4–15s target 单独**（T2VA）：4s 未单独测（按 5s 推断）；5s/10s/15s 的内存
  都在 4 卡容量内（当前 5s 29.25、10s 27.75、15s 26.69 GiB），但 15s 已无 cache。
- **15s target + 15s reference**：预计 S≈232k，显存很可能超 4 卡；**v1 不支持**；
  未来加卡/latent cinfba 见 TODO §12。
- **Ref2VA 3.75s 当前样例** 38.6s/step（28.15 GiB），仍是当前可用的质量样例。
- **多参考/参考音频的 runtime layout 是 P1**；本容量报告中的 15s T2VA 是
  单 target、无多参考，不代表 P1 的端到端多参考能力。

## 6. 精度：v1 全 FP32

**v1 决策：VAE 全部 FP32；video encoder 用 oneDNN 3D convolution 直接算，
不使用 TF32/FP16；audio VAE 保持 FP32。** 因此 A750 没有 TF32 XMX 不再是 v1
的阻塞项。

- A750 确实是 Xe-HPG（DG2）；oneDNN 的 Xe-HPG data types 是
  f32/f16/bf16/s8/u8，tf32 不在其中。
- 本机 [fma.cpp](/mnt/dache/oneDNN/src/gpu/intel/gemmstone/dsl/ir/fma.cpp)：
  `get_supported_fma_kind()` 只有在 `hw >= ngen::HW::XeHPC` 时才对
  tf32 DPAS 返回 `dpas`；XeHPG 不满足。
- 所以“video 内部层 TF32 XMX”在 A750 上不可实现；v1 的替代是直接全 FP32，
  用 oneDNN 3D convolution。下面的历史选项保留作未来记录：

| 方案 | 优点 | 代价 |
|---|---|---|
| **官方 FP32（v1 选用）** | 对拍最稳；oneDNN 3D conv 直接算 | 最慢；video 3D conv 成本高 |
| FP16 XMX（内部层） | 10-bit mantissa，和 TF32 相同；XeHPG 支持 | 5-bit exponent，需 scale/范围验证；首/尾层 FP32 |
| BF16 XMX（内部层） | XeHPG 支持；吞吐高 | 7-bit mantissa，精度低于 TF32；首/尾层 FP32 |
| 4070 Ti CUDA TF32 | 有 TF32；可直接对拍 | 不在同一 native/Level-Zero 可执行文件 |
| 双 BF16 模拟 TF32 | 可能接近 10-bit 精度 | 需要 2–3 次 XMX GEMM/拆项，复杂且未验证 |

- **范围说明（已确认）**：这里“全 FP32”按 video VAE **encoder** 以及 audio VAE
  encoder/decoder 理解；**video VAE decoder 保持现状 f16，audio decoder f32；
  本次不改**。
- Qwen3-VL 继续 BF16 compute + cinfba weight；DiT 保持当前 cinfba/BF16。

## 7. P1 / FFmpeg 决策

- **P1**：多参考/参考音频的 packed layout、token tags/positions、condition
  timesteps、update mask、runtime 多参考布局、VAE decode skip/gen。本报告 P0
  只做 encoder 算子/并行；容量表中的 15s T2VA 是单 target。
- **FFmpeg 不链接**：媒体解码/重采样由外部脚本调用 `ffmpeg` 预处理；native
  `rt` 不链接 FFmpeg/libav。`rt` 接收预处理后的 frames/audio（或文件路径）。
  tokenizer/BPE 仍按 native C++ 实现，除非另行允许库。
- 这样“同一可执行文件”指的是 Native C++ 推理/编码内核；媒体前端是脚本+
  ffmpeg 预处理，不把 FFmpeg 拖进二进制。

## 8. 未决/风险

1. **A+tDP（text A + vision tDP）**：**2026-12-25 最终决定所有 workload 使用
   A+tDP；支持 P=2–8**。text A（Ulysses）：text 权重/embedding replicated、QKV/O
   走 host-staged A2A、**没有 text all-reduce**；vision 每卡完整 tower、按 temporal
   patch 平面切、不 TP、无 vision A2A/all-reduce，最终 feature gather。vision
   attention 每 `h*w` 段独立；头分配/sequence 映射以 A+tDP 为准（tDP 的历史 text
   B 映射见研究 §6.5，不再是当前方案）。当前 4 卡只验证 P=2/4。实现待接入。
   按实测：**A+tDP W1≈5.45 s、W2≈12.32 s**（§4.15）；历史 tDP 3.81/16.55 s、
   A 5.55/12.93 s、text allreduce 8.46 s W2 仅作对比。
2. **A750 无 TF32 XMX**：**已决定 v1 全 FP32、video encoder 用 oneDNN 3D conv**；
   不再使用 TF32。**video decoder 已确认保持现状 f16，audio decoder f32。**
3. **15s target + 15s reference**：**v1 不支持**；15s target 单独已验证可行。
   未来 TODO：加卡 + latent 常驻 cinfba（TODO §12）；不阻塞 v1。
4. 15s **reference video VAE encoder** 已用 synthetic 固定张量补测（208.45s、
   RSS 8.78 GiB）；真实 15s fixture 仍未建立。
5. **collectives 已实测**（§4.13/§4.14）：vision gather W1/W2 22.7/131.6 ms；text A
   A2A 225/1,182 ms（host 路径2×）；历史 text B allreduce 8.46 s W2。host path
   无 D2H/H2D 重叠。**当前 A+tDP 不再使用 text all-reduce**；A+tDP 的 per-card
   显存、scheduler 仍需实测；vision B/text B 仅历史对照。
6. 15s T2VA 合成 case 的 prompt 来自 10s fixture、target noise 随机；仅容量。
7. 多参考/参考音频 runtime layout 在 P1；容量报告未覆盖多参考端到端。
8. 15s target 的 VAE decode 未测；90-frame decode 17.1s，15s 需单独测。
9. P=5/6/7/8 的 text A sequence/head 映射和硬件验证尚未完成；当前只有 4 卡；
   vision tDP 不切 heads，按 t 平面调度。2026-12-27 用户决定本阶段暂缓
   P=5–8；P=1/2/4 的 W2 24-plane 结果见 §5.3。
10. v1 的 text A 为 Ulysses：sequence/head 切分 + QKV/O A2A；历史 text B 的
    Q-head 平衡 + K/V group 复制仅作对照。当前 A+tDP 的 GQA/KV 映射需按 Ulysses
    重新确认。
11. GQA operator 已做 unit/release 验证（P=2–8/partial/causal/4 卡），但尚未
    接入 model；text A 的 Ulysses A2A 前后 Q/K/V/O 布局、`GqaAttn` 同步/per-group
    和 padding 仍需集成。
12. 当前 A+tDP 的 vision 每卡完整 tower；patch/position/embedding 和 4 个 merger
    replicated。若以后改成 vision head TP/merger TP（历史 vision B 方案），需增加
    vision all-reduce/权重预算；当前不用。
13. **A+tDP 实现状态**：决策已定，但 `rt` 的 Qwen3-VL text A A2A、vision tower /
    tDP scheduler / feature gather 尚未接入；实现时必须保留全局 h,w、t 顺序和 text
    的原始 grid。
14. **W2 方案已确定**：**所有 workload 使用 A+tDP**，不再待确认。A+tDP W1≈5.45 s、
    W2≈12.32 s；W1 比历史 tDP 慢约1.64 s，W2 快约4.23 s。详见 §4.15。
15. **vision 时间切分的语义**：HF/SGLang 都按每个 temporal patch 平面建
    `cu_seqlens`（`repeat_interleave(h*w, t)`）；这是本报告 §4.11 修正的依据。
    实现必须保留全局 h,w、t 顺序和 text 的原始 grid/M-RoPE；切点必须对齐
    `temporal_patch_size=2`。若这些条件破坏，tDP 不再无损。详见
    [RESEARCH_vision_temporal_dp.md](RESEARCH_vision_temporal_dp.md) §3。

## 9. 文件/日志

- 运行记录：[.tmp/t2va_10s_capacity.log](../.tmp/t2va_10s_capacity.log)、
  [.tmp/t2va_15s_capacity.log](../.tmp/t2va_15s_capacity.log)
- 15s 合成 capacity case：[.tmp/case-T2VA-15s/](../.tmp/case-T2VA-15s/)
- 15s capacity 输出：[out/t2va_15s_capacity/](../out/t2va_15s_capacity/)
- 当前 5s/Ref2VA 记录：[.tmp/t2va_cardstats_recovered.log](../.tmp/t2va_cardstats_recovered.log)、
  [.tmp/ref2va_cardstats_recovered.log](../.tmp/ref2va_cardstats_recovered.log)
- 现有并行模型：[TODO_15_P_scaling.md](TODO_15_P_scaling.md)
- 相关研究：[RESEARCH_native_input_encoders.md](RESEARCH_native_input_encoders.md)
- vision 时间切分/算子分析：[RESEARCH_vision_temporal_dp.md](RESEARCH_vision_temporal_dp.md)
- 微型独立/无损验证：[test/vision_temporal_independence.py](test/vision_temporal_independence.py)
- vision attention 微基准：[test/vision_attn_ref.py](test/vision_attn_ref.py)、
  [test/vision_attn_bench.cpp](test/vision_attn_bench.cpp)；日志
  [.tmp/vision_attn_bench_16.log](../.tmp/vision_attn_bench_16.log)、
  [.tmp/vision_attn_bench_96.log](../.tmp/vision_attn_bench_96.log)、
  [.tmp/copy_bench_vision.log](../.tmp/copy_bench_vision.log)
- collective 微基准：[test/vision_gather_bench.cpp](test/vision_gather_bench.cpp)、
  [test/allreduce_bench.cpp](test/allreduce_bench.cpp)；日志
  [.tmp/vision_gather_w1.log](../.tmp/vision_gather_w1.log)、
  [.tmp/vision_gather_w2.log](../.tmp/vision_gather_w2.log)、
  [.tmp/allreduce_w2_f32.log](../.tmp/allreduce_w2_f32.log)、
  [.tmp/allreduce_w1_f32.log](../.tmp/allreduce_w1_f32.log)、
  [.tmp/allreduce_w2_avx2nt.log](../.tmp/allreduce_w2_avx2nt.log)、
  [.tmp/allreduce_w1_avx2nt.log](../.tmp/allreduce_w1_avx2nt.log)
- text A2A 微基准：[test/text_a2a_bench.cpp](test/text_a2a_bench.cpp)；日志
  [.tmp/text_a2a_w1.log](../.tmp/text_a2a_w1.log)、
  [.tmp/text_a2a_w2.log](../.tmp/text_a2a_w2.log)、
  [.tmp/text_a2a_w1_total.log](../.tmp/text_a2a_w1_total.log)、
  [.tmp/text_a2a_w2_total.log](../.tmp/text_a2a_w2_total.log)
- TODO：[TODO_20_self_contained_inputs.md](TODO_20_self_contained_inputs.md) §11/§12
- oneDNN TF32 硬件门控：[/mnt/dache/oneDNN/src/gpu/intel/gemmstone/dsl/ir/fma.cpp](/mnt/dache/oneDNN/src/gpu/intel/gemmstone/dsl/ir/fma.cpp)
  (`hw >= ngen::HW::XeHPC`)
- 参考模型/VAE 配置：`/mnt/dache/models/MiniMax-H3/{README.md,text_encoder/config.json,vae/config.json,audio_vae/config.json}`
