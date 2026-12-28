# RESEARCH — Qwen3-VL vision tower 按时间切分（无损）与 vision temporal DP

> 日期：2026-12-25  
> 结论：**Qwen3-VL vision attention 的每个 temporal patch 平面（`grid_thw` 的 t 维，
> 输入 2 帧经 `temporal_patch_size=2` 的 Conv3d patchify）是一个独立的
> `cu_seqlens` 段，段长 `h*w`，段内 spatial full attention，跨 t 没有 attention。**
> 因此把视频按 t patch 平面切开是**原模型语义内的精确并行**，不改变数学模型：
> 不需要 K/V all-gather、不需要 vision all-reduce、不需要 vision TP。  
> 这和 [RESEARCH_native_encoder_budgets.md](RESEARCH_native_encoder_budgets.md) §4.11
> 旧版本“t-slice 近似 / 精确需要每层 K/V all-gather”的分类相反；旧分类把
> attention 误当成“整个 reference 所有 patch 一个 full attention”。  
> 相关：[RESEARCH_native_encoder_budgets.md](RESEARCH_native_encoder_budgets.md) §4.11、
> [RESEARCH_native_input_encoders.md](RESEARCH_native_input_encoders.md) §3/§6.3、
> [TODO_20_self_contained_inputs.md](TODO_20_self_contained_inputs.md) §P0-2  
> **状态：2026-12-25 最终决定所有 workload 使用 A+tDP = text A（Ulysses）+
> vision temporal DP；实现待接入。** text A 的权重/embedding replicated，QKV/O 走
> host-staged A2A；vision 每卡完整 tower、按 t 平面切、不 TP、无 vision A2A/all-reduce，
> 最后 gather。**没有 text all-reduce**。A+tDP W1≈5.45 s、W2≈12.32 s。
> 历史 tDP（text B+vision tDP）W1 3.81 s 更快，但最终统一 A+tDP；vision B、text B
> 保留为历史/对照。预算数字见 §5。

## 0. 结论摘要

1. **视觉塔没有跨时间 attention。** HF `get_vision_cu_seqlens(..., merge_temporal=False)`
   的默认构造是 `repeat_interleave(h*w, t)`；Qwen3-VL 调用时没有传
   `merge_temporal=True`。SGLang 的 `compute_cu_seqlens_from_grid_numpy` 也是
   `np.repeat(h*w, t)`。所以一个 `[t,h,w]` 视频实际是 t 个 `h*w` 段的
   block-diagonal attention，不是 `t*h*w` 的 full attention。
2. **t-slice 是精确的。** 按上述段边界切，[t,h,w] 的每个 t 平面与单独跑
   [1,h,w] 的对应输出逐行等价（只差浮点结合顺序）。W1 的 `t=4` 因此可以
   4 张卡各 1 个平面，不再有“单 reference 无法 vision 并行”的限制。
3. **不需要 K/V 交换。** 既然跨 t 没有 attention，就不存在“本卡 Q slice 需要
   其它 t 的 K/V”的问题。旧 §4.11 的 278.6 MB/layer、7.52 GB、11.28 GB/card
   是给一个不存在的 full-attention 语义算的，**作废**。
4. **视觉 FLOPs 要按段重算。** W1 vision 不是 45.6 TFLOP 而是 **21.35 TFLOP**；
   W2（15s 视频 + 9 图）vision 不是 ~0.51 PFLOP 而是 **128.10 TFLOP**。
   总量：W1 **235.75 TFLOP**、W2 **1.768 PFLOP**。270 TFLOPS 时 compute
   **0.87 / 6.55 s**；150 TFLOPS 时 **1.57 / 11.79 s**。
5. **vision temporal DP 的核心代价只是 vision 权重 replicated。** 每卡完整 vision
   tower **0.832 GiB**（相对 vision B 的 0.400 GiB/卡多 0.432 GiB），没有每层
   vision collective；最后把 pooler + 3 个 deepstack 的输出 gather 给 text A。
   **当前 A+tDP 的 text A 权重/embedding replicated，总量 35.98 GiB/卡**（历史
   text B+tDP 是 10.43 GiB）；仍必须 streaming。
6. **预算排序发生变化。** W1：temporal DP **2.84 s** < hybrid 2.91 < vision B 3.10
   < A 5.34；W2：A 11.88 < temporal DP **12.00** < hybrid 12.40 < vision B 13.84。
   temporal DP 在 W1 最优、W2 超过 vision B 并接近 A。**最终决定所有 workload
   使用 A+tDP**（text A+vision tDP）；历史 tDP 仅作对比。
7. **Step-1 实测（2026-12-25）**：vision attention 16 heads ~2.3 ms/层、96
   head-segments ~12.58 ms/层；vision gather W1/W2 22.7/131.6 ms；历史 text B
   allreduce host-sum AVX2 NT 1.64/8.46 s（scalar 1.71/8.81；W1/W2，100 calls）。按这些实测，
   tDP provisional **W1≈3.81 s、W2≈16.55 s**。text A A2A 实测 W1/W2
   **225/1,182 ms** (text+vision 352/1,921 ms)，A provisional **W1≈5.55 s、
   W2≈12.93 s**；text A+vision tDP (A+tDP) **W1≈5.45 s、W2≈12.32 s**（优于 A）。
   结论：**最终所有 workload 使用 A+tDP**（W1≈5.45 s、W2≈12.32 s）；W1 的 tDP
   3.81 s 更快但不再作为当前方案。见 §5.4–§5.7。

## 1. 证据

### 1.1 HF / SGLang 的实现语义

- 模型配置 `vision_config`：`depth=27`、`hidden_size=1152`、`num_heads=16`、
  `head_dim=72`、`intermediate_size=4304`、`patch_size=16`、
  `temporal_patch_size=2`、`spatial_merge_size=2`、
  `num_position_embeddings=2304`、`deepstack_visual_indexes=[8,16,24]`。
  见 [/mnt/dache/models/MiniMax-H3/text_encoder/config.json](/mnt/dache/models/MiniMax-H3/text_encoder/config.json)。
- 几何：90-frame fixture 的 video grid 为 `[4,48,84]` → 16,128 patch / 4,040 token；
  15s@2fps → `t=15`、60,480 patch / 15,120 token；I2VA image grid 为 `[1,48,84]`
  → 4,032 patch / 1,008 token。
- HF helper `get_vision_cu_seqlens`
  ([vision_utils.py](/mnt/dache/cheapfusers/.venv-xpu/lib/python3.12/site-packages/transformers/vision_utils.py),
  `43-66`) 的注释写得很直接：
  - `merge_temporal=False`（默认）：`seqlens = repeat_interleave(h*w, t)`，
    “each frame is its own attention segment”；
  - `merge_temporal=True`：`seqlens = t*h*w`，才是一个 clip 一个段。
  Qwen3-VL 的 vision forward 调用 `get_vision_attention_seqlens(grid_thw,
  self.config, kwargs=kwargs)`，没有传 `merge_temporal`，即走默认的 per-t 段。
- HF `Qwen3VLVisionAttention.forward`
  ([modeling_qwen3_vl.py](/mnt/dache/cheapfusers/.venv-xpu/lib/python3.12/site-packages/transformers/models/qwen3_vl/modeling_qwen3_vl.py),
  `259-310`）按 `cu_seqlens` 的每个段分别做 attention；
  flash path 把同一个 `cu_seqlens` 直接传给 kernel。`Qwen3VLVisionBlock` 的
  `cu_seqlens` 从 vision model forward 传入，不是 text 的 sequence 边界。
- SGLang `Qwen3VLMoeVisionModel.forward`
  ([qwen3_vl.py](/mnt/dache/cheapfusers/sglang/python/sglang/srt/models/qwen3_vl.py),
  `927-931`) 在 `_prepare` 里建 `token_cu_seqlens = np.repeat(h*w, t)`，再转成
  `cu_seqlens` 传给所有 vision blocks。`compute_cu_seqlens_from_grid_numpy`
  ([utils.py](/mnt/dache/cheapfusers/sglang/python/sglang/srt/models/utils.py), `46-65`)
  也 `np.repeat(arr[:,1]*arr[:,2], arr[:,0])`。
- 配置里没有 window attention、没有 `merge_temporal` 开关、没有 temporal
  pooling/conv 输出；merger 只做 2×2 spatial merge。视觉塔里唯一的跨帧算子
  是 patch embed 的 `temporal_patch_size=2` Conv3d。

### 1.2 微型实测（不加载大权重）

脚本：[vision_temporal_independence.py](test/vision_temporal_independence.py)。

用一个最小 `Qwen3VLVisionModel`（depth=2、hidden=16、2 heads、t=3、h=w=4、
spatial_merge=2、temporal_patch=2、deepstack=[0]）验证：

- 把 t=1 的像素全部改掉，t=0 的输出行 max abs diff = **0.0**；说明没有跨 t
  信息流。
- 一次性跑 `[3,4,4]` 与分两次跑 `[2,4,4]` + `[1,4,4]`，拼接后 pooler /
  deepstack / last_hidden 的 max abs diff 分别约 **7.5e-9 / 6.5e-9 / 7.5e-9**
  （浮点结合顺序差异，不是语义差异；脚本每次随机种子固定）。
- 结论不是靠着“小模型近似”，而是直接验证了 attention 段边界和各项算子
  的时间无关性；真实模型走同一套代码路径（HF/SGLang 都用同样的
  `cu_seqlens` 构造）。

## 2. 算子逐个看：时间维在哪里混合

记号：一个 video reference 的 `grid_thw=[t,h,w]`，每个 temporal patch 平面
有 `N=h*w` 个 patch；`temporal_patch_size=2`，所以一个 t 平面来自输入
2 帧；vision hidden `H=1152`，16 heads，`head_dim=72`。

| 算子 | 时间维行为 | 按 t 平面切开后 | 精确条件/备注 |
|---|---|---|---|
| 媒体预处理（resize、2fps 采样、temporal patch 分组） | 决定 `t,h,w` 和像素分组 | **不能**各 slice 独立做 | 必须先全局预处理/采样，再沿已经形成的 t 平面切；否则采样相位、resize、grid 都可能变 |
| patch embed（Conv3d 3→1152，kernel/stride `[2,16,16]`） | 只混一个 temporal patch 内的 2 帧 + 16×16 空间 | 精确 | 切点必须在 t 平面边界；不能在 2 帧内部切 |
| learned position embedding（2304=48×48 表，bilinear 到 h,w） | 只依赖 h,w，按 t 重复 | 精确 | 每段仍用原始 h,w（不能因 slice 改变 resize）；`[1,h,w]` 生成的 pos 行与全量对应行一致 |
| vision 2D axial RoPE（head_dim 72，旋转 36） | h,w 两个轴；t 不参与，按 t 重复 | 精确 | `get_vision_position_ids(..., include_temporal=False)`；SGLang `rot_pos_emb` 同样 repeat t |
| LayerNorm / QKV / O / MLP | 逐 token | 精确 | 无跨 token 归约（LayerNorm 只在 hidden 维） |
| **attention** | **每个 t 平面 `h*w` 段内 spatial full、非 causal；跨 t 无 attention** | **精确** | 不能再把 `h*w` 平面内部切开而不换 K/V；t 方向可以任意切 |
| patch merger（2×2 spatial merge，1152→4608→5120） | 只做空间 2×2 | 精确 | h,w 必须保持完整且是 merge 的倍数；t 不参与 |
| deepstack merger（block 8/16/24 后，同样 spatial 2×2） | 只做空间 2×2 | 精确 | 每个 t 平面提取自己的 deepstack；最后和 pooler 一起 gather |
| text MRoPE（text 侧） | 视觉 token 的位置包含原始 t 坐标 | 必须保留全局 grid | 不能把 split 后的 `[1,h,w]` 当成 text 侧的 grid；否则 text 的 M-RoPE 位置和视觉 token 分组会变 |
| 输出 gather | pooler + 3 deepstack 共 4 个 5120 维流 | 需要一次 gather | 当前 A+tDP 的 text A 在 A2A 后需要 full sequence，仍要 gather；不是 attention 的要求 |

一句话：**vision tower 把时间维做成了 batch-like 的独立段；真正跨 token 的
只有“段内 spatial full attention”。** 所以 t 维是天然的、免费的数据并行维。

## 3. 精确性的边界条件

把上面的表收成可执行的验收条件：

1. **先全局预处理，后切 t。** 使用同一个 Qwen3-VL processor 完成 resize、
   2fps 采样、temporal patch 合并，得到全局 `pixel_values` 和 `grid_thw`；
   再按 t 平面切片。不要让每张卡单独跑预处理/采样。
2. **切点对齐 temporal patch。** 一个 t 平面就是输入 2 帧；不能把 2 帧拆到
   两张卡。15s@2fps=30 帧→`t=15`；W1 的 90 帧 fixture 是 `t=4`。
3. **保持 h,w 不变。** position embedding 的 bilinear 插值、2D RoPE、2×2
   spatial merge 都依赖 h,w；每段用 `[1,h,w]`，不要改分辨率。`h,w` 必须满足
   spatial merge 的整除条件（本模型 48×84，均满足）。
4. **保持 token 顺序。** 原始顺序是 t 外层；切片输出按 t 顺序（再拼回）即可。
   不能按 rank 任意重排；如果做多 reference，要按原始 reference/t 索引恢复。
5. **text 侧保留全局 `grid_thw` 和原顺序。** 输出 features 拼回原顺序后，
   text 的 M-RoPE 仍用原始 `[t,h,w]`；不要把分段后的 grid 传给 LLM。
6. **pooler 和 3 个 deepstack 都要 gather。** 少 gather 任何一路都会改变 text
   deepstack 注入结果。
7. **纯 t-slice DP 需要每卡完整 vision 权重/全部 16 heads。** 若同时做 head
   TP（vision B），那是另一种方案：每卡持有全部 t、只有部分 heads，attention
   不需要跨 t 的 K/V，但每层要 vision all-reduce。**两种方案不要混用**；
   “head TP + t-slice + 每层只换部分 K/V”是第三种方案，不是纯 DP。
8. **浮点等价不是逐位等价。** 全量 `[t,h,w]` 与分段 `[1,h,w]` 的 GEMM/attention
   批次形状不同，可能有 1e-8 量级的结合顺序差异（BF16 实际更大）。语义无损，
   但不要用 bit-identical 做验收；用 atom/relative、以及下游 text 输出的
   数值对拍。
9. **首尾帧的 temporal padding。** 如果 processor 对不足 2 帧/最后一组有 pad，
   该 pad 已包含在最后一个 t 平面内；不要在切分时单独移除或复制。以 processor
   产出的 `grid_thw` 为准。

## 4. 并行设计：temporal DP（tDP）

### 4.1 任务单元与调度

- **任务单元**：一个 reference 的一个 t 平面（`h*w` patches，`h*w/4` 个
  合并后 vision token）。它是原模型 attention 的一个完整段，也是最小的
  **无损**切分单元。
- 一个 reference 可以产生 `t` 个任务；多个 reference 把各自的任务摊平。
  image 是 `t=1`，所以一个 image 就是一个任务；视频是 `t` 个任务。
- 负载均衡按 FLOPs 估计，而不是按 reference 数量：一个 t 平面的每层成本
  约 `N * 30.449664 MFLOP + 4*N^2*1152 FLOP`（`N=h*w`），27 层再乘 27。
  W2 的视频平面和 9 张图都是 48×84（N=4032），每个任务成本相同；若换到其它
  分辨率，按上式（attention 部分 ∝ N²）估成本，不要只数任务数。
- **W1**：`t=4`，4 个任务；P=4 各 1 个，P=2 各 2 个，P=8 只有 4 个活跃
  任务（text 仍用 8 卡；vision 总 FLOPs 只有 21.35T，占比小，见 §5）。
- **W2**：15s 单视频 + 9 图 = 24 个任务；P=4 时可均分到 6 个任务/卡、
  ~24,192 patches/卡（4/4/4/3 视频平面 + 图片补齐）。
  如果 W2 是 3 个 5s 视频，总 t 平面仍是 15 个，调度不变。
  任务数不足时不要强行把 task 再切到 h/w；需要 K/V exchange，失去纯 DP 的
  简单性。
- **多 reference**：reference-level DP 是“每个 reference 一个任务”的特例；
  tDP 是更细的同一种调度。两者都用同一套 `t` 顺序恢复逻辑。
- **调度伪代码**（LPT）：`tasks = [(ref, t_idx, N=h*w)]`；每个 task 的估算成本
  `27*N*(30.449664e6 + 4*N*1152)`；按成本从大到小，放到当前累计成本最小的 rank；
  输出按 `(ref, t_idx)` 索引恢复。W1 4 个任务、W2 24 个任务，P=4/8 都能直接套。

### 4.2 通信/内存

- **vision 权重**：每卡完整 27 层 + patch/position/mergers = **0.832 GiB**；
  不按 head/MLP 切，不需要 vision 每层 all-reduce/A2A/K/V exchange。
- **每层通信**：无。前向是 t 个独立段的本地计算。
- **输出 gather**：pooler + 3 deepstack 共 4 个 `[vision_tokens, 5120]` 流（SGLang
  形态拼成 `[vision_tokens, 4*5120]`）在 A+tDP 的 text A 每卡都需要完整一份；按 t 顺序
  拼接后一次 all-gather。
  - W1：4×4,040×5120×2 bytes ≈ **0.17 GB**；
  - W2：4×24,192×5120×2 bytes ≈ **0.98 GB**（按约 24k vision token 口径）；
  - 这就是 §5 的 vision gather 项，远小于 vision B 的每层 2 次 all-reduce。
- **当前 A+tDP 的 text 部分**：text A（Ulysses），权重/embedding replicated，
  QKV/O host A2A；**没有 text all-reduce**。vision tDP 只更换 vision 侧的切分方式；
  历史 text B 的 full sequence+all-reduce 作为对照。
- **per-card vision activation**：tDP 只保留本卡分到的 t 平面；W1 约 4,032 patch
  （hidden ~9 MB），W2 P=4 约 24k patch（hidden ~56 MB），低于 vision B 的
  full 96,768 patch（~223 MB）。text A 的 full sequence/A2A 状态和 text hidden/MLP 才是主要显存。
  最终 gather 后每卡拿到完整的 4×5120 features（W2 约 0.98 GB）。
- **phase**：vision 权重 replicated 到每卡；当前 A+tDP 的 text A 权重/embedding
  replicated + vision 约 **35.98 GiB/卡**；仍 > 7.54 GiB，必须 host/disk streaming；
  host text package 35.98 GiB 与 DiT package 的 phase 约束不变。

### 4.3 与其它方案的关系

- **reference DP**：只按 reference 分；W1 单 reference 会只剩 1 卡做 vision。
  tDP 把 reference 再拆成 t 个平面，是严格更细的 DP；语义等价。
- **vision B（head TP）**：每卡完整 t、1/P 的 heads；每层 2 次 vision
  all-reduce；无跨 t 的 K/V。tDP 每卡完整 heads、1/P 的 t 平面；无每层
  vision collective。两者都保留 full spatial attention，只是切的维度不同。
- **vision A（Ulysses）**：按 token/head 切，QKV/O A2A + gather；权重
  replicated。历史方案，仍可作为 W2 的对照。
- **B-rep（vision replicated）**：每卡完整 vision、full t；无 vision
  all-reduce/gather，但 vision 计算 P×。按修正后的 vision FLOPs，W1 3.06s /
  W2 13.31s（270 TFLOPS），150 TFLOPS 下 W2 约 19.69s；均慢于 tDP。若不做 tDP，
  可作为避免 vision allreduce 的备选。
- **当前 A+tDP**：text A 已经做 sequence/head 切分；A2A 后每卡仍需 full
  sequence，因此 vision gather 保留。若未来把 vision feature 的路由合并进 text
  A2A，可再减少一次独立 gather。

## 5. 预算（修正后）

### 5.1 FLOPs 公式

- 每 patch 每层（不含 attention）：
  `QKV+O+MLP = 3*2*H^2 + 2*H^2 + 2*2*H*I`
  `= 30.449664 MFLOP`（H=1152, I=4304）。
- 每个 t 平面每层 attention（QKᵀ + softmax·V）：
  `4 * N^2 * head_dim * heads = 4*N^2*1152`。
- 27 层，t 个平面；总 vision FLOPs =
  `27 * t * [N*30.449664M + 4*N^2*1152]`。

### 5.2 修正后的值

| workload | 切分 | vision FLOPs | text FLOPs | 合计 |
|---|---:|---:|---:|---:|
| W1（90-frame ref，t=4） | 4×4032 | **21.350 T** | 214.4 T | **235.750 T** |
| W2（15s video，t=15） | 15×4032 | **80.063 T** | — | — |
| W2（9 images，t=1） | 9×4032 | **48.038 T** | — | — |
| W2 合计 | 24 个 t 平面 | **128.100 T** | ~1.640 P | **1.768 P** |

- W1 旧值 45.6 T 是“整 reference 一个 16,128-token full attention”算的；实际
  4 个 4,032-token 段的 attention 合计 8.09 T，加上 13.26 T 非 attention，
  共 21.35 T。
- W2 旧值 ~0.51 P 同时受两个错误影响：按整 reference full attention，且把每张图
  当成 1008 个 patch（实际每张图是 48×84=4032 patch、1,008 个 token）。按正确
  image 几何 + 分段 attention，实际 80.06 T（video）+ 48.04 T（9 图）。
  I2VA fixture 的 image grid 为 `[1,48,84]`（[fixtures/h3/README.md](../fixtures/h3/README.md)），
  即 4,032 patch → 1,008 token。
- 旧 §4.11 里 W1 “段内约 21.3 T”恰好是本次的正确分段值，但当时它是作为
  “近似”写的；实际这就是原模型语义。
- 本文只重算 vision；text 的 214.4T / ~1.64P 沿用报告原口径，未在本次重新推导。
- 270 TFLOPS（DiT 实测标定）：compute **0.87 / 6.55 s**；
  150 TFLOPS：**1.57 / 11.79 s**。

### 5.3 方案对比（P=4；时间单位 s）

> 下表是 270 TFLOPS / 9 GB/s 的**纸面基线**；step-1 attention 实测见 §5.4，
> 其余 text allreduce/gather 协议仍待实测。

| 方案 | W1 数据 GB | W1 compute | W1 合计 | W2 数据 GB | W2 compute | W2 合计 |
|---|---:|---:|---:|---:|---:|---:|
| A（text+vision Ulysses） | 40.21 | 0.87 | **5.34** | 47.94 | 6.55 | **11.88** |
| B（text+vision TP） | 20.07 | 0.87 | **3.10** | 65.66 | 6.55 | **13.84** |
| hybrid（text B + vision A） | 18.30 | 0.87 | **2.91** | 52.69 | 6.55 | **12.40** |
| **tDP（text B + vision t-slice）** | **17.69** | 0.87 | **2.84** | **49.04** | 6.55 | **12.00** |

150 TFLOPS 时 compute 换成 1.57/11.79，合计分别为：
A 6.04/17.11、B 3.80/19.08、hybrid 3.61/17.64、tDP **3.54/17.24**。

- tDP 的数据量：
  - W1：weights `10.433 GiB≈11.20 GB` + text all-reduce 6.32 + vision gather
    0.17 = **17.69 GB**（/9 GB/s = 1.97 s，+compute 0.87 s = 2.84 s）。
  - W2：11.20 + 36.86 + 0.98 = **49.04 GB**（5.45 s + 6.55 s = 12.00 s）。
- 相对 vision B：tDP 多 `0.832-0.400=0.432 GiB/card`（0.46 GB）vision 权重，
  但去掉 vision all-reduce 3.01/18.06 GB，只加 0.17/0.98 GB gather：
  - W1：20.07 + 0.46 - 3.01 + 0.17 = 17.69 GB；
  - W2：65.66 + 0.46 - 18.06 + 0.98 = 49.04 GB。
- 相对 A：W1 省掉 replicated 权重的大头（38.63→11.20）；W2 则 A 的 A2A 总量
  9.31 GB 远低于 B 的 54.92 GB，但 A 的权重 replicated 38.63 GB；两边相抵，
  A W2 11.88 只比 tDP 12.00 快 0.12 s。
- **结论**：tDP 在 W1 最优；W2 超过 vision B（13.84），离 A 只差 0.12 s。
  **2026-12-25 最终决定所有 workload 使用 A+tDP（text A+vision tDP）**；vision B/text B
  作为历史/对照。150 TFLOPS 下相对排序基本不变。
- 这些都是 host-staged 通信加总；若以后有 device P2P，B/hybrid/A 的
  all-reduce/A2A 项会改善，需要重算；tDP 的 gather 也会改善。tDP 的核心
  优势“无每层 vision collective”不依赖 P2P。

### 5.4 Step-1 实测（2026-12-25，attention 部分）

硬件：4×A750 的 card 0；H3 production attention `build/den`；S=4032（一个 temporal
patch 平面）、16 heads、head_dim 72 **zero-pad 到 128**，Q 乘 `sqrt(128/72)=4/3`
（使 kernel 的 `1/sqrt(128)` 等于 vision 的 `1/sqrt(72)`）；V 上部 56 维为 0。
输入由 [vision_attn_ref.py](test/vision_attn_ref.py) 生成；bench 为
[vision_attn_bench.cpp](test/vision_attn_bench.cpp)。正确性对拍：
cos ≈ 0.999997，band（2e-3+6e-3|v|）out-of-band=0，全部 ref block PASS。

| 项（S=4032, 27 layers） | 实测 |
|---|---:|
| 1 head × 1 segment | ~0.25–0.31 ms |
| **16 heads × 1 segment（W1 每卡每层）** | **~2.3 ms**（重复 2.2–2.3） |
| **96 head-segments（W2 每卡每层：6 t 平面 ×16 heads）** | **12.58 ms** |
| W1 每卡 attention（27 层） | **~62 ms**（旧 270 TFLOPS 估算 ~30 ms） |
| W2 每卡 attention（27 层） | **~340 ms**（旧估算 ~180 ms） |
| W1 effective / padded | **~32–34 / ~57–61 TF/s/card** |
| W2 effective / padded | **~35.7 / ~63.5 TF/s/card** |

- **padding 使算力乘 1.78×**（72→128）；H3 kernel 在 padded FLOPs 上达到
  ~57–63 TF/s/card（理想 67.5 的 85–94%），但按 D72 有效算力只有 ~32–36 TF/s/card
  （约 270/4 的 48–53%）。所以旧 270 TFLOPS 预算对 vision attention 偏乐观。
- 若只替换 attention、text/nonattention/gather 仍沿用原预算，tDP 总量暂为
  **W1≈2.87 s、W2≈12.16 s**（原 2.84/12.00）；排序不变（W2 A 仍略快）。这里的
  text allreduce 仍是 270/9GB/s 预算，不是实测协议。
- **D72 原生 kernel 的潜在收益**：若达到与 padded 相同的 kernel 效率，W1 约
  35 ms、W2 约 191 ms；可省 W1 ~27 ms、W2 ~149 ms。padding 目前可接受，但后续
  值得做 D72 kernel，尤其 W2。
- **copy_bench**（4 卡 H2D 9.62–9.84、D2H 10.77–10.82 GB/s；16 次取优）给出的
  下界：vision gather W1 ~21 ms、W2 ~126 ms；text allreduce W2 36.86 GB/card 的
  纯 copy 下界 ~3.4–3.8 s。**text allreduce 仍是 W2 最大项**；协议/同步微基准
  已由 §5.5 的 host-sum/allreduce 微基准测量。
- 日志：[.tmp/vision_attn_bench_16.log](../.tmp/vision_attn_bench_16.log)、
  [.tmp/vision_attn_bench_96.log](../.tmp/vision_attn_bench_96.log)、
  [.tmp/copy_bench_vision.log](../.tmp/copy_bench_vision.log)。
- 注意：以上是 card 0 单卡结果；4 卡同时跑同一 vision phase 的功耗/频率、以及
  与 text allreduce 并发时的实际时间，仍需在完整 phase 里测。
- 复现：

  ```bash
  ./.venv-xpu/bin/python rt/test/vision_attn_ref.py .tmp/vision_attn_ref 4032
  (cd rt && make build/vision_attn_bench)
  (cd rt && ./build/vision_attn_bench ../.tmp/vision_attn_ref build/den 16 10 build/kernels)
  (cd rt && ./build/vision_attn_bench ../.tmp/vision_attn_ref build/den 96 5 build/kernels)
  ```


### 5.5 Step-1 实测：vision gather / text allreduce（2026-12-25）

**vision gather**（host-staged all-gather；4 卡各 1 线程、共享 host 输出）：

| workload | 总 bytes | 每卡 D2H+H2D | 实测 | 备注 |
|---|---:|---:|---:|---|
| W1（4,040 token） | 165.5 MB | 206.9 MB | **22.73 ms** | 9.10 GB/s/card |
| W2（24,192 token） | 990.9 MB | 1,238.6 MB | **131.59 ms** | 9.41 GB/s/card |

- 必须用 **每卡一个线程**；单线程发四张卡的 copy 会串行（W2 约 503 ms）。
- 不要把 full tensor 再拷成四份 host buffer：W2 separate-host 模式约 637 ms（host copy 约 503 ms）。共享 host buffer + 每卡线程是最优简单路径。
- 报告旧模型（0.98/0.17 GB at 9 GB/s）给 W2 109 ms/W1 19 ms；实测 132/22.7 ms，约 +20%。

**text allreduce**（host-sum/broadcast：D2H 全 T → host 求和 → H2D 全 T；4 卡每卡 1 线程，host sum 16 线程）：

| workload | per-call T | copy-only | copy-only×100 | host-sum-only | full（f32 sum） | full×100 |
|---|---:|---:|---:|---:|---:|---:|
| W2（24,000 token） | 245.76 MB | 51.31 ms | **5.13 s** | 26.99 ms | **88.08 ms** | **8.81 s** |
| W1（4,113 token） | 42.12 MB | 9.13 ms | **0.91 s** | 5.61 ms | **17.13 ms** | **1.71 s** |

- 报告旧模型（ring 1.5T/card at 9 GB/s）给 W2 **4.10 s**、W1 **0.70 s**。实测 copy-only 已经是
  5.13/0.91 s；加上 host 求和后是 8.81/1.71 s（**约 2.1×/2.4×**）。
- 原因不是带宽数字：**host 路径是单管道、D2H/H2D 不重叠**（[TODO_03_txrx_overlap.md](TODO_03_txrx_overlap.md)
  已证）；简单 host-sum allreduce 每卡 host 内存流量是 `D2H T + H2D T`，再把 4 份 host
  数据求和/写出，合计约 **13T 全卡、3.25T/card**（旧模型只算 1.5T/card）。copy-only
  已从 1.5T 变成 2T/card，host 求和再加约 27 ms/call。
- 线程很关键：W2 f32 host sum 用 4 线程时 full 约 133.0 ms/call（100 calls 13.30 s），
  16 线程约 88.1 ms；实现时必须把 host 求和并行到 16 线程左右。ring/device-add
  预计也只能做到 3T/card 左右（~7.7 s/100 calls），不可能回到 4.1 s。
- **AVX2 host sum**：AVX2 普通 store 版 W2 host sum 27.6 ms、full 87.3 ms（100 calls
  8.73 s），与 scalar f32 基本一样；**AVX2 + non-temporal store（avx2nt）** 把 host sum
  降到 **23.5 ms**、full **84.6 ms（100 calls 8.46 s）**，W1 16.4 ms（1.64 s）。
  1024 KiB 对拍 0/524288 个 bf16 word 差异，与 scalar f32 逐位一致。AVX2 本身
  没有收益（host sum 是内存带宽瓶颈）；NT 只省输出写 allocate，约省 0.35 s W2。
  再提高线程数（32/64）基本不变。
- 日志：[vision_gather_w1.log](../.tmp/vision_gather_w1.log)、
  [vision_gather_w2.log](../.tmp/vision_gather_w2.log)、
  [allreduce_w2_none.log](../.tmp/allreduce_w2_none.log)、
  [allreduce_w2_u64.log](../.tmp/allreduce_w2_u64.log)、
  [allreduce_w2_f32.log](../.tmp/allreduce_w2_f32.log)、
  [allreduce_w1_none.log](../.tmp/allreduce_w1_none.log)、
  [allreduce_w1_u64.log](../.tmp/allreduce_w1_u64.log)、
  [allreduce_w1_f32.log](../.tmp/allreduce_w1_f32.log)、
  [allreduce_w2_avx2.log](../.tmp/allreduce_w2_avx2.log)、
  [allreduce_w2_avx2nt.log](../.tmp/allreduce_w2_avx2nt.log)、
  [allreduce_w1_avx2.log](../.tmp/allreduce_w1_avx2.log)、
  [allreduce_w1_avx2nt.log](../.tmp/allreduce_w1_avx2nt.log)。

**对 tDP 预算的影响（provisional）**

- 用实测 attention/collective（AVX2 NT allreduce）+ 9 GB/s 权重/270 TFLOPS
  text/nonattention：**tDP W1 ≈ 3.81 s、W2 ≈ 16.55 s**（原 2.84/12.00；scalar f32
  allreduce 为 3.88/16.90）。
- **W2 的架构比较已经由 §5.6/§5.7 确认**：text allreduce 约 8.5 s（历史 text B）；
  A W2≈12.93 s；**A+tDP W2≈12.32 s**。**最终决定所有 workload 使用 A+tDP**；
  W1 的 tDP 3.81 s 更快但不再作为当前方案。
- 下一步优先级：① 将 A+tDP 接入实现；② 若之后仍需要优化，评估 device-add ring /
  更多 P2P；③ D72 attention kernel（相对收益小）。

### 5.6 Step-1 实测：text A（Ulysses）A2A（2026-12-25）

- bench：[test/text_a2a_bench.cpp](test/text_a2a_bench.cpp)。**P=4、每卡 1 线程、只算
  peer-send（self chunk 是 device d2d，和现有 DiT A2A 代码一致）；50 层**。
- 输入是报告 A 方案的口径：text A2A **W1 0.965 GB、W2 5.66 GB/card/prompt**
  （A 总 A2A 减去 vision A），即 tx 字节；host 路径还要 D2H+H2D，约 **2×**。
  该体积也与实际 text 形状一致：W2 raw QKV+O = 50×24,000×15,360×2 ≈36.86 GB，
  ×0.153≈5.64 GB；W1 raw 6.32 GB×0.153≈0.97 GB。

| 项（P=4，50 层） | W1 | W2 |
|---|---:|---:|
| text A2A tx/card/prompt | 0.965 GB | 5.66 GB |
| text A2A **host path** | 1.93 GB | 11.32 GB |
| text A2A 实测 | **225.2 ms** | **1,182.2 ms** |
| 每卡 host 带宽 | 8.57 GB/s | 9.58 GB/s |
| 旧预算 tx-only at 9 GB/s | 107.2 ms | 628.9 ms |
| text+vision A2A 实测 | **351.5 ms** | **1,920.5 ms** |

- text A2A host 路径是旧 tx-only 预算的 **约2.1×/1.88×**；和 allreduce/gather 一样，
  D2H/H2D 不重叠。text+vision 合计也约 1.9×（W1/W2 = 351.5/1,920.5 ms）。
- **A 方案重新估算**（用实测 attention + 实测全 A2A，权重仍用 9 GB/s）：
  **A W1≈5.55 s、W2≈12.93 s**（原5.34/11.88）；**tDP W1≈3.81 s、W2≈16.55 s**。
  因此：**W1 tDP 仍明显更好；W2 A 明显更好（约 12.9 vs 16.55 s）**。
- 结论：A 比 tDP 好，但 **text A+vision tDP (A+tDP)（§5.7）更优**：W1≈5.45 s、
  W2≈12.32 s。**最终所有 workload 使用 A+tDP**。
- 局限：本 bench 只测 host 传输，不含 QKV cinfba 压缩/解压、布局/同步和 kernel
  时间；文本 A2A 的实际时间会略高。self chunk 是 device d2d，未计入 host 路径。
- 日志：[.tmp/text_a2a_w1.log](../.tmp/text_a2a_w1.log)、
  [.tmp/text_a2a_w2.log](../.tmp/text_a2a_w2.log)、
  [.tmp/text_a2a_w1_total.log](../.tmp/text_a2a_w1_total.log)、
  [.tmp/text_a2a_w2_total.log](../.tmp/text_a2a_w2_total.log)。

### 5.7 当前预算：text A + vision tDP（A+tDP）

- text A 的 text 权重 replicated、text A2A；vision tDP 的完整 vision 权重、
  按 t 平面切、无 vision A2A/TP、最后 gather。总权重仍是 **35.98 GiB/card
  =38.63 GB**（与 A 相同），只是 vision 用 gather 代替 A2A。
- 数据：weights38.63GB/9=4.292s；text A2A实测0.225/1.182s；vision gather
  0.023/0.132s；compute 用 tDP 实测0.905/6.709s。

| P=4，270 TFLOPS | W1 | W2 |
|---|---:|---:|
| weights | 4.292 s | 4.292 s |
| text A A2A | 0.225 s | 1.182 s |
| vision tDP gather | 0.023 s | 0.132 s |
| compute | 0.905 s | 6.709 s |
| **合计** | **5.45 s** | **12.32 s** |

- 对比：tDP **3.81/16.55**；A **5.55/12.93**；A+tDP **5.45/12.32**。
  **W1 tDP 最好；W2 A+tDP 最好**；A+tDP 比 A 少 vision A2A（换 gather），比 tDP
  少 text allreduce（但多 text A2A 和 replicated text 权重）。
- 150 TFLOPS 敏感度（compute×1.8）：A+tDP **6.17/17.68s**；tDP **4.53/21.92s**；
  A **6.27/18.29s**。排序不变。
- **结论**：**所有 workload 使用 A+tDP**。A+tDP 优于 text A+vision A；W1 比历史
  tDP 慢约1.6 s，但 W2 快约4.2 s，且统一 text 模式。A 已被 A+tDP 支配。
- 预算表见 [RESEARCH_native_encoder_budgets.md](RESEARCH_native_encoder_budgets.md)
  §4.15。

## 6. 实现建议与验收

### 6.1 native 实现

- vision attention 直接按 `cu_seqlens` 的 `t` 个小段做；每段 `N=h*w`，
  16 heads、head_dim 72、非 causal；不要用一个 `t*h*w` 段。
- tDP 路径不需要 vision 的 head-TP/MLP-shard 与每层 all-reduce；vision
  权重按完整层加载/流式 fetch。当前 A+tDP 的 text A 走 QKV/O A2A，没有 text
  all-reduce；text GQA 布局需随 A2A 接入。
- 调度器：输入每个 reference 的 `(t,h,w)`，生成 `t` 个 task；按 §4.1 的
  FLOPs 估算做 LPT 分配；记录 `(reference_id, t_index)`，输出按该索引恢复。
- 输出：每个 task 产出的 pooler + 3 deepstack（SGLang 形态是拼成
  `[N,4*5120]`）先按 t 顺序拼接 reference，再跨 rank all-gather；text
  的 `grid_thw` 仍用全局值。
- 多参考：reference 顺序、每个 reference 的 t 顺序、特殊 token 数量要
  和 text layout 一致；不要用 split 后的 grid 重建 prompt。

### 6.2 验收清单

1. **单元语义**：t=3 或 t=4 的小模型/小 shape：全量 `[t,h,w]` vs t 段，
   pooler + deepstack 的 max abs/rel；期望 BF16 量级误差，不接受
   “必须 bit-identical”。
2. **独立性**：改 t=1 输入，t=0 输出不变（**应为 0**，就像 §1.2）。
3. **真实模型**：用标准权重跑 90-frame fixture，全量 vs 4-way tDP 的
   pooler/deepstack；再跑 15s 视频 15 个 t 平面。
4. **text 对拍**：tDP gather 后，和全量 vision 的 text prompt features /
   deepstack 注入结果对拍；确认 M-RoPE 位置、reference 顺序、特殊 token
   未变。
5. **调度**：W1 t=4（P=2/4/8）、W2 24 个 task（P=2/4/8）的负载和顺序；
   P=8 单 4-t reference 只有 4 个 vision task 活跃，确认这不是 bug。
6. **性能**：attention（§5.4）、gather/allreduce（§5.5）、text A A2A（§5.6）
   与 A+tDP（§5.7）均已估算；**最终决定所有 workload 使用 A+tDP**，下一步进入
   实现。

### 6.3 复用/边界

- 当前 `L2` 缓存 / weight streaming 按完整 vision 层加载，不依赖 head shard；
  tDP 反而少一套 vision TP 权重布局。
- SGLang 现有 `run_dp_sharded_mrope_vision_model` 是按 **item** 分；如果把
  每个 t 平面当作 item 传入，需要调用方保留原 reference 的 grid 和顺序。
  这是实现注意点，不是算子问题。
- 若未来要支持 h/w 方向的切分，attention 段内需要 K/V exchange；那是
  sequence parallel，不是本文的 tDP。本文只对 t 维无损。

## 7. 未决/风险

1. **语义确认**：本结论基于已安装 HF（5.24.1）和 SGLang 的 Qwen3-VL 实现；
   两者一致，但正式发布 checkpoint/官方代码最好再做一次真实权重核对。
2. **270 TFLOPS 标定**：来自 DiT 长序列；step-1 实测 vision attention 的
   effective 只有 ~32–36 TF/s/card（padded ~57–63），见 §5.4；旧 vision attention
   预算偏乐观约 2×；历史 text B 的总量由 text allreduce 主导，当前 A+tDP 改用
   text A A2A、无 text allreduce。
3. **bit-exact**：分段改变 GEMM/attention 的 batch 形状，不能保证逐位一致；
   如果需要，必须固定每段执行形状并验证。
4. **A+tDP 的 text full sequence/A2A**：当前 text A 在 A2A 后仍需要所有 vision
   tokens，tDP 仍要 gather 视觉 features；如果未来把 vision feature 路由合并进
   text A2A，可进一步减少独立 gather。
5. **P=8/更高**：单 4-t reference 只能让 4 个 rank 做 vision；vision FLOPs
   小，应该接受，不要为了占满卡而退回跨 t K/V exchange。
6. **多参考 layout**：P1 的 reference 顺序/参考音频/token tags 仍按原计划；
   本文只改 vision 的 t 切分，不解决 P1 layout。
7. **实现状态**：最终决定所有 workload 使用 A+tDP；`rt` 的 Qwen3-VL text A A2A /
   vision tower / tDP scheduler / feature gather 尚未接入。step-1 attention、
   collectives、text A2A 已实测；进入实现。
8. **W2 方案已确定**：所有 workload 使用 A+tDP。A+tDP W1≈5.45 s、W2≈12.32 s；
   W1 比历史 tDP 慢约1.6 s，W2 快约4.2 s。

## 8. 文件/日志

- 配置：[/mnt/dache/models/MiniMax-H3/text_encoder/config.json](/mnt/dache/models/MiniMax-H3/text_encoder/config.json)
- HF：
  - [vision_utils.py](/mnt/dache/cheapfusers/.venv-xpu/lib/python3.12/site-packages/transformers/vision_utils.py) `get_vision_cu_seqlens` / `get_vision_attention_seqlens`
  - [modeling_qwen3_vl.py](/mnt/dache/cheapfusers/.venv-xpu/lib/python3.12/site-packages/transformers/models/qwen3_vl/modeling_qwen3_vl.py) `Qwen3VLVisionAttention` / `Qwen3VLVisionModel.forward`
- SGLang：[qwen3_vl.py](/mnt/dache/cheapfusers/sglang/python/sglang/srt/models/qwen3_vl.py) `Qwen3VLMoeVisionModel.forward` 的 `token_cu_seqlens`；[utils.py](/mnt/dache/cheapfusers/sglang/python/sglang/srt/models/utils.py) `compute_cu_seqlens_from_grid_numpy`
- 微型验证：[vision_temporal_independence.py](test/vision_temporal_independence.py)
- vision attention 微基准：[vision_attn_ref.py](test/vision_attn_ref.py)、
  [vision_attn_bench.cpp](test/vision_attn_bench.cpp)；日志
  [.tmp/vision_attn_bench_16.log](../.tmp/vision_attn_bench_16.log)、
  [.tmp/vision_attn_bench_96.log](../.tmp/vision_attn_bench_96.log)、
  [.tmp/copy_bench_vision.log](../.tmp/copy_bench_vision.log)
- collective 微基准：[vision_gather_bench.cpp](test/vision_gather_bench.cpp)、
  [allreduce_bench.cpp](test/allreduce_bench.cpp)；日志
  [.tmp/vision_gather_w1.log](../.tmp/vision_gather_w1.log)、
  [.tmp/vision_gather_w2.log](../.tmp/vision_gather_w2.log)、
  [.tmp/allreduce_w2_f32.log](../.tmp/allreduce_w2_f32.log)、
  [.tmp/allreduce_w1_f32.log](../.tmp/allreduce_w1_f32.log)
- text A2A 微基准：[text_a2a_bench.cpp](test/text_a2a_bench.cpp)；日志
  [.tmp/text_a2a_w1.log](../.tmp/text_a2a_w1.log)、
  [.tmp/text_a2a_w2.log](../.tmp/text_a2a_w2.log)、
  [.tmp/text_a2a_w1_total.log](../.tmp/text_a2a_w1_total.log)、
  [.tmp/text_a2a_w2_total.log](../.tmp/text_a2a_w2_total.log)
- 预算/容量：[RESEARCH_native_encoder_budgets.md](RESEARCH_native_encoder_budgets.md) §4.11
- 算子和并行主文档：[RESEARCH_native_input_encoders.md](RESEARCH_native_input_encoders.md) §3/§6
- TODO：[TODO_20_self_contained_inputs.md](TODO_20_self_contained_inputs.md) §P0-2
