# SPEC — Qwen3-VL text GQA attention operator (v1)

> 日期：2026-12-25  
> 范围：Qwen3-VL **text** 的 GQA causal attention（64 Q heads / 8 KV heads /
> head_dim=128）；当前 **A+tDP = text A（Ulysses）+ vision tDP**，P=2–8。
> 本 spec 只定义 **attention 核心**；text A 的 QKV/O host A2A、q_norm/k_norm、mRoPE、
> out_proj、MLP、deepstack 和 phase 管理在它之外。attention 消费 A2A 之后的
> full sequence + local Q heads/KV groups；没有 text all-reduce；vision 无 TP/A2A/
> all-reduce，只有最终 feature gather。历史 text B（TP）契约保留作对照。  
> 相关：[RESEARCH_native_input_encoders.md](RESEARCH_native_input_encoders.md) §6.5
> （P=2–8 的 head/token 映射）、[TODO_20_self_contained_inputs.md](TODO_20_self_contained_inputs.md) §11、
> [GQA_ATTN.md](GQA_ATTN.md)（实现/验证状态）。  
> **本 spec 只定义 attention 核心**；QKV/O 投影、QKV/O A2A、q_norm/k_norm、mRoPE、
> out_proj、residual/MLP、deepstack、vision 段内 full attention 均在它之外；
> 没有 text all-reduce。

## 0. 结论

- Text attention 是 **causal GQA**：64 Q heads，8 KV groups，group = `q_head / 8`，
  head_dim = 128，scale = `1/sqrt(128)`，无 bias、无 dropout。
- **当前 text A（Ulysses）**：A2A 之后每张卡拥有 full sequence + 一个连续 Q head
  区间；KV group 的 A2A 路由/复制需按 Ulysses 布局确认。历史 text B 的
  Q-head 平衡/KV 投影权重复制规则见
  [RESEARCH_native_input_encoders.md](RESEARCH_native_input_encoders.md) §6.5，仅作对照。
- 关键输入是 **A2A 之后**的 head-major BF16 planes（full sequence；QKV/O A2A 在 kernel 外）：
  - Q/O：`[Qc][S][128]`，Q/O 按本卡 Q heads；
  - K/V：`[Gc][S][128]`，Gc 是本卡需要的 KV groups（可跨卡重复）。
- 按 KV group 组织 kernel：一个 group 的 K/V tile 只 load 一次，供该 group
  最多 8 个 Q heads 共用；不 materialize `S×S`，用 online softmax。
- 文本是单序列、causal；padding 在尾部；`valid_len` 之外的 key 必须 mask，
  padded query 输出 0。v1 不支持 text batch 或 `cu_seqlens`（vision 的
  段内 attention 另行定义）。

## 1. 参考数学

对每个 Q head `q`，令 `g = q / 8`（0..7），`K_g`/`V_g` 是 group g 的 K/V：

```
score(i, j) = dot(Q[q, i], K_g[j]) * scale,      scale = 1 / sqrt(128)
mask(i, j) = 0        if i < valid_len and j <= i and j < valid_len
             -inf     otherwise
P(i, :)     = softmax(score(i, :) + mask(i, :))
O[q, i]     = sum_j P(i, j) * V_g[j]
```

- `i, j` 是 packed sequence 的全局位置；注意力是**单序列 causal**，不是
  reference 间独立 attention。
- 无 attention bias、无 dropout、无 sliding window、无 softcap。
- Q/K/V 已经过 Qwen3-VL 的 q/k RMSNorm（head_dim=128，eps=1e-6）和
  mRoPE（interleaved sections [24,20,20]，3-axis position_ids）；这些不在
  本算子内。
- `Qc =` 本卡 Q heads；`Gc =` 本卡 KV groups。
- 参考实现里 `q_norm`/`k_norm` 在 FP32 计算 variance，输出 BF16；attention
  的 softmax 在 FP32，概率再 cast 到 query dtype（BF16）。（见 §5 的精度说明。）

## 2. 输入/输出 contract

### 2.1 Attention 输入（text A A2A 后）

| Tensor | 布局 | dtype | 说明 |
|---|---|---|---|
| Q | `[Qc][S_pad][128]`, head-major | BF16 | 本卡 Q heads，full S |
| K | `[Gc][S_pad][128]`, head-major | BF16 | 本卡需要的 KV groups，full S |
| V | `[Gc][S_pad][128]`, head-major | BF16 | 同上 |
| valid_len | 标量 | int | 有效 token 数，`<= S_pad`；有效 token 在序列前缀 |
| S_pad | 标量 | int | full sequence 的长度；当前 GQA wrapper 要求 `ceil(S_real/(P*64))*(P*64)`（沿用 A 的 padding；text 不再 token split） |
| scale | 标量 | float | `1/sqrt(128)` |

输出：

| Tensor | 布局 | dtype | 说明 |
|---|---|---|---|
| O | `[Qc][S_pad][128]`, head-major | BF16 | padded query 行写 0；只保证 valid 行有效 |

- 不接受的输入：`S_pad % (P*64) != 0`、`valid_len > S_pad`、`Qc/Gc <= 0`、
  `n_q` 超 8、Q/O/K/V 不连续或 dtype 不对、group map 不一致。
- Attention 不返回 attention weights；如果需要数值调试，可另加 debug dump，
  不进入 runtime API。
- 没有 batch 维度；v1 每次一个 packed text sequence。没有 KV cache / decode 阶段。

### 2.2 Text A（Ulysses）contract（不是本算子内部；历史 text B 见下）

当前 A+tDP 的 text A 在 attention 之前/之后各做一次 host-staged QKV/O A2A：

1. text token 序列先按 P 切分；每卡持有本卡 token 区间；text 权重/embedding
   replicated；QKV 投影用完整权重（无 bias）；
2. 对 Q/K heads 做 q_norm/k_norm（128，eps=1e-6）和 mRoPE；
3. QKV host A2A：把 sequence-split 的 Q/K/V 重排为 full sequence + local
   Q heads/KV groups（A2A 的路由/复制按 Ulysses 布局）；
4. 本算子按 local KV group 计算 attention（full S），得到本卡 Q heads 的 O；
5. O 走 host A2A 回到 sequence split，再做 o_proj、残差/MLP；**没有 text
   all-reduce**；
6. vision tower 是 tDP：每卡完整 tower、按 temporal patch 平面切，无 vision TP/
   all-reduce/A2A/K-V exchange；最终 gather pooler + 3 deepstack 给 text A。

- 每层 text QKV/O 各一次 A2A；K/V 不走“本卡权重直接算”，而是由 A2A 路由到
  local groups。A2A 的 head/KV group 映射需与 `GqaCardMap` 对齐。
- Attention kernel 只看到 §2.1 的 BF16 heads/groups；它不知道全局 head ID。
  映射由 host 的 `GqaCardMap` 负责。
- 当前 GQA wrapper 的 `S_pad % (P*64)` 校验是历史 A/Ulysses 遗留；text A 的
  token/head A2A 布局需要重新确认 padding 规则，后续可放宽到 64 的倍数。

**历史参考：text B（TP，不再当前）**：full sequence；Q/O/MLP 分片、K/V local
groups、embedding replicated；每层 o_proj/down_proj 后 2 次 text all-reduce，
无 text A2A；vision tDP gather 给 full-sequence text B。此契约仅作对照。

## 3. Head/group map（P=2–8）

全局：64 Q heads；8 KV groups（每组 8 个 Q heads）。每卡：

- `q_start`、`Qc`：连续的全局 Q head 区间；
- `Gc`：覆盖该 Q 区间所需的 KV groups；
- 每个 local group 有一个 `n_q`（1..8）和 local Q head 列表；
- 每卡内部的 local groups 不重复；跨卡可以有重复 group；
- 当前 v1 的分配规则：Q heads 平衡取 ceil；KV groups 用覆盖区间，因此
  P=3/5/6/7 会复制边界 groups；这是历史 text B 的 K/V 投影权重复制规则，
  **text A 的 A2A 路由/KV group 复制仍需确认**。完整表见
  [RESEARCH_native_input_encoders.md](RESEARCH_native_input_encoders.md) §6.5。

例子：

| P | 卡 | Qc | Gc | 各 local group 的 n_q |
|---:|---:|---:|---:|---|
| 3 | 0 | 22 | 3 | 8, 8, 6 |
| 3 | 1 | 21 | 4 | 2, 8, 8, 3 |
| 3 | 2 | 21 | 3 | 5, 8, 8 |
| 4 | 0 | 16 | 2 | 8, 8 |
| 8 | 任意 | 8 | 1 | 8 |

- 每个 Q head 在所有卡中恰好出现一次；每个 Q head 的 `q/8` 必须在它所在
  卡的 KV group 列表里。
- P=2/4 可在当前 4 卡验证；P=5/6/7/8 需代码路径，当前无硬件验证。
- `n_q` 可以为 partial（2/3/5/6 等）；不要假设总是 8。

## 4. Kernel 组织与接口

### 4.1 Kernel 单位

一个 kernel dispatch 对应 **一个 local KV group**：

- 输入 K/V：该 group 的 full-S head planes；
- 输入 Q：该 group 的 `n_q` 个 local Q heads；
- 输出 O：同样的 `n_q` 个 local Q heads；
- 一个 K/V tile 被 `n_q` 个 Q heads 共用，不重复 load；
- host 按 `Gc` 循环 dispatch；v1 不做 batch/多 group 合并。

建议接口（名称/ABI 可随实现调整，语义以此为准）：

```cpp
struct GqaCardMap {
    int P, card;
    int q_start, Qc;
    int Gc;
    int kv_global[8];        // local group -> global group 0..7
    int q_kv_local[64];      // local Q head -> local group
    int group_nq[8];         // local group -> number of Q heads
    int group_q_local[8][8]; // local group -> local Q indices
};

struct GqaGroupDesc {
    int n_q;                 // 1..8
    int S_pad, valid_len;
    float scale;             // 1/sqrt(128)
    const int* q_local;      // n_q local Q indices
    const void* q;           // [Qc][S_pad][128] BF16 base
    const void* k;           // [S_pad][128] BF16
    const void* v;           // [S_pad][128] BF16
    void* o;                 // [Qc][S_pad][128] BF16 base
};

void gqa_group_attention(const GqaGroupDesc& d);
```

- `q`/`o` 是 head-major 基址，`q_local` 选择本卡的 Q planes；K/V 是该 group
  的单 head plane。
- `gqa_group_attention` 不执行 QKV 投影、qk-norm、mRoPE、QKV/O A2A、
  out_proj、residual、MLP；这些由调用方按 §2.2 完成。
- v1 要求 `causal = true`；kernel 可以在内部固定，不暴露 bool。
- 输出 O 在 padded query 行写 0；valid 行按 §1。

### 4.2 与现有 H3 `Attn` 的关系

- 现有 `Attn`（`src/attn.h`）是 **per-head**、full attention、head_dim=128 的
  H3 DiT 内核；它**不支持 causal 或 GQA**。不能直接把它当作 Qwen3-VL GQA
  attention；只能参考它的 online-softmax/f32 state/RNE 思路。
- 新 kernel 以 KV group 为单位，K/V 在 n_q 个 Q head 间复用；这是与“按 Q head
  重复 load K/V”的主要区别。
- 现有 H3 的 f32 O/m/l state 和 tiled key 方案可以借鉴；v1 不要求复用同一个
  binary。

## 5. 数值/精度

建议的 v1 精度策略（BF16 输入/输出，FP32 累加/softmax）：

1. Q/K/V：BF16；Q/K 在进入本算子前已经是 q_norm/mRoPE 后的 BF16。
2. QK dot：BF16×BF16，**FP32 累加**；score 可以保留 FP32。
3. `scale`、mask、softmax 全部 FP32；`m/l` FP32。
4. softmax 概率 **cast 到 BF16** 后参与 AV（对齐参考实现
   `softmax(..., dtype=float32).to(query.dtype)`）。
5. AV：BF16×BF16，**FP32 累加**；O 最后 **BF16 RNE** 写出。
6. 无 dropout、无 bias、无 TF32。
7. 不做 attention-weight 的 BF16 写回（除可选 debug dump）。

Open question/兼容模式：

- Reference 的 HF eager 实现中，`QK` matmul 输出是 BF16（BF16 Tensor * BF16
  Tensor），softmax 前 score 实际被降到了 BF16；本 spec 默认把 score 保留
  FP32。两者会有小幅数值差异。若要求严格对齐 HF eager，可在 kernel 加
  `strict_hf` 模式，在 softmax 前把 score round 到 BF16；默认 v1 先用 FP32
  score，按 1-layer/全模型 tolerance 决定是否启用。
- `QK` 和 `AV` 是否用完全相同的 tile/reduction 顺序会影响末位；v1 要求
  同一实现内确定顺序，不要求与 PyTorch bitwise。
- 输出 rounding 用 RNE，和当前 runtime 的 attention O 规则保持一致。

## 6. Mask / padding / causal

- 有效 token 是 packed sequence 的前 `valid_len` 行；padding 在尾部。
- 允许 key：`j < valid_len` 且 `j <= i`；其余 `-inf`。
- valid query（`i < valid_len`）输出正常；query `i >= valid_len` 直接写 O=0，
  不消耗 softmax（避免全 mask 的 NaN）。
- 不提供外部 attention mask tensor；mask 由 `valid_len` + causal 推导。
- text 序列没有 `cu_seqlens`/多 sequence 边界；vision tower 的 attention 按每个
  temporal patch 平面使用 `cu_seqlens`（段长 `h*w`），属于另一个算子。
- 当前 text A 有 sequence split + QKV/O A2A；A2A 后 attention 看到 full sequence。
  当前 GQA wrapper 仍要求 `S_pad % (P*64)==0`（历史 A/Ulysses 遗留），v1 先沿用
  padding，但 text A 的 token/A2A padding 需最终确认；T2VA 26 tokens 在 P=8 时
  pad 到 512，mask 后仍只保留 26 行有效输出。vision tDP 每卡只做分到的 t 平面，
  最终 gather 成完整 features。
- padded Q/K/V 的数值不影响 valid 输出；建议写 0/只依赖 mask。padded query
  的 O 必须为 0，避免后续 out_proj/residual 读到 NaN/上一条请求的垃圾。

## 7. Tiling / 性能

- 不 materialize `[S][S]`；key 方向分块，online softmax，Q 方向按 64-row
  块，key tile 建议 32（可调；当前 H3 内核的 64/32 结构可借鉴）。
- causal 时跳过所有 `key_start > query_end` 的 tile；padding key tile 可跳过。
- 每个 KV group 的 K/V tile 被 n_q 个 Q heads 共用；n_q 通常 8，partial group
  为 2/3/5/6。
- O accumulator、`m`、`l` 用 FP32；没有跨 block 的 atomics；reduction 顺序
  在同一实现内固定。
- 预期 S 范围：text 26（T2VA）、4,113（当前 Ref2VA prompt）、最多约 24k
  （多参考最大 prompt）；vision 的 15×4,032（15 个 temporal patch 段）不在本算子内。
- 当前目标不是做 sparse attention；v1 是 full causal attention。
- P=2–8；P=8 需要 8 张卡，当前机器只有 4 张，只验证 P=2/4。

## 8. 验证用例

**映射/结构：**

- P=2/3/4/5/6/7/8 的 Qc、Gc、n_q、group_q_local 与 §3 表一致；
  64 个 Q head 恰好覆盖一次；每个 Q head 的 group 在本卡 KV group 列表内；
  跨卡 group 复制集合正确；卡内 local group 不重复。
- 对 P=3 的 partial groups（2/3/5/6 Q heads）单独跑 kernel，对照手动
  repeat-KV；P=8 的 n_q=8 单 group。
- 发现 Qc/Gc 或 `q_local` 越界、kv_global 映射错误、n_q>8 时 fail-fast。

**数值：**

- 用 FP32 reference（QK/softmax/AV 高精度）和 HF BF16 reference 两条路径
  对比；operator-level 和 1-layer/full-model 两层都测；tolerance 在实现后
  定稿，不要求 bitwise。
- 同一 group 内不同 Q head 使用同一 K/V；确认 K/V 只读一份、结果一致。
- 同一 global KV group 在不同卡的副本产生相同 K/V 行为。
- score 的 FP32 默认路径与可选 `strict_hf` 路径分别记录。

**causal/padding：**

- 改变 query i 之后的 token 不改变 i 及之前的 O（严格 causal）。
- S_real 不是 `P*64` 倍数时，valid 行结果与未 padding 的 S_real reference
  一致；padded 行 O=0，且无 NaN。
- `valid_len=0` 报错；`valid_len=S_pad` 与无 mask 的 causal 路径一致。

**规模/并行：**

- T2VA 26 tokens（P=2/4/8 padding）、Ref2VA 4113、max 24k；
- P=2/4 当前 4 卡实测；P=5/6/7/8 只做函数级/模拟验证，标注未硬件验证；
- 和单卡/1 head reference 对比；各卡 O 的 local Q heads 与 out_proj 的全局
  head 顺序对应关系正确；text A 的 QKV/O A2A 后各卡状态一致。

## 9. 不在此 spec 内 / 后续

- Q/K/V/O 投影、QKV/O host A2A、q_norm/k_norm、mRoPE、out_proj、residual、MLP、
  deepstack；**没有 text all-reduce**；
- vision tDP 的完整 tower/最终 feature gather，以及段内 full attention（属于 vision 算子/外层）；vision B 仅历史对照；
- vision tower 的段内 full attention（16 heads、head_dim 72、`cu_seqlens`、
  per-temporal-patch 平面独立 attention）；
- 把 qk-norm/mRoPE 融合进 attention kernel（v1 分开；后续可研究）；
- P>8、batch、`cu_seqlens` text、sparse attention、KV cache；
- 将 attention 输出权重暴露给上层（v1 只输出 O）。

## 10. 参考

- 当前 P=2–8 映射/头分配：[RESEARCH_native_input_encoders.md](RESEARCH_native_input_encoders.md) §6.5。
- GQA operator 实现/验证：[GQA_ATTN.md](GQA_ATTN.md)（unit + release verify；尚未接入 model）。
- Native P0 清单：[TODO_20_self_contained_inputs.md](TODO_20_self_contained_inputs.md) §11。
- 当前 H3 attention 实现（per-head/full，不是本算子）：
  [`src/attn.h`](src/attn.h)、[`src/attn.cpp`](src/attn.cpp)。
- Qwen3-VL text attention 参考：
  `../.venv-cuda/lib/python3.12/site-packages/transformers/models/qwen3_vl/modeling_qwen3_vl.py`
  （`Qwen3VLTextAttention`、`repeat_kv`、`eager_attention_forward`）。
- Qwen3-VL text config：`/mnt/dache/models/MiniMax-H3/text_encoder/config.json`
  （64 Q / 8 KV、head_dim 128、rms_norm_eps 1e-6、mrope [24,20,20]）。
- 当前 H3 DiT attention 的精度/布局说明：
  [README.md](README.md) 的 A2A/Attention 段；当前 A+tDP 见
  [RESEARCH_native_input_encoders.md](RESEARCH_native_input_encoders.md) §6.2。
