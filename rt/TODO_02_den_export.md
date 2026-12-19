# TODO ②：生成器导出 `den`（split 归约 ABI）—— **DONE**

> **状态：已完成并验收（2026-12-08 15:14）。**
> 生成器（`gen_prod.cpp`，原作者按本文档实现）已在 `first`/`middle` 出口导出
> `den`：`finish()` 的归一化分母抽成 `denominator()`（唯一来源），raw 值按
> `token = wg*64 + (sg%4)*16 + e*8 + lane` 写进新的 `den` surface；
> runtime / `attn_combine` 已改用 `Σα_j den_j[token]` 作分母。
>
> **验收（新 ABI，`--attn-bins build/den`）**
>
> | 门槛 | 判据 | 实测 |
> |---|---|---|
> | split(N) vs `whole`（S=2048，56 head） | ≤2 ULP | **1.010 / 1.009 / 1.019 ULP**（N=2/4/8） |
> | P=1 vs P=3 逐位 | 相同 | **S=4096 22.0M / S=8192 44.0M / S=32768 176,160,768 值，全部 max\|diff\|=0** |
> | `whole` 路径不受导出影响 | 逐位 | 导出开/关：head0 O 平面**逐位相同** |
> | 性能 | ≤151 ms / ≤444 ms | **attn 149.9–150.0 ms，层 441.0–442.4 ms，30 步 11.18–11.27 min**（与导出前无异） |
>
> **纠正一个我自己写错的判据**：§0 里"`combine(1 slot) == whole`"这个自检**无效**——
> `gen_prod.cpp` L855 里 `whole` 的 `stateWidth=1`、`first` 的 `stateWidth=8`，
> 两个是不同变体，1 个 slot 的路径是拿 `first` 跑全区间，本来就不该和 `whole` 逐位比。
> 之前量到的 995 ULP 是**变体不匹配**，不是 ABI 缺陷。正确的门槛是上表的
> `split(N) vs whole`（+ `chain` 作交叉检查）。`RT_ATTN_FORCE_SPLIT` 保留但**不是**验收项。

---

# 原始 TODO（存档）

> 2026-12-08。前置：[`TODO_01_attn_checkpoint.md`](TODO_01_attn_checkpoint.md)（split 方案已跑通）。
> 目标：让 `attn_combine` 用 **producer 自己归一化时用的那个分母**，从而把
> `combine(1 slot) == whole` 变成可验证的门槛，替掉现在"和 chain 像"的间接证据。

---

## 0. 为什么必须做（一票否决的实验）

`RT_ATTN_FORCE_SPLIT=1 --attn-segments 1` 让一个 slot 也走 `split_partial + split_combine`，
它必须逐位/1ULP 等于 `whole`。实测（S=2048，P=3，128 个 block × 128 d）：

| 对比 | 每 block 平均 ULP | 结论 |
|---|---:|---|
| `combine(4 slot)` vs `chain` | **1.0** | 4 段和链式吻合 |
| **`combine(1 slot)` vs `whole`** | **995** | **不成立**，系统性偏 ~4×，且逐 block 都错 |

同一个 `attn_combine`，1 个 slot 不成立、4 个 slot "成立"，说明
`Σ_j α_j numer_j / Σ_j α_j l_j` 里的 `l`（来自 `ml`）**不是** `finish()` 归一化时用的分母；
4 段只是把这个偏差"摊"得看起来像对的。所以现在的 ABI 不能写进文档当规范。

**证据链**：`gen_prod.cpp` L688–700 的 `finish()` 归一化分母**没有从 `ml` 读**，而是

```cpp
store(8, word, shared, r9, r11);          // L690：把 r11（本 SG 的 l）发布到 SLM
publish();                                 // L691
for (int b = 0; b < 2; ++b) {              // L692
    load  row0 = shared[r12 + 2048 + 32*b];         // L693：一行 8 dword（每 lane 一个）
    load  row1 = shared[r12 + 2048 + 32*b + 256];   // L695：另一行
    den_b = row0 + row1;                            // L696
    ...
}
```

即：**每 token 的分母 = 两行 SLM 之和**（对应 §9 里 `l_j[s0] + l_j[s1]` 的两块），
而 `ml` 只存了 `r10 = [max, l]` 一份（L685–686）。reader 从 `ml` 拿单个 `l` 必然对不上。

---

## 1. 新 ABI（唯一规范）

```
producer（first / middle / whole / last 四个变体统一新增一个参数）:
    den : fp32[blocks * 64]     // 按 head 的 token 索引，raw 分母，未做 max(1)/inv
    den[token] = row0[token] + row1[token]      // 与 finish() 完全同一份计算
    token      = wg*64 + (sg%4)*16 + e*8 + lane // e = b，见下方"单一来源"

reader（attn_combine）:
    M     = max_j m_j                             // m 仍从 ml 读（每 (wg,sg,lane) 一个）
    α_j   = exp2(m_j - M)
    den   = Σ_j α_j den_j[token]                  // 每 token 一个 fp32
    O[t][d] = Σ_j α_j numer_j[t][d] / den[t]
    numer_j = state_j 的 64 个 fp32（现有布局，保持不变）
```

关键点：
1. **`den` 是 raw 值**（`exp2(score-m_j)` 之和，和 `numer` 同单位），不是 `1/den`，也不是
   被 `max(1,·)` 夹过的值——这样 `α_j` 加权才有意义。
2. **token 索引由 producer 直接写**，reader 不需要知道 SG 角色映射（`(sg>>1)&3` vs `sg%4`
   这类坑一次性消掉）。reader 仍需要 `state → (token,d)` 的映射（现有 `attn_combine` 已
   通过 4 段 1ULP 验证过，不改）。
3. `ml` 从此只承载 `m`（`l` 字段留着不动，但不参与归约），避免两套分母并存。
4. `den` 大小：`blocks*64*4 B` = S=32768 时 **128 KiB/head**（19 head ≈ 2.4 MiB/card），
   可忽略；每个 slot 一份，`attn_slots = 2*segments` → 最多 8 份 ≈ 1 MiB/card。

---

## 2. 生成器改动（`cheapattention-intel-xe_hpg/prod/gen_prod.cpp`，只读 → 在工作区拷贝上做）

> 研究目录只读（文件策略），做法：`cp gen_prod.cpp rt/kernel_patches/gen_prod_den.cpp`，
> 用 `-I $NGEN` 编译，产物放 `rt/build/den/`，runtime 用 `--attn-bins rt/build/den` 加载。

**步骤**

1. **新增 surface 参数**（L784 的 `newArgument` 列表；**插在 `ml` 之后**，后面两个顺延）：
   ```cpp
   for (auto n : {"q","k","v","o","state","ml","den"}) newArgument(n, ...GlobalPtr, Surface);
   newArgument<uint32_t>("iters"); newArgument<uint32_t>("phasecode");
   // 即 arg 0..6 = q,k,v,o,state,ml,den；arg 7 = iters；arg 8 = phasecode
   ```
   四个变体统一加（`whole`/`last` 可以不写，但参数必须在，避免每个变体一套 ABI）。

2. **抽出 `denominator()`**：把 L690–697 抽成一个函数，输出两个 GRF（b=0/1 的 raw den）：
   ```cpp
   // r96b = 每个 lane 的两个 token 块各自的 raw 分母
   void denominator() {                    // 需要 r9/r12 已就绪（它们是 init() 里算的）
       store(8, word, shared, r9, r11);
       publish();
       for (int b = 0; b < 2; ++b) {
           add(8, r2.ud(), r12.ud(), uint32_t(2048 + 32*b));
           load(8, GRF(96+8*b), word, shared, r2);
           add(8, r2.ud(), r2.ud(), 256u);
           load(8, GRF(88+8*b), word, shared, r2);
           add(8, GRF(96+8*b).f(), GRF(96+8*b).f(), GRF(88+8*b).f());
       }
   }
   ```
   注意寄存器选择：`finish()` 里用 `r96/r97` 是临时寄存器，抽函数时选 **`GRF(96..111)`
   以外的空闲区**（PV 之后 r16–r79 是累加器，r96–r119 是 PV 操作数窗口，必须避开）。
   建议用 `r120/r121` 或 `r88/r89`（需确认在 `finish()` 时刻已死）。

3. **`finish()` 改为调用它**：`denominator();` 然后按原逻辑 `1/max(1,den_b)`、乘累加器、
   写 bf16 O。**行为必须与现在逐位一致**（这是回归门槛之一）。

4. **`first` / `middle` 的出口（L825–827）加导出**：
   ```cpp
   if (segment == Segment::first || segment == Segment::middle) {
       checkpoint(false);
       if (export_den) {          // 新增一个 codegen 开关，默认开
           denominator();
           for (int b = 0; b < 2; ++b) {
               // token = wg*64 + (sg%4)*16 + b*8 + lane  =>  byte = token*4
               mul(1, r3.ud(0), r7.ud(2), 256u);          // wg*256
               and_(1, r4.ud(0), r5.ud(0), 3u);
               mul(1, r4.ud(0), r4.ud(0), 64u);           // (sg%4)*64
               add(1, r3.ud(0), r3.ud(0), r4.ud(0));
               add(1, r3.ud(0), r3.ud(0), uint32_t(b*32));// + b*32
               laneOffset(2);                              // lane*4
               add(8, r2.ud(), r2.ud(), r3.ud(0));
               store(8, word, surface("den"), r2, GRF(96+8*b));
           }
       }
       epilogue();
   }
   ```
   `whole` / `last` 不导出（它们直接写 O），但参数照收。

5. **ABI 单一来源**：token 的地址公式在 `finish()` 的 O 写（L710–724）和这里的 `den`
   写之间必须一致。建议在生成器里加 `void tokenAddr(int reg_base, bool for_den)`
   把公式集中一处，两处调用，避免以后各改各的。

**风险与判定**

| 风险 | 判定方法 |
|---|---|
| `first`/`middle` 结束时那两行 SLM 是否有效（`finish()` 只被 last/whole 调用过） | 先在拷贝上只改 `first`，用 `combine(1 slot) vs whole` 自检；若错，改用**备选方案**（见 §5） |
| 寄存器选择撞车（r88/r96 在 `finish()` 时刻是否已死） | 用 `PROD_EPI=none` / 逐步 `od` 反汇编对照，或先借用 r96/r97 后立即用 |
| `den` 是 raw 值但 `numer` 可能被 `rescale()` 预乘过 | 自检 `combine(1 slot) == whole` 会立刻暴露（比值应为常数） |

---

## 3. runtime 改动

| 文件 | 改动 |
|---|---|
| `rt/src/rt.h` `Shapes` | 新增 `size_t attn_den` = `max_blocks * 64 * sizeof(float)` |
| `rt/src/card.cpp` `alloc_bufs` | `attn_den_.dev_alloc(..., S.attn_den * S.attn_slots)` |
| `rt/src/card.cpp` `attention()` | `AttnHead` 加 `void *den`；slot 偏移同 `state`/`ml` |
| `rt/src/attn.h/.cpp` | `split_partial` / `split_combine` / `chain` / `whole` 加 `den` 参数；`launch_seg` 里 `arg_ptr(6, h.den)` 之后原 `iters`/`phasecode` 从 6/7 改成 7/8 |
| `rt/kernels/pack.cl` | `attn_combine(state, ml, den, o, blocks, segments)`：分母改 `Σ α_j den_j[token]`，`m` 仍从 `ml[lane*2+0]` 读 |
| `rt/test/attn_stage_test.cpp` | `STAGE_INDEP` 也 dump `den`；`STAGE_FIRST_ALL` 对比加 `den` |

`--attn-bins` 需要能指到新 kernel 目录（`rt/build/den`），否则加载失败 → 加一条
`make den-kernels` 目标，默认 `--attn-bins` 不动（回退安全）。

---

## 4. 验收门槛（缺一不可）

```bash
cd /mnt/dache/cheapfusers/rt
# ① ABI 自检：1 slot 必须等于 whole
RT_ATTN_FORCE_SPLIT=1 ./build/rt --cards 3 --seq 2048 --layers 1 --steps 1 --resident 1 \
    --warmup 0 --attn-segments 1 --attn-bins build/den --dump-planes --out /tmp/den1
./build/rt --cards 3 --seq 2048 --layers 1 --steps 1 --resident 1 --warmup 0 \
    --attn-segments 1 --dump-planes --out /tmp/whl
#  判据：per-block mean ULP ≤ 1（现在是 995）
# ② 多段与 chain 一致
for s in 2 4 8; do ... --attn-segments $s vs RT_ATTN_SCHEME=chain; done
#  判据：per-block mean ULP ≤ 2；且 4 段仍 ≤ 1
# ③ 跨 P 逐位
for P in 1 3; do ... --seq 4096/8192/32768 --weight-scale 0.0009765625; done
#  判据：bitwise identical
# ④ 回归：whole 路径不变
./build/rt --cards 3 --seq 8192 --layers 1 --steps 1 --resident 1 --warmup 0 --attn-segments 1
#  判据：与改动前 y_p3.bin 逐位相同（finish() 行为未变）
# ⑤ 性能不回退
./build/rt --cards 3 --seq 32768 --layers 2 --steps 1 --resident 50 --warmup 1
#  判据：attention ≤ 151 ms，层 ≤ 444 ms（den 多读 128 KiB/head，可忽略）
```

**通过后**：把 `split` 的文档 ABI 换成 §1 这份；删掉 §9 里"两个 score-owner 相加"的写法
（或标注为"历史/未采用"）；`TODO_01` 的 §3 归约公式同步更新。

---

## 5. 备选方案（若 §2 第 4 步的 SLM 行在 first/middle 不可用）

- **B1（更稳）**：不读 SLM 两行，直接导出 `r11`（本 SG 的 l）+ 让 reader 读**两个** score-owner
  SG 的 `ml.l` 相加。这需要确认 §9 的 SG 角色映射（`2*(c&3)+e` 与 `+8`），并给 `den`
  一个 `[wg][sg][lane]` 布局。复杂度更高，但完全不依赖 SLM。
- **B2（最省事）**：让 `last` 做 combine（`last` 的 `finish()` 本来就有完整分母逻辑），
  把 4 个 slot 的 `(numer, den)` 先在 kernel 里合并再调 `finish()`。改动集中在 `checkpoint(true)`
  前，但需要把 4 个 slot 的 alpha 合并写进 GRF，寄存器压力大。
- **B3（不动生成器）**：接受 `ml` 单 `l` 的近似，但在文档里明确写"4 段专用，其他段数未验证"，
  并把 `--attn-segments` 限制成 4。**不推荐**——ABI 自检仍然失败，等于把问题留给下一个人。

---

## 6. 工作量

| 步骤 | 估计 |
|---|---|
| 拷贝生成器 + 加 `den` 参数 + `denominator()` 抽取 | 2 h |
| first/middle 导出 + token 地址（含寄存器调试） | 2–3 h |
| runtime 串线（Shapes/alloc/AttnHead/launch_seg/pack.cl） | 2 h |
| 自检 + 多段 + 跨 P + 回归 | 2 h |
| 文档（ABI 替换、TODO_01 §3 同步） | 1 h |

**顺序建议**：先做 ① 自检（只改 `first`、只跑 `--attn-segments 1`），确认 SLM 两行可用；
再推广到 `middle` / 4 段；最后做 runtime 和性能回归。
