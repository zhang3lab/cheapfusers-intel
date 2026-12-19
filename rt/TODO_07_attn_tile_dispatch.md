# TODO 07：attention 段长不再要求 2 的幂（tile mask → 显式 wrap）

> 2026-12-10。前置：`PERF_adaln_and_fetch.md` 的 “The attention roofline” 一节。
> 目标：让 `prod_*` 系列 kernel 的**每段 tile 数**可以是任意值（不必是 2 的幂），
> 从而把 dispatch 从 padded 的 `S = 65,536` 缩到真实行的 `ceil(61,039/32)·32 = 61,056`。
>
> **状态（2026-12-11 晚）：kernel 侧已交付（P0-a + P1），runtime 已适配并全部验收。**
> 新 zebin（`prod/out_den`，2026-12-11 16:54）里 `phasecode` 已**退休**（保留参数位、kernel 不读），
> tile 计数器用显式 `tile mod n`（来自 `iters` 低 16 位）；kernel 侧自测：
> `whole` vs 4×512 @ S=65,536 **逐位相同**（旧 kernel 99.86 % 的值是错的）、
> `n = 477` 的 `whole` vs split **逐位相同**、wrap 的开销 8.46–8.48 ms/head（旧 8.52–8.54，在噪声内）。
> runtime 侧：`build/den` 换成新 bin（旧的在 `build/den_2026-12-08_backup/`），
> `attn.cpp` 只保留 `covering_mask` 作为**旧 zebin 的兼容**（新 kernel 忽略该字段），
> 并且**修掉了一个因此暴露的旧 bug**：`attn_slots = 1` 时 `(hl&1)*segs` 会索引到第 2 个
> slot（越界），见 §9。实测新 zebin 与旧 zebin 在 50-block 全栈上 **逐位相同**
> （step 0 的 `v`/`a_v`/`x_out` 0 个差异），attention 520.8 ms/layer（旧 514.9，±1 % 噪声内）。
>
> runtime 侧两件事都已生效并成为默认：
> ① 序列 padding 从 2 的幂改成 128 对齐（`S = 61,056`，`RT_S_POW2=1` 回退）；
> ② attention 因此天然按真实行派发（1908 tiles / 954 panels / `pad_keys` 17），
> 原来的 `RT_ATTN_EXACT` 特例已删除。P=1 vs P=3 逐位、与旧 S = 65,536 产物逐位、
> 对 reference 数字不变，都已验收。kernel 侧只剩 §2 那个真 bug（只影响
> `--attn-segments 1` 的 A/B 路径；runtime 已改成“宁可不跑也不静默算错”）。
> 下面保留原始的研究结论。
>
> **2026-12-14（TODO_10 之后）**：上面这些“逐位相同”都是在 `attn_combine` **截断** O 写时测的；
> 现在 combine 固定 RNE、`rne` 参数已删除。旧结论仍是同一截断口径下的历史对照，但当前基线
> 已是 `fixtures/h3/case-I2VA/rt_ladder49_p3_rne`；见
> [`TODO_10_attn_rne_denoiser.md`](TODO_10_attn_rne_denoiser.md) §7。
>
> **先给结论，省得白干**：这 13 % 的收益 **runtime 侧已经单方面拿到了**——
> kernel 不改也能跑，只要 host 传一个“覆盖用”的 mask（`2^n-1 ≥ seg_tiles`，
> 例如 477 tiles 配 mask 511）。实测 `RT_ATTN_EXACT=1`：attention
> **590.8 → 516.3 ms/layer（−12.6 %）**，50-block 稳态 step **53.7 → 49.7 s（−7.4 %）**，
> 且对 reference 的数字还略好（step 0：`v` 3.120e-2 → 2.973e-2，`x_out`
> 8.893e-5 → 8.469e-5）。
>
> 所以本文档请 kernel 侧做的，是**两件剩下的、mask 盖不住的事**：
> ① 现有 10-bit mask 截断导致 `whole`/`chain`（`segs = 1`）在 S ≥ 65,536 时**静默算错**；
> ② 把这个隐式的“覆盖 mask”契约换成显式 `n`（`iters` 低 16 位已经是它了），
> 顺手去掉 1024-tile 上限。

---

## 0. 为什么需要（实测的收益与现状）

| 项 | padded dispatch | 真实行 dispatch |
|---|---|---|
| K/V tiles（32 行/tile） | 2048 | **1908** |
| Q panels（64 行/panel，= `blocks`） | 1024 | **954** |
| 每段 tiles（4 段） | 512 | **477**（4 × 477 = 1908，整除） |
| `pad_keys`（`attn_combine` 要减掉的 pad 行） | 4497 | **17** |
| attention FLOPs（∝ tiles²） | 1.0 | **0.868** |
| attention 实测 | 590.8 ms/layer | **516.3 ms/layer** |
| 50-block 稳态 step | 53.7 s | **49.7 s** |
| 每步收益（50 层） | — | **−4.0 s（−7.4 %）** |

做法本身没有新数学：丢掉的 140 个 tile 全是 `K = V = 0` 的整块 pad（`real_zero_pad`
已经把 `qkv_` 里 row ≥ `S_real` 的行清零），它们对 raw denominator 的贡献是
`32 · 2^-m_j`，本来就被 `attn_combine` 的 `pad_keys` 那一项精确减掉——只是现在
`pad_keys` 从 4497 变成 17。`o` 平面最后一 panel 里多出的 17 个 query 行照常计算、
照常丢弃。

## 1. 现在到底卡在哪（代码锚点）

kernel 侧只有一处用到 mask：**wrap tile 计数器**。

* `gen_prod.cpp:89-96`（`init()`）：
  ```
  mov(1,r7.ud(6),getArgument("phasecode"));
  shr(1,r7.ud(7),r7.ud(6),16);          // V 侧 mask
  and_(1,r7.ud(6),r7.ud(6),1023u);      // K 侧 mask，被截到 10 bit
  ...
  shr(1,r7.ud(4),r7.ud(0),16);          // iters 高 16 位 = first absolute tile
  and_(1,r7.ud(0),r7.ud(0),0xffffu);    // iters 低 16 位 = 本段 tile 数 n  ← 已经是任意值
  ```
* `gen_prod.cpp:261-267`（`prepareKBase`）：`and_(r7.ud(5), tile, r7.ud(6))` → `tile & mask`
* `gen_prod.cpp:569-576`（`prepareVOffset`）和 `gen_prod.cpp:781-790`（`epoch(previous)`）：
  `(tile-1) & mask`

**关键观察：在 split（`first`）路径里这两处 `&` 其实从不生效。**`qk()` 只在
`prepareKBase(r7.ud(3))` 里调用（`gen_prod.cpp:287`），而主循环是
`ud(3) += 1; if (ud(3) < n) goto loop;`（`gen_prod.cpp:875-876`），所以
`ud(3) ∈ [1, n-1]`；V 侧的 `ud(3)-1 ∈ [0, n-2]`。只要 `mask ≥ n-1`（覆盖用），
`tile & mask == tile`，地址就对。这就是 runtime 侧不改 kernel 也能跑通的原因，
也是 477/511 那组实测能对上的原因。

## 2. kernel 侧必须改的（真 bug，不是优化）

**`whole` / `chain`（`segs = 1`）在 S > 32,768 时静默算错。**
`Attn::whole()` 传 `phasecode = tiles-1`；S = 65,536 时 `tiles-1 = 2047`，
而 kernel 在 `gen_prod.cpp:91` 把它 AND 成 1023，于是
`prepareKBase` 对 tile ≥ 1024 的 K/V 访问**别名回 0..1023**：swizzle 全对、
结果全错，不报错、不崩。runtime 的 `--attn-segments 1`（以及 `RT_ATTN_SCHEME`
相关的 A/B）正好走这条路径；`rt.h` 里 “1 = one 1024-tile dispatch (`whole`)” 的注释
只在 S = 32,768 成立（1024 tiles，mask 1023 刚好压线）。

请 kernel 侧二选一：

* **P0-a（推荐）**：`phasecode` 的两个 10-bit 字段改成 16 bit 的 **`n`（每段 tile 数）**，
  wrap 改成比较：
  ```
  // K: tile 永远 < n，只是保险
  @t = tile; cmp.gt (t >= n) ? t -= n : t;
  // V: (tile-1) mod n，用 tile+n-1 避免 0-1 下溢
  @t = tile + n - 1; cmp.ge (t >= n) ? t -= n : t;
  ```
  `n` 直接取 `r7.ud(0)`（`iters` 低 16 位）——**不需要新参数**，`phasecode` 可以退休
  （保留参数位、kernel 不读，runtime 不必改 ABI）。
* **P0-b（最小改动）**：只把 `and_(…,1023u)` 放宽到 `0xffff`，并把 host 侧的
  `whole`/`chain` 也改用“覆盖 mask”。**不推荐**：`whole` 的 mask 会是 2047
  （不是 2 的幂减一），`&` 直接算错；要盖 2048 tiles 得 mask 4095 → 又超 16 bit。
  所以 `whole`/`chain` 想要在大 S 上正确，P0-a 基本是唯一干净解。

**验收（新门槛，之前没有）**：S = 65,536、56 head、`segs = 1` 的 `whole`，与
`segs = 4` 的 split + combine **≤ 2 ULP**（`TODO_02` 里 split(N) vs `whole` 的门槛反过来用）。
今天这条路径是静默错的，所以这是一个“从错到对”的验收，不是回归。

## 3. kernel 侧建议改的（硬化，不做也能跑）

“覆盖 mask”是个**隐式且静默**的契约：一旦哪天 tile 计数器跑到 `n`（比如 drain 阶段
改了代码），`tile & mask` 会指向**本段之外**的 tile（读邻居段的真实数据），
结果错但不报错；而正确语义应该 wrap 回段内。P0-a 的 `cmp` 写法把这件事变成显式且总是正确，
代价是每 tile 一条额外 ALU（不是每元素），实测影响应在噪声内。

顺带（同一批修改里最省事）：`n = 0` 和 `n = 1` 的边界已经在
`gen_prod.cpp:845-848` 处理过，P0-a 只需保证 `n = 0` 时不会进 wrap 分支。

## 4. runtime 侧（已在同一工作区验证，kernel 改完后可简化）

* `src/attn.cpp` / `src/attn.h`：`split_partial(..., int tile_mask = 0)` 新增可选参数，
  默认沿用 `seg_tiles-1`；`RT_ATTN_EXACT` 时传覆盖 mask。
* `src/card.cpp` `attention()`：新增 `covering_mask(ntiles/segs)`，并显式检查
  `seg_tiles * segs == ntiles`（否则 die——现在会静默丢 tile）。
* `src/real_card.cpp` `real_layer()`：`RT_ATTN_EXACT=1` 时按真实行派发
  `attention(tiles*32 - S_real, panels, tiles)`。
* **kernel 侧 P0-a 落地后**，runtime 可以把“覆盖 mask”整个删掉（`tile_mask` 传 0 即可，
  kernel 只读 `iters` 里的 `n`），并且 `whole`/`chain` 自动得到大 S 上的正确性。

## 5. 验收门槛（缺一不可）

1. **数值**：`RT_ATTN_EXACT=1` 与 padded dispatch 的 `o` 平面在真实行上 ≤ 1 ULP
   （差异只应来自 `pad_keys` 由 4497 → 17 的那一次 fp32 减法）；step-0 对 reference
   的 `v`/`x_out` 不得变差（实测反而更好：3.120e-2 → 2.973e-2、8.893e-5 → 8.469e-5）。
2. **P=1 vs P=3 逐位**：**已通过（2026-12-11）**，default（exact）派发下
   `--cards 1` 与 `--cards 3`（10 blocks）的 `v_0` / `a_v_0` / `x_out_0` / `a_x_out_0`
   **全部 0 个差异**；此后随 §7 的 S 变化，`RT_ATTN_EXACT` 被删除——现在派发就是
   `S/32` 和 `S/64`（`RT_S_POW2=1` 才回到 padded）。
3. **`whole`/`chain` 大 S**：S = 65,536、`segs = 1` 与 split 一致到 ≤ 2 ULP（见 §2）。
4. **不回归**：attention 516.3 ms/layer（±1 %），50-block 稳态 step 49.7 s（±1 %）。
5. **锚点/Euler**：`real_compare.py` 的 anchors 逐位、Euler `relL2 = 0`。

## 6. 风险与回退

* 风险很低：丢掉的 tile 是整块 `K = V = 0` 的 pad，语义已被 `pad_keys` 覆盖；
  `o_planes_`/`attn_*` 的偏移都按 `S/64`、`S/32` 计算，只改 dispatch 数量不改布局。
* 回退：`RT_ATTN_EXACT` 是环境变量，不设就完全回到今天的行为；
  kernel 侧的 `n`-wrap 对 `n = 2^k` 与旧 `&` 等价（`tile < n` 时两者都不变），
  所以 kernel 改完可以先不切 runtime 默认值。

## 7. 把 S 缩到 61,056 —— 已评估、已转正（2026-12-11）

原以为是"另一个数量级"的活，实测只要改**两处**，因为所有下游尺寸本来就是 `S/64`、`S/32`
的线性函数：

* `real.cpp` `RealCase::load()`：`S` 从"下一个 2 的幂 × 32"改成 `round_up(S_real, 128)`
  → **61,056**（= 128 × 477 = 64 × 954 = 32 × 1908）。**已是默认**，`RT_S_POW2=1` 回到旧的
  65,536 供 A/B。
* `rt.cpp` `make_shapes()`：把"`S/128` 必须是 2 的幂"换成真正的约束
  "`(S/32) % attn_segments == 0`"（4 段 → 477 tiles/段 ✓）。
* `attn.cpp`：三处派发（`whole`/`chain`/`split_partial`）统一用 `covering_mask(period)`
  算 mask，并且 period > 1024 直接 `die`（kernel 的 10-bit 字段）——不再有任何调用者能踩
  "`period-1` 不是 2 的幂减一"这个坑。
* `real_card.cpp`：`RT_ATTN_EXACT` 那个特例删掉了，现在就是 `attention(S - S_real)`。

**实测（P=3，10 blocks，同一 boot 内 A/B，`RT_S_EXACT=1` vs 默认）**：

| 项 | S = 65,536 | S = 61,056 | Δ |
|---|---:|---:|---:|
| `v_0` / `a_v_0` / `x_out_0` / `a_x_out_0` | — | — | **逐位相同** |
| qkv GEMM | 67.2 ms/layer | 62.6 | −4.6 |
| FFN | 151.3 | 142.5 | −8.8 |
| A2A h2d（收 QKV） | 66.6 | 62.3 | −4.3 |
| A2A d2h（发 QKV） | 58.5 | 54.3 | −4.2 |
| out_proj | 22.3 | 20.6 | −1.7 |
| pack | 6.8 | 6.4 | −0.4 |
| O h2d | 23.2 | 21.6 | −1.6 |
| attention | 516.1 | 514.9 | −1.2 |
| **合计** | 919.7 | **890.5** | **−29.2 ms/layer（−3.2 % of the layer, −6.5 % of the row-phases）** |
| 设备 fixed | 6.39 GiB | **6.01 GiB** | −0.38 GiB/卡 |
| cinfba cache（自动变大） | 1.40 GiB | **1.77 GiB** | +0.37 GiB/卡 |
| fetch 字节 | 548.1 MB/layer | 540.0 | −1.5 % |
| 3 卡 pinned A2A staging | — | — | −7 % |

所以：**每层 −26 ~ −29 ms（50-block 稳态的 per-phase counters：qkv −4.5、FFN −10.3、
out −1.5、pack −0.3、d2h/h2d 各 −4 左右、attn −1.2，合计 −29.2 ms/layer），
即 50-block 每步 −1.45 s（−2.9 %）**，外加每卡多 0.37 GiB 权重 cache；
`attention` 的 1908/954 派发变成"天然"的，`RT_ATTN_EXACT` 这个特例可以删掉。

> **wall-clock 的结论要说清楚**：每层的 counters 稳定复现（3-step run 的 step 2：
> layer **919.7 → 890.5 ms**，qkv 65.1 → 60.4、ffn 139.4 → 128.9、out 21.8 → 20.4、
> pack 6.8 → 6.4、attn 516.1 → 514.9），但**整步墙钟分辨不出来**：
> 3-step A/B 的 step 1/2 是 49.8/49.7 s（S=65,536）对 49.6/51.7 s（S=61,056），
> 而两轮之间"层外"那部分（begin_step + pack_inputs + heads + schedule + 4 个 .npy）
> 在 counters 里是 3.7 s vs 6.4 s —— 和 S 完全无关，纯属这台共享机器的抖动。
> 所以诚实的结论是：**每层少 29 ms 是可信的（每一项都和"行数 −7 %"对得上），
> 折算 −1.45 s/step ≈ −2.9 %，但正好落在墙钟噪声带里**，要拿它当性能卖点需要一台安静的机器
> 或多次重复；真正稳的收益是下面那三条。

**真正稳、不依赖墙钟的收益有三条**：

1. **输出逐位不变**：`v_0` / `a_v_0` / `x_out_0` / `a_x_out_0` 与 **S=65,536 + exact 派发**
   （也就是转正之前的默认）**完全逐位相同**（10-block A/B 实测），所以不需要重跑基线。
   注意与**原始 padded 派发**（`RT_S_POW2=1`，2048 tiles / 1024 panels / `pad_keys` 4497）
   不是逐位相同：那一条差在 `v` relL2 2.3e-3、`a_v` 9.9e-4 量级（`pad_keys` 4497 vs 17 的
   那一次 fp32 减法 + 段边界不同），这也正是当初 exact 派发对 reference 反而略好的原因；
2. **显存与 pinned 内存**：每卡 fixed 6.39 → **6.01 GiB**，自动转成 **+0.37 GiB cinfba cache**
   （fetch 548.1 → 540.0 MB/layer），A2A 的 pinned staging 也少 7 %（3 卡合计 ~0.3 GiB）；
3. **代码收敛**：`attention` 的 1908/954 派发变成 `S/32`、`S/64` 的天然结果，
   `RT_ATTN_EXACT` 这个特例、以及"4,497 行 padding"这个概念已经从 runtime 里删掉了。

**转正后的验收（2026-12-11）**：默认（S = 61,056）下 `--cards 1` 与 `--cards 3` 的
`v_0`/`a_v_0`/`x_out_0`/`a_x_out_0` **全部逐位相同**；与改动前 S = 65,536 的产物也**逐位相同**；
50-block 三步 run 对 reference 的数字不变（step 0 `v` 2.973e-2、`a_v` 1.177e-2、
`x_out` 8.469e-5、anchors 逐位、Euler 精确）；P=1 的 fixed device buffers 16.4 → **15.37 GiB**。

代价与限制（都不影响默认配置）：

* `(S/32) % attn_segments == 0` 成为硬约束：S = 61,056 时 **`--attn-segments 8` 会 die**
  （1908/8 不是整数；要 8 段得取 1912 tiles = 61,184 行）。默认 4 段，无影响。
* 依旧依赖 §1 的"覆盖 mask"（`attention()` 已自动算 511），kernel 侧 P0 修好后这个问题消失。
* `S % 128 == 0`、`S % 64 == 0` 仍然成立（61,056 = 128×477 = 64×954 ✓）。
* 其余全部是 `S/64`/`S/32` 的线性尺寸（planes、`attn_state/den`、`o_recv`、`x_/qkv_/o_tok_`、
  `a2a` 布局、packer 的 panel/tile 数），不需要额外改动——packer 只用 `tpc/64`、`tpc/32`，
  而 tpc = 20,352 = 318×64 = 636×32 ✓。

## 9. kernel 交付后 runtime 侧一并修掉的两个问题

1. **`attn_slots` 越界（旧 bug，被 `--attn-segments 1` 暴露）**：split 方案按
   `(hl & 1) * segments` 乒乓两组 slot，但 `make_shapes` 在 `segments == 1` 时只分配 1 组，
   于是**奇数 head 的 `state`/`ml`/`den` 指针整个越过缓冲区**。`RT_ATTN_FORCE_SPLIT=1
   --attn-segments 1`（TODO_02 的 ABI 自检）因此一直算错（实测 `|v|` 6.34 vs 26.44）。
   现在 `attn_slots = max(2, 2*segments)`（只在 force-split 时生效），修好后 1 段
   `n = 1908` 的 `first` 与 4 段结果一致（`x_out` relL2 1.4e-4，O 平面 bf16 舍入量级；当时 combine 还是截断，RNE 后的当前基线见文首 note / TODO_10）。
2. **`whole` / `chain` 在真实路径里根本不能用**：它们没有 `pad_keys` 参数，17 行 pad
   （`K = V = 0`，每行贡献 `exp2(0-M)`）不会被减掉——实测 `whole` vs split 在 `v` 上
   relL2 **2.4e-1**（不是舍入，是 24 %）。`attention()` 现在遇到
   `pad_keys > 0 && !split` 直接 `die`，并提示用 split（`--attn-segments >= 2`）。
   kernel 侧若想让 `whole` 也能用于真实路径，需要给它加一个 `pad_keys` 参数（可选）。

## 8. 工作量

* P0-a（kernel）：`gen_prod.cpp` 三处（`init` 的 mask 解码、`prepareKBase`、`prepareVOffset`/`epoch`
  的 `-1` wrap），约 20 行 + 重新生成 7 个 bin；加一次 `verify_real.py` 的 477 vs 512 对比。
  **半天以内**。
* P1（`whole` 大 S 的验收）：一条新的 A/B（`--attn-segments 1` vs `4`）**1–2 小时**（含测量）。
* runtime 侧切换默认值：`RT_ATTN_EXACT` 转正 + 删掉覆盖 mask，**1 小时**。
